// Package opus encodes and decodes Opus, the codec of calls, WebM files and many streams.
package opus

import (
	"errors"
	"io"
	"math"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/ogg"
	"github.com/notnil/audio/internal/par"
	"github.com/notnil/audio/internal/tags"
)

func init() {
	audio.Register("opus", func(h []byte) bool {
		return len(h) >= 36 && string(h[:4]) == "OggS" && string(h[28:36]) == magic
	}, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

const (
	warmup  = Rate           // samples after which most decoders have the same state
	portion = 8 * Rate       // for each goroutine, if there is as much
	least   = 5 * Rate / 2   // that is worth it
	preroll = Rate * 8 / 100 // for seeking
)

// Reader reads Ogg files. With more than one worker it decodes some seconds in advance.
type Reader struct {
	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it. It must be set before the first call of Next. Set
	// it to 1 for live streams, so that there is no delay.
	Workers int

	src    io.Reader
	seeker io.Seeker
	base   int64 // of the file, for the seeker
	pages  *ogg.Reader
	peeked *ogg.Page
	join   ogg.Packets

	config   *Config
	format   audio.Format
	metadata audio.Metadata
	length   int64
	links    []link // if the file can seek

	// The stream that is being read. A file can have several, one after another.
	link    int
	current *Config
	serial  uint32
	begun   bool
	ended   bool
	first   int64 // position of its first sample in its own count
	origin  int64 // of its first audible sample in the file
	pos     int64 // of the next packet, in its own count
	hole    bool  // data is missing before the next packet
	audible int64 // drop everything before this place in the file
	tail    int64 // the end of what was read, in the file

	items   []item // of this batch
	data    []byte // of the items
	next    int
	err     error    // behind the items
	parts   []*part  // of this batch
	decoder *Decoder // its state is that before the next batch
	spare   []*Decoder
	alone   int // batches to decode without guesses, as those were wrong
}

// link is one of the streams that follow each other in a file.
type link struct {
	audio  int64 // of its first page with sound
	end    int64
	serial uint32
	config *Config
	first  int64
	length int64
	origin int64
}

// item is a packet.
type item struct {
	from, to int // in data
	samples  int
	pos      int64 // in the file, of its first sample
	lo, hi   int   // the samples to keep
	lost     bool  // something is missing before it
	err      error
	plain    bool
}

// part is what one goroutine decodes.
type part struct {
	from, to int   // items
	at       []int // in out
	out      audio.Buffer
	decoder  *Decoder
	start    []snapshot // before the first item, if that is a guess
}

// NewReader reads the start of an Ogg file with Opus.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{src: r, length: -1}
	d.seeker, _ = r.(io.Seeker)
	if d.seeker != nil {
		var err error
		if d.base, err = d.seeker.Seek(0, io.SeekCurrent); err != nil {
			d.seeker, d.base = nil, 0
		}
	}
	d.pages = ogg.NewReader(r, 0)
	if err := d.open(); err != nil {
		if err == io.EOF {
			err = formatError("no Opus stream")
		}
		return nil, err
	}
	d.config = d.current
	x, err := NewDecoder(d.config)
	if err != nil {
		return nil, err
	}
	d.decoder, d.format = x, x.format
	if d.seeker != nil {
		if err := d.scan(); err != nil {
			return nil, err
		}
	}
	return d, nil
}

// open looks for the next stream with Opus and reads its headers.
func (d *Reader) open() error {
	for {
		p, err := d.page()
		if err != nil {
			return err
		}
		var c *Config
		var failed error
		if p.Flags&ogg.First != 0 {
			d.join.Reset()
			d.join.Add(p, func(b []byte) {
				if len(b) >= 8 && string(b[:8]) == magic && c == nil {
					c, failed = ParseConfig(b)
				}
			})
		}
		if failed != nil {
			return failed
		}
		if c != nil {
			d.current, d.serial = c, p.Serial
			break
		}
	}
	d.begun, d.ended, d.hole = false, false, false
	for done := false; !done; {
		p, err := d.page()
		if err == io.EOF {
			return formatError("the file ends in its header")
		}
		if err != nil {
			return err
		}
		if p.Serial != d.serial {
			continue
		}
		d.join.Add(p, func(b []byte) {
			if done {
				return // it should start on the next page
			}
			done = true
			if len(b) >= 8 && string(b[:8]) == "OpusTags" && d.config == nil {
				tags.Parse(&d.metadata, b[8:])
			}
		})
	}
	return nil
}

// Format returns the format of the samples. It has 48 kHz and floating point.
func (d *Reader) Format() audio.Format { return d.format }

// Config describes the first stream.
func (d *Reader) Config() Config { return *d.config }

// Len returns the number of samples, or -1 if the source cannot seek.
func (d *Reader) Len() int64 { return d.length }

// Metadata returns the tags and pictures.
func (d *Reader) Metadata() *audio.Metadata { return &d.metadata }

// Next returns the next samples.
func (d *Reader) Next() (*audio.Buffer, error) {
	for {
		if d.next == len(d.items) {
			if d.err != nil {
				return nil, d.err
			}
			if err := d.read(); err != nil {
				return nil, err
			}
			continue
		}
		x := &d.items[d.next]
		if x.lost {
			x.lost = false
			return nil, formatError("damaged data between packets")
		}
		if x.err != nil {
			err := x.err
			d.next++
			return nil, err
		}
		if x.lo >= x.hi {
			d.next++
			continue
		}
		// Take all that follows without a gap.
		k := 0
		for d.next >= d.parts[k].to {
			k++
		}
		p := d.parts[k]
		lo := p.at[d.next-p.from] + x.lo
		pos := x.pos + int64(x.lo)
		hi := lo
		for d.next < p.to {
			x := &d.items[d.next]
			if x.err != nil || x.lost || p.at[d.next-p.from]+x.lo != hi || x.pos+int64(x.lo) != pos+int64(hi-lo) || x.lo >= x.hi {
				break
			}
			hi += x.hi - x.lo
			d.next++
		}
		b := p.out.Slice(lo, hi)
		b.Pos = pos
		return b, nil
	}
}

// page returns the next page of any stream.
func (d *Reader) page() (*ogg.Page, error) {
	if p := d.peeked; p != nil {
		d.peeked = nil
		return p, nil
	}
	return d.pages.Next()
}

// read decodes the next packets.
func (d *Reader) read() error {
	d.items, d.data, d.next = d.items[:0], d.data[:0], 0
	if d.ended {
		if err := d.open(); err != nil {
			d.err = err
			return err
		}
		d.origin = d.tail
		if d.link+1 < len(d.links) {
			d.link++
			d.origin = d.links[d.link].origin
		}
		if err := d.renew(); err != nil {
			d.err = err
			return err
		}
	}
	workers := par.Workers(d.Workers)
	size := portion * workers
	if workers == 1 {
		size = 1
	}
	for total := 0; total < size && !d.ended; {
		k := len(d.items)
		if err := d.add(); err != nil {
			d.err = err
			break
		}
		for _, x := range d.items[k:] {
			total += x.samples
		}
	}
	d.decode(workers)
	return nil
}

// renew starts with new decoders.
func (d *Reader) renew() error {
	x, err := NewDecoder(d.current)
	if err != nil {
		return err
	}
	d.decoder, d.spare, d.alone = x, nil, 0
	return nil
}

// add adds the packets of the next page of the stream.
func (d *Reader) add() error {
	var p *ogg.Page
	for {
		var err error
		if p, err = d.page(); err != nil {
			return err
		}
		if p.Damaged {
			d.hole = true
		}
		if p.Serial == d.serial {
			break
		}
		if p.Flags&ogg.First != 0 && d.begun {
			// The next stream starts, although this one has no end.
			d.ended, d.peeked = true, p
			return nil
		}
	}
	total := 0
	from := len(d.items)
	if d.join.Add(p, func(b []byte) {
		x := item{from: len(d.data), samples: PacketSamples(b)}
		d.data = append(d.data, b...)
		x.to = len(d.data)
		if x.samples == 0 {
			x.err = errDamaged
		} else {
			x.plain = d.Workers != 1 && d.decoder != nil && d.decoder.plain(b)
		}
		total += x.samples
		d.items = append(d.items, x)
	}) {
		d.hole = true
	}
	last := p.Flags&ogg.Last != 0
	d.ended = last
	if from == len(d.items) {
		return nil
	}
	known := p.Granule >= 0 && p.Granule < 1<<60
	start := p.Granule - int64(total)
	if !d.begun {
		// Files can be cut out of a longer stream, which is why they need not start at
		// zero. If they end on the same page, the end can be cut off as well.
		d.begun, d.hole = true, false
		d.first = 0
		if known {
			d.first = max(0, start)
		}
		d.pos = d.first
	} else if known && start > d.pos && (!last || d.hole) {
		d.pos, d.hole = start, true
	}
	end := int64(math.MaxInt64)
	if last && known {
		end = p.Granule
	}
	shift := d.origin - d.first - int64(d.current.PreSkip) // from positions here to those in the file
	for i := range d.items[from:] {
		x := &d.items[from+i]
		n := int64(x.samples)
		x.pos = d.pos + shift
		x.lo = int(min(max(max(d.origin, d.audible)-x.pos, 0), n))
		x.hi = int(min(max(end-d.pos, 0), n))
		if d.hole {
			x.lost, d.hole = true, false
		}
		d.pos += n
		d.tail = max(d.origin, x.pos+int64(x.hi))
	}
	return nil
}

// decode decodes the items. A packet depends on all those before, but after a second of
// music, nearly all decoders are in the same state, wherever they started. So the
// goroutines start at different places, and then it is checked that the state is what the
// decoder of the part before has at its end. If not, the part is decoded again.
func (d *Reader) decode(workers int) {
	total := 0
	for i := range d.items {
		total += d.items[i].samples
	}
	size := max(least, total/workers+1)
	n := 0
	for i := 0; i < len(d.items); n++ {
		if n == len(d.parts) {
			d.parts = append(d.parts, new(part))
		}
		p := d.parts[n]
		p.from, p.at, p.decoder = i, p.at[:0], nil
		sum := 0
		for ; i < len(d.items) && (sum < size || n == workers-1); i++ {
			p.at = append(p.at, sum)
			sum += d.items[i].samples
		}
		p.to = i
		p.out.Reset(d.decoder.format, sum)
	}
	parts := d.parts[:n]
	guess := d.alone == 0
	d.alone = max(0, d.alone-1)
	for guess && len(d.spare) < n-1 {
		x, _ := NewDecoder(d.current)
		d.spare = append(d.spare, x)
	}
	par.Each(n, workers, func(i int) {
		p := parts[i]
		if i == 0 {
			p.decoder = d.decoder
			d.run(p)
			return
		}
		if !guess {
			return
		}
		for i := p.from; i < p.to; i++ {
			if !d.items[i].plain {
				return
			}
		}
		from, samples := p.from, 0
		for ; from > 0 && samples < warmup; from-- {
			x := &d.items[from-1]
			if !x.plain {
				return
			}
			samples += x.samples
		}
		if samples < warmup {
			return
		}
		x := d.spare[i-1]
		x.Reset()
		for ; from < p.from; from++ {
			y := &d.items[from] // no copy, since the one before writes its error there
			x.Decode(d.data[y.from:y.to:y.to])
		}
		p.start = resize(p.start, len(x.streams))
		for j, s := range x.streams {
			s.save(&p.start[j])
			s.music.record()
		}
		p.decoder = x
		d.run(p)
	})
	if n == 0 {
		return
	}
	x := parts[0].decoder
	end := make([]snapshot, len(x.streams))
	for i, p := range parts[1:] {
		if p.decoder != nil && x.leads(p, end) {
			d.spare[i], x = x, p.decoder
			continue
		}
		if p.decoder != nil {
			d.alone = 8
		}
		p.decoder = x
		d.run(p)
	}
	d.decoder = x
}

func resize(s []snapshot, n int) []snapshot {
	if len(s) != n {
		return make([]snapshot, n)
	}
	return s
}

// leads reports if a decoder arrived where the one of a part started from. If so, it tells
// that one what it could not know.
func (d *Decoder) leads(p *part, space []snapshot) bool {
	for i, s := range d.streams {
		s.save(&space[i])
		if !space[i].same(&p.start[i]) {
			return false
		}
	}
	for i, s := range d.streams {
		o := p.decoder.streams[i]
		o.speech.channels = s.speech.channels
		o.music.settle(&s.music.background)
	}
	return true
}

func (d *Reader) run(p *part) {
	out := make([][]float32, len(p.out.Float))
	for i := p.from; i < p.to; i++ {
		x := &d.items[i]
		if x.samples == 0 {
			continue
		}
		at := p.at[i-p.from]
		for j := range out {
			out[j] = p.out.Float[j][at : at+x.samples]
		}
		x.err = p.decoder.decode(d.data[x.from:x.to:x.to], x.samples, out)
	}
}

// scan finds the streams of the file and how long they are.
func (d *Reader) scan() error {
	size, err := d.seeker.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	size -= d.base
	l := link{audio: d.pages.Offset(), end: size, serial: d.serial, config: d.current}
	// Nearly all files have one stream, so look at the end first.
	last, whole := int64(-1), false
	for back := int64(1 << 17); ; back *= 8 {
		from := max(size-back, l.audio)
		if err := d.move(from); err != nil {
			return err
		}
		for {
			p, err := d.page()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			if whole = p.Serial == d.serial; whole && p.Granule >= 0 {
				last = p.Granule
			}
		}
		if last >= 0 || !whole || from == l.audio {
			break
		}
	}
	if whole || last < 0 && size-l.audio < headSize {
		d.links = []link{l}
		if err := d.measure(&d.links[0], last); err != nil {
			return err
		}
	} else if err := d.scanAll(size); err != nil {
		return err
	}
	d.length = 0
	for i := range d.links {
		d.links[i].origin = d.length
		d.length += d.links[i].length
	}
	return d.enter(0)
}

const headSize = 27 // of a page

// scanAll looks at every page.
func (d *Reader) scanAll(size int64) error {
	if err := d.move(0); err != nil {
		return err
	}
	var ends []int64
	for {
		err := d.open()
		var damage *audio.FormatError
		if err == io.EOF || len(d.links) > 0 && errors.As(err, &damage) {
			break
		}
		if err != nil {
			return err
		}
		l := link{audio: d.pages.Offset(), end: size, serial: d.serial, config: d.current}
		last := int64(-1)
		for begun := false; ; {
			p, err := d.page()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			if p.Serial == d.serial {
				begun = true
				if p.Granule >= 0 {
					last = p.Granule
				}
			} else if begun && p.Flags&ogg.First != 0 {
				l.end = p.Offset
				d.peeked = p
				break
			}
		}
		d.links = append(d.links, l)
		ends = append(ends, last)
	}
	for i := range d.links {
		if err := d.measure(&d.links[i], ends[i]); err != nil {
			return err
		}
	}
	return nil
}

// measure finds the length of a stream, whose last position is known.
func (d *Reader) measure(l *link, last int64) error {
	d.current, d.serial = l.config, l.serial
	d.begun, d.ended = false, false
	if err := d.move(l.audio); err != nil {
		return err
	}
	for !d.begun && !d.ended && d.pages.Offset() < l.end {
		if err := d.add(); err == io.EOF {
			break
		} else if err != nil {
			return err
		}
	}
	l.first = d.first
	if last < 1<<60 {
		l.length = max(0, last-l.first-int64(l.config.PreSkip))
	}
	return nil
}

// move goes to a place in the file and forgets what was read.
func (d *Reader) move(offset int64) error {
	if _, err := d.seeker.Seek(d.base+offset, io.SeekStart); err != nil {
		return err
	}
	d.pages.Reset(offset)
	d.peeked, d.err, d.hole = nil, nil, false
	d.join.Reset()
	d.items, d.data, d.next = d.items[:0], d.data[:0], 0
	return nil
}

// enter goes to the first page with sound of a stream.
func (d *Reader) enter(i int) error {
	l := &d.links[i]
	d.link, d.current, d.serial, d.origin = i, l.config, l.serial, l.origin
	d.begun, d.ended = false, false
	d.audible, d.tail = 0, l.origin
	if err := d.move(l.audio); err != nil {
		return err
	}
	return d.renew()
}

// SeekTo makes Next continue at a sample. The decoder needs some time to be exact, so it
// starts 80 ms before that.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return errors.New("opus: seeking to a negative position")
	}
	i := 0
	for i+1 < len(d.links) && sample >= d.links[i+1].origin {
		i++
	}
	if err := d.enter(i); err != nil {
		return err
	}
	d.audible = sample
	l := &d.links[i]
	want := l.first + int64(l.config.PreSkip) + sample - l.origin - preroll
	if want <= l.first {
		return nil
	}
	// Find the last page that ends before that.
	find := func(from, to int64) (offset, granule int64, err error) {
		if err := d.move(from); err != nil {
			return 0, 0, err
		}
		for {
			p, err := d.page()
			if err == io.EOF || err == nil && p.Offset >= to {
				return to, -1, nil
			}
			if err != nil {
				return 0, 0, err
			}
			if p.Serial == l.serial && p.Granule >= 0 {
				return p.Offset, p.Granule, nil
			}
		}
	}
	best := int64(-1)
	lo, hi := l.audio, l.end
	for hi-lo > 1<<16 {
		mid := lo + (hi-lo)/2
		offset, granule, err := find(mid, hi)
		if err != nil {
			return err
		}
		if granule >= 0 && granule <= want {
			lo, best = offset, offset
		} else {
			hi = mid
		}
	}
	if err := d.move(lo); err != nil {
		return err
	}
	for {
		p, err := d.page()
		if err == io.EOF || err == nil && p.Offset >= l.end {
			break
		}
		if err != nil {
			return err
		}
		if p.Serial == l.serial && p.Granule >= 0 {
			if p.Granule > want {
				break
			}
			best = p.Offset
		}
	}
	if best < 0 {
		return d.move(l.audio)
	}
	if err := d.move(best); err != nil {
		return err
	}
	p, err := d.page()
	if err != nil {
		return err
	}
	// The next packet can start here.
	d.join.Add(p, func([]byte) {})
	d.begun, d.first, d.pos = true, l.first, p.Granule
	d.ended = p.Flags&ogg.Last != 0
	return nil
}

// Decode reads a whole Ogg file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
