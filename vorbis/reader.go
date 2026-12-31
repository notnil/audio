// Package vorbis encodes and decodes Vorbis, the codec of most .ogg files and of older WebM
// files.
//
// Reader and Writer are for Ogg files. Decoder and Encoder handle single packets, as they are in
// Matroska and WebM files.
package vorbis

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
	audio.Register("vorbis", func(h []byte) bool {
		return len(h) >= 35 && string(h[:4]) == "OggS" && isHeader(h[28:], 1)
	}, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

const (
	portion = 1 << 17 // samples of all channels for each goroutine, if there are as many
	least   = 1 << 15 // that are worth it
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
	metadata audio.Metadata
	length   int64
	links    []link // if the file can seek

	// The stream that is being read. A file can have several, one after another.
	link    int
	current *Config
	serial  uint32
	begun   bool // the position is known
	resumed bool // first is known, although begun is not set
	ended   bool
	first   int64 // position of its first sample in its own count
	origin  int64 // of that sample in the file
	pos     int64 // of the next packet, in its own count
	before  int   // lines of the last packet, or 0 if the next one starts anew
	hole    bool  // data is missing before the next packet
	audible int64 // drop everything before this place in the file
	tail    int64 // the end of what was read, in the file

	items   []item // of this batch
	data    []byte // of the items
	next    int
	err     error    // behind the items
	parts   []*piece // of this batch
	decoder *Decoder // its state is that before the next batch
	spare   []*Decoder
	list    []*piece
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
	fresh    bool  // it does not go on from the one before
	pos      int64 // in the file, of its first sample
	lo, hi   int   // the samples to keep
	lost     bool  // something is missing before it
}

// piece is what one goroutine decodes.
type piece struct {
	from, to int   // items
	at       []int // in out
	out      audio.Buffer
	decoder  *Decoder
	samples  [][]float32
}

// NewReader reads the start of an Ogg file with Vorbis.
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
			err = formatError("no Vorbis stream")
		}
		return nil, err
	}
	d.config = d.current
	if d.seeker != nil {
		if err := d.scan(); err != nil {
			return nil, err
		}
	}
	return d, d.renew()
}

// open looks for the next stream with Vorbis and reads its headers.
func (d *Reader) open() error {
	var headers [3][]byte
	n := 0
	for n == 0 {
		p, err := d.page()
		if err != nil {
			return err
		}
		if p.Flags&ogg.First != 0 {
			d.join.Reset()
			d.join.Add(p, func(b []byte) {
				if isHeader(b, 1) {
					headers[0], n = append([]byte(nil), b...), 1
				}
			})
			d.serial = p.Serial
		}
	}
	d.begun, d.resumed, d.ended, d.hole, d.before = false, false, false, false, 0
	for n < 3 {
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
			if n < 3 { // the next packets should start on the next page
				headers[n] = append([]byte(nil), b...)
				n++
			}
		})
	}
	c, err := NewConfig(headers[0], headers[1], headers[2])
	if err != nil {
		return err
	}
	if d.config == nil && isHeader(headers[1], 3) {
		tags.Parse(&d.metadata, headers[1][7:])
	}
	d.current = c
	return nil
}

// Format returns the format of the samples, which have floating point.
func (d *Reader) Format() audio.Format { f, _ := d.config.format(); return f }

// Config describes the first stream.
func (d *Reader) Config() *Config { return d.config }

// Len returns the number of samples, or -1 if the source cannot seek.
func (d *Reader) Len() int64 { return d.length }

// Metadata returns the tags and pictures.
func (d *Reader) Metadata() *audio.Metadata { return &d.metadata }

// Next returns the next samples. In files with several streams behind each other, their format can
// change.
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
		if x.lo >= x.hi {
			d.next++
			continue
		}
		// Take all that follows without a gap.
		k := 0
		for d.next >= d.list[k].to {
			k++
		}
		p := d.list[k]
		lo := p.at[d.next-p.from] + x.lo
		pos := x.pos + int64(x.lo)
		hi := lo
		for d.next < p.to {
			x := &d.items[d.next]
			if x.lost || p.at[d.next-p.from]+x.lo != hi || x.pos+int64(x.lo) != pos+int64(hi-lo) || x.lo >= x.hi {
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
	size := portion / d.current.Channels * workers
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
func (d *Reader) renew() (err error) {
	if d.decoder != nil && d.decoder.config == d.current {
		d.decoder.Reset()
		return nil
	}
	d.spare = nil
	d.decoder, err = NewDecoder(d.current)
	return err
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
		if p.Flags&ogg.First != 0 && (d.begun || d.resumed) {
			// The next stream starts, although this one has no end.
			d.ended, d.peeked = true, p
			return nil
		}
	}
	missing := func() {
		if d.begun {
			d.hole, d.begun, d.resumed, d.before = true, false, true, 0
		}
	}
	if d.hole {
		missing()
	}
	total := 0
	from := len(d.items)
	if d.join.Add(p, func(b []byte) {
		n := d.current.lines(b)
		if n == 0 {
			return // not sound
		}
		x := item{from: len(d.data), fresh: d.before == 0}
		if !x.fresh {
			x.samples = (d.before + n) / 2
		}
		d.before = n
		d.data = append(d.data, b...)
		x.to = len(d.data)
		total += x.samples
		d.items = append(d.items, x)
	}) && d.begun {
		// Pages are missing. What was joined anyway starts anew.
		missing()
		total = 0
		for i := range d.items[from:] {
			x := &d.items[from+i]
			if i == 0 {
				x.fresh, x.samples = true, 0
			}
			total += x.samples
		}
		if from < len(d.items) {
			d.before = d.current.lines(d.data[d.items[len(d.items)-1].from:])
		}
	}
	last := p.Flags&ogg.Last != 0
	d.ended = last
	if from == len(d.items) {
		return nil
	}
	known := p.Granule >= 0 && p.Granule < 1<<60
	start := p.Granule - int64(total)
	switch {
	case d.begun:
	case d.resumed:
		if known && (!last || start > d.pos) {
			d.pos = start
		}
	default:
		// Files can be cut out of a longer stream, which is why they need not start at
		// zero. If there are more samples than the page says, those at the start are too
		// many, or if the stream ends here, those at the end.
		d.pos = 0
		if known && (start > 0 || !last) {
			d.pos = start
		}
		d.first = max(0, d.pos)
	}
	d.begun, d.resumed = true, true
	end := int64(math.MaxInt64)
	if last && known {
		end = p.Granule
	}
	shift := d.origin - d.first // from positions here to those in the file
	for i := range d.items[from:] {
		x := &d.items[from+i]
		n := int64(x.samples)
		x.pos = d.pos + shift
		x.lo = int(min(max(max(d.origin, d.audible)-x.pos, 0), n))
		x.hi = int(min(max(end-d.pos, 0), n))
		x.lost, d.hole = d.hole, false
		d.pos += n
		d.tail = max(d.tail, d.origin, x.pos+int64(x.hi))
	}
	if known && !last {
		d.pos = p.Granule
	}
	return nil
}

// decode decodes the items. Each goroutine starts one packet early, since the samples of a packet
// need the one before.
func (d *Reader) decode(workers int) {
	total := 0
	for i := range d.items {
		total += d.items[i].samples
	}
	size := max(least/d.current.Channels, total/workers+1)
	n := 0
	for i := 0; i < len(d.items); n++ {
		if n == len(d.parts) {
			d.parts = append(d.parts, new(piece))
		}
		p := d.parts[n]
		p.from, p.at = i, p.at[:0]
		sum := 0
		for ; i < len(d.items) && (sum < size || n == workers-1); i++ {
			p.at = append(p.at, sum)
			sum += d.items[i].samples
		}
		p.to = i
		p.out.Reset(d.decoder.format, sum)
	}
	d.list = d.parts[:n]
	if n == 0 {
		return
	}
	for len(d.spare) < n-1 {
		x, _ := NewDecoder(d.current)
		d.spare = append(d.spare, x)
	}
	par.Each(n, workers, func(i int) {
		p := d.list[i]
		if i == 0 {
			p.decoder = d.decoder
		} else {
			p.decoder = d.spare[i-1]
			if !d.items[p.from].fresh {
				p.decoder.Reset()
				p.decoder.decode(d.bytes(p.from-1), p.window(0, 0))
			}
		}
		for i := p.from; i < p.to; i++ {
			at := p.at[i-p.from]
			if d.items[i].fresh {
				p.decoder.Reset()
			}
			p.decoder.decode(d.bytes(i), p.window(at, d.items[i].samples))
		}
	})
	if n > 1 {
		d.decoder, d.spare[n-2] = d.spare[n-2], d.decoder
	}
}

func (d *Reader) bytes(i int) []byte {
	x := &d.items[i]
	return d.data[x.from:x.to:x.to]
}

// window returns a part of the samples.
func (p *piece) window(at, n int) [][]float32 {
	p.samples = p.samples[:0]
	for _, s := range p.out.Float {
		p.samples = append(p.samples, s[at:at+n])
	}
	return p.samples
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
	d.begun, d.resumed, d.ended, d.before = false, false, false, 0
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
	if d.begun && last < 1<<60 {
		l.length = max(0, last-l.first)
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
	d.begun, d.resumed, d.ended, d.before = false, false, false, 0
	d.audible, d.tail = 0, l.origin
	return d.move(l.audio)
}

// SeekTo makes Next continue at a sample.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return errors.New("vorbis: seeking to a negative position")
	}
	i := 0
	for i+1 < len(d.links) && sample >= d.links[i+1].origin {
		i++
	}
	if err := d.enter(i); err != nil {
		return err
	}
	if err := d.renew(); err != nil {
		return err
	}
	d.audible = sample
	l := &d.links[i]
	// The first packet after a page only prepares the next one.
	want := l.first + sample - l.origin - int64(l.config.sizes[1])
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
	lo, hi := l.audio, l.end
	for hi-lo > 1<<16 {
		mid := lo + (hi-lo)/2
		offset, granule, err := find(mid, hi)
		if err != nil {
			return err
		}
		if granule >= 0 && granule <= want {
			lo = offset
		} else {
			hi = mid
		}
	}
	// Start at the page before that one, so that at least one page follows before the last one,
	// whose position can be anywhere.
	start := int64(-1)
	for from, back := lo, int64(1<<17); ; back *= 4 {
		if err := d.move(from); err != nil {
			return err
		}
		start = -1
		last := int64(-1)
		for {
			p, err := d.page()
			if err == io.EOF || err == nil && (p.Offset >= l.end || p.Granule > want && p.Serial == l.serial) {
				break
			}
			if err != nil {
				return err
			}
			if p.Serial == l.serial && p.Granule >= 0 {
				start, last = last, p.Offset
			}
		}
		if start >= 0 || from == l.audio {
			break
		}
		from = max(l.audio, lo-back)
	}
	if start < 0 {
		return d.move(l.audio)
	}
	if err := d.move(start); err != nil {
		return err
	}
	p, err := d.page()
	if err != nil {
		return err
	}
	// The packets that start behind this page are the next ones.
	d.join.Add(p, func([]byte) {})
	d.resumed, d.first, d.pos = true, l.first, p.Granule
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
