package flac

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/ogg"
)

// oggSource takes a stream with FLAC out of an Ogg file. What it gives is like a file without
// Ogg, since packets are blocks of metadata and frames. It ends with each stream, as an Ogg file
// can have several behind each other.
type oggSource struct {
	src    io.Reader
	seeker io.Seeker // or nil
	base   int64     // of the file, for the seeker
	pages  *ogg.Reader
	peeked *ogg.Page
	join   ogg.Packets
	serial uint32
	out    []byte // what is ready
	off    int
	begun  bool // there was a page behind the first one
	ended  bool

	links []oggLink // if the file can seek
	link  int
}

// oggLink is one of the streams that follow each other in a file.
type oggLink struct {
	start, end int64 // in the file
	last       int64 // the position on its last page
	samples    int64
	origin     int64 // of its first sample
}

// gap stands for missing pages. It is no frame, so the reader sees that something is lost.
var gap = [2]byte{}

// oggStart returns what follows the header of the mapping to Ogg in the first packet, or nil.
func oggStart(b []byte) []byte {
	if len(b) >= 13 && string(b[:6]) == "\x7fFLAC\x01" && string(b[9:13]) == "fLaC" {
		return b[9:]
	}
	if bytes.HasPrefix(b, []byte("fLaC")) { // files from before 2004
		return b
	}
	return nil
}

func (o *oggSource) page() (*ogg.Page, error) {
	if p := o.peeked; p != nil {
		o.peeked = nil
		return p, nil
	}
	return o.pages.Next()
}

// open looks for the next stream with FLAC and returns where it starts.
func (o *oggSource) open() (int64, error) {
	for {
		p, err := o.page()
		if err != nil {
			return 0, err
		}
		if p.Flags&ogg.First == 0 {
			continue
		}
		found := false
		o.out, o.off = o.out[:0], 0
		o.join.Reset()
		o.join.Add(p, func(b []byte) {
			if s := oggStart(b); s != nil && !found {
				o.out, found = append(o.out, s...), true
			}
		})
		if found {
			o.serial, o.begun, o.ended = p.Serial, false, p.Flags&ogg.Last != 0
			return p.Offset, nil
		}
	}
}

func (o *oggSource) Read(b []byte) (n int, err error) {
	for n < len(b) {
		if o.off == len(o.out) {
			if o.ended {
				err = io.EOF
				break
			}
			if n > 0 && o.seeker == nil && !o.pages.Ready() {
				break // do not wait for more of a live stream
			}
			if err = o.fill(); err != nil {
				break
			}
			continue
		}
		m := copy(b[n:], o.out[o.off:])
		n += m
		o.off += m
	}
	return n, err
}

// fill gets the packets of the next page.
func (o *oggSource) fill() error {
	p, err := o.page()
	if err != nil {
		return err
	}
	if o.begun && p.Flags&ogg.First != 0 {
		// The next stream starts, though the last page of this one is missing.
		o.peeked, o.ended = p, true
		return nil
	}
	if p.Serial != o.serial {
		return nil
	}
	o.begun = true
	o.out, o.off = o.out[:0], 0
	if o.join.Add(p, func(b []byte) { o.out = append(o.out, b...) }) {
		o.out = slices.Insert(o.out, 0, gap[:]...)
	}
	o.ended = p.Flags&ogg.Last != 0
	return nil
}

// move goes to a place in the file.
func (o *oggSource) move(at int64) error {
	if _, err := o.seeker.Seek(o.base+at, io.SeekStart); err != nil {
		return err
	}
	o.pages.Reset(at)
	o.join.Reset()
	o.out, o.off, o.peeked, o.ended = o.out[:0], 0, nil, false
	o.begun = true
	return nil
}

// oggReader prepares a reader for an Ogg file.
func (d *Reader) oggReader() error {
	o := &oggSource{src: d.src, seeker: d.seeker}
	if o.seeker != nil {
		o.base = d.base
		if _, err := o.seeker.Seek(o.base, io.SeekStart); err != nil {
			return err
		}
	} else {
		start := bytes.NewReader(bytes.Clone(d.buf[d.lo:d.hi]))
		if d.srcErr != nil {
			o.src = start
		} else {
			o.src = io.MultiReader(start, d.src)
		}
	}
	o.pages = ogg.NewReader(o.src, 0)
	d.ogg, d.src = o, o
	if o.seeker != nil {
		return d.scan()
	}
	return d.nextStream()
}

// nextStream starts with the next stream of an Ogg file. It returns io.EOF if there is none.
func (d *Reader) nextStream() error {
	if _, err := d.ogg.open(); err != nil {
		return err
	}
	d.forget(0)
	d.info, d.points = StreamInfo{}, nil
	d.pos, d.first, d.unit, d.lost, d.spent = 0, 0, 0, false, 0
	meta := d.meta
	d.meta = audio.Metadata{}
	defer func() {
		if d.head.SampleRate > 0 { // keep that of the first stream
			d.meta = meta
		}
	}()
	d.need(4)
	d.lo = min(4, d.hi)
	if err := d.readMetadata(); err != nil {
		return err
	}
	if d.info.SampleRate == 0 {
		return frameError("no stream information")
	}
	d.info.Layout = parseLayout(&d.meta, d.info.Channels)
	// A recording of a broadcast can start in the middle.
	b, err := d.peek(maxHeader + len(gap))
	if err != nil {
		return err
	}
	if d.info.Samples == 0 && bytes.HasPrefix(b, gap[:]) {
		d.lo += len(gap)
		b = b[len(gap):]
	}
	if h, ok := parseHeader(b, &d.info); ok {
		d.first = max(0, d.sampleOf(&h))
	}
	if d.hash != nil {
		d.hash = nil
		d.VerifyMD5()
	}
	return nil
}

// chain goes on with the next stream of an Ogg file, or returns io.EOF.
func (d *Reader) chain() error {
	o := d.ogg
	if o.seeker != nil {
		if o.link+1 >= len(o.links) {
			return io.EOF
		}
		return d.enter(o.link + 1)
	}
	d.origin, d.pos = d.origin+d.pos, 0
	return d.nextStream()
}

// enter goes to the start of a stream.
func (d *Reader) enter(i int) error {
	o := d.ogg
	o.link, d.origin = i, o.links[i].origin
	if err := o.move(o.links[i].start); err != nil {
		return err
	}
	return d.nextStream()
}

// scan finds the streams of an Ogg file and how long they are.
func (d *Reader) scan() error {
	o := d.ogg
	size, err := o.seeker.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	size -= o.base
	if err := o.move(0); err != nil {
		return err
	}
	start, err := o.open()
	if err != nil {
		return err
	}
	// Nearly all files have one stream, so look at the end first.
	last, whole := int64(-1), false
	from := size
	for back := int64(1 << 17); last < 0 && from > start; back *= 8 {
		from = max(size-back, start)
		if err := o.move(from); err != nil {
			return err
		}
		for {
			p, err := o.page()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			if whole = p.Serial == o.serial; whole && p.Granule >= 0 {
				last = p.Granule
			}
		}
		if !whole {
			break
		}
	}
	found := []oggLink{{start: start, end: size, last: last}}
	if !whole {
		if found, err = o.scanAll(size); err != nil {
			return err
		}
	}
	origin := int64(0)
	for _, l := range found {
		l.origin = origin
		o.links = append(o.links, l)
		k := len(o.links) - 1
		if err := d.enter(k); err != nil {
			var damage *audio.FormatError
			if len(found) > 1 && errors.As(err, &damage) {
				o.links = o.links[:k] // play the others
				continue
			}
			return err
		}
		if d.head.SampleRate == 0 {
			d.head = d.info
		}
		n := d.info.Samples
		if n == 0 || d.first > 0 {
			n = l.last - d.first
		}
		if l.last >= 1<<60 {
			n = 0
		}
		o.links[k].samples = max(0, n)
		origin += max(0, n)
	}
	d.length = origin
	if len(o.links) == 0 {
		return frameError("no stream that is not damaged")
	}
	if len(o.links) > 1 {
		return d.enter(0)
	}
	return nil
}

// scanAll looks at every page.
func (o *oggSource) scanAll(size int64) ([]oggLink, error) {
	if err := o.move(0); err != nil {
		return nil, err
	}
	var links []oggLink
	for {
		start, err := o.open()
		if err == io.EOF {
			return links, nil
		}
		if err != nil {
			return nil, err
		}
		l := oggLink{start: start, end: size}
		for begun := false; ; {
			p, err := o.page()
			if err == io.EOF {
				break
			}
			if err != nil {
				return nil, err
			}
			if begun && p.Flags&ogg.First != 0 {
				l.end = p.Offset
				o.peeked = p
				break
			}
			if p.Serial == o.serial {
				begun = true
				l.last = max(l.last, p.Granule)
			}
		}
		links = append(links, l)
	}
}

// seekOgg makes Next continue at a sample, or some time before it.
func (d *Reader) seekOgg(sample int64) error {
	o := d.ogg
	i := 0
	for i+1 < len(o.links) && sample >= o.links[i+1].origin {
		i++
	}
	if err := d.enter(i); err != nil {
		return err
	}
	l := &o.links[i]
	want := sample - l.origin
	if i == len(o.links)-1 && l.samples > 0 && want >= l.samples {
		d.pos, d.err = l.samples, io.EOF
		return nil
	}
	want += d.first
	// The frame that has the sample is behind the last page that ends before it.
	next := func(to int64) (*ogg.Page, error) {
		for {
			p, err := o.page()
			if err != nil || p.Offset >= to {
				return nil, err
			}
			if p.Serial == o.serial && p.Granule > d.first {
				return p, nil
			}
		}
	}
	lo, hi := l.start, l.end
	for hi-lo > 1<<16 {
		mid := lo + (hi-lo)/2
		if err := o.move(mid); err != nil {
			return err
		}
		p, err := next(hi)
		if err != nil && err != io.EOF {
			return err
		}
		if p != nil && p.Granule <= want {
			lo = p.Offset
		} else {
			hi = mid
		}
	}
	if err := o.move(lo); err != nil {
		return err
	}
	best := int64(-1)
	for {
		p, err := next(l.end)
		if err != nil && err != io.EOF {
			return err
		}
		if p == nil || p.Granule > want {
			break
		}
		best = p.Offset
	}
	if best < 0 {
		return d.enter(i)
	}
	if err := o.move(best); err != nil {
		return err
	}
	p, err := o.page()
	if err != nil {
		return err
	}
	o.join.Add(p, func([]byte) {}) // the next packet may start here
	o.ended = p.Flags&ogg.Last != 0
	d.forget(best)
	d.pos, d.lost = p.Granule-d.first, false
	return nil
}

// oggSink writes frames as the packets of an Ogg file.
type oggSink struct {
	pages   *ogg.Writer
	headers int   // packets behind the first one
	pos     int64 // samples so far
	begun   int64 // pos at the start of the page
}

func newOggSink(w io.Writer) *oggSink {
	const serial = 0x666c6163 // files with several streams need different ones
	return &oggSink{pages: ogg.NewWriter(w, serial)}
}

// first writes the first page.
func (o *oggSink) first(info *StreamInfo, headers int) error {
	b := binary.BigEndian.AppendUint16([]byte("\x7fFLAC\x01\x00"), uint16(headers))
	b = append(b, "fLaC"...)
	b = info.append(appendBlockHeader(b, blockStreamInfo, infoSize))
	if err := o.pages.Packet(b, 0); err != nil {
		return err
	}
	return o.pages.Flush(false)
}

// start writes the pages without sound. The tags must come first.
func (o *oggSink) start(info *StreamInfo, meta *audio.Metadata) error {
	blocks := [][]byte{appendComment(nil, meta.Tags)}
	for i := range meta.Pictures {
		if b := appendPicture(nil, &meta.Pictures[i]); len(b) > 0 && len(blocks) < 1<<16-1 {
			blocks = append(blocks, b)
		}
	}
	blocks[len(blocks)-1][0] |= 0x80
	o.headers = len(blocks)
	if err := o.first(info, o.headers); err != nil {
		return err
	}
	for _, b := range blocks {
		if err := o.pages.Packet(b, 0); err != nil {
			return err
		}
	}
	return o.pages.Flush(false)
}

func (o *oggSink) write(g *group, rate int) error {
	from := 0
	for _, f := range g.frames {
		// A page ends before the next frame, so that some are left for the last page.
		if o.pages.Pending() >= 1<<15 || o.pos-o.begun >= int64(rate) {
			if err := o.pages.Flush(false); err != nil {
				return err
			}
			o.begun = o.pos
		}
		o.pos += int64(f.block)
		if err := o.pages.Packet(g.b[from:f.at], o.pos); err != nil {
			return err
		}
		from = f.at
	}
	return nil
}
