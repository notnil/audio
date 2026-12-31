// Package mp3 encodes and decodes MP3 files. It also decodes the older layers 1 and 2 of
// MPEG audio, whose files often end in .mp2.
//
// Reader and Writer are for files. Decoder and Encoder handle single frames, as they are in
// Matroska and MP4 files.
package mp3

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/id3"
	"github.com/notnil/audio/internal/par"
)

func init() {
	audio.Register("mp3", func(h []byte) bool {
		_, ok := parseHeader(h)
		return ok || id3.Size(h) > 0
	}, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

const (
	batch = 32 // how many frames each goroutine decodes at once

	// The filters remember two frames at most, so decoding can start two frames early
	// anywhere, and the result is the same to the last bit.
	warmUp = 2

	// farBack is how many frames are enough to have maxBack bytes, even for the
	// lowest bitrates.
	farBack = 128

	filterDelay = 529 // of the filters of encoder and decoder together

	indexStep = 32 // frames
)

// Reader reads MP3 files. It decodes some frames in advance on several goroutines.
type Reader struct {
	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it. It must be set before the first call of Next.
	Workers int

	src      io.Reader
	seeker   io.Seeker
	base     int64 // the place of buf in the file
	metadata audio.Metadata

	buf []byte
	off int // the rest of buf from here on is not used yet
	eof bool
	err error

	last   header // of the frame before
	first  header
	free   int // the size of frames without padding if it is not in their headers
	info   info
	lead   int64 // samples that the encoder added in front
	length int64 // -1 if it is not known

	index  []place // of each indexStep-th frame
	number int     // of the next frame to read
	pos    int64   // of its samples

	pieces []piece // the frames in this batch, after up to two from the one before
	main   []byte  // the data of the pieces
	floor  int     // what is before it in main is from other frames than the encoder had
	states []*state
	ready  []*audio.Buffer
	next   int
	end    error // comes after the last frame
	from   int64 // samples before this one are not wanted
}

type place struct{ at, sample int64 }

// info is what the first frame can say about the file.
type info struct {
	frames int
	exact  bool // the next two are known
	front  int  // samples that the encoder added
	back   int
}

// NewReader reads the start of a file.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{src: r, length: -1}
	d.seeker, _ = r.(io.Seeker)
	if d.seeker != nil {
		var err error
		if d.base, err = d.seeker.Seek(0, io.SeekCurrent); err != nil {
			d.seeker = nil
			d.base = 0
		}
	}
	for d.fill(id3.HeaderSize) {
		n := id3.Size(d.buf[d.off:])
		if n == 0 {
			break
		}
		if !d.fill(int(n)) {
			return nil, errHeader
		}
		id3.Read(d.buf[d.off:][:n], &d.metadata)
		d.off += int(n)
		if cap(d.buf) > 1<<17 {
			d.buf, d.base, d.off = bytes.Clone(d.buf[d.off:]), d.base+int64(d.off), 0
		}
	}
	data, h, lost, err := d.frame()
	if err == io.EOF {
		err = errHeader
	}
	if err != nil {
		return nil, err
	}
	_ = lost // some files have rests of other formats in front
	if d.info.read(data, &h) {
		data, h, _, err = d.frame()
		if err == io.EOF {
			// There is no audio at all.
			d.first = d.last
			d.length = 0
			return d, d.oldTag()
		}
		if err != nil {
			return nil, err
		}
	}
	d.first = h
	d.off -= len(data) // read it again
	if d.info.exact {
		d.lead = int64(d.info.front) + filterDelay
	}
	if d.info.frames > 0 {
		d.length = int64(d.info.frames) * int64(h.samples())
		if d.info.exact {
			d.length = max(0, min(d.length-int64(d.info.front+d.info.back), d.length-d.lead))
		}
	}
	return d, d.oldTag()
}

// oldTag reads the tag at the end of the file if there is none at the start.
func (d *Reader) oldTag() error {
	if d.seeker == nil || len(d.metadata.Tags) > 0 {
		return nil
	}
	here := d.base + int64(len(d.buf))
	var b [id3.OldSize]byte
	if at, err := d.seeker.Seek(-id3.OldSize, io.SeekEnd); err == nil && at >= d.base {
		if _, err := io.ReadFull(d.src, b[:]); err == nil {
			id3.ReadOld(b[:], &d.metadata)
		}
	}
	_, err := d.seeker.Seek(here, io.SeekStart)
	return err
}

// read looks for the information that many encoders put into the first frame.
func (i *info) read(frame []byte, h *header) bool {
	if h.layer != 3 {
		return false
	}
	if b := frame[headerSize:]; len(b) >= 32+18 && string(b[32:36]) == "VBRI" {
		i.frames = int(min(binary.BigEndian.Uint32(b[32+14:]), 1<<30))
		return true
	}
	at := headerSize + h.sideSize()
	if len(frame) < at+8 {
		return false
	}
	b := frame[at:]
	if s := string(b[:4]); s != "Xing" && s != "Info" {
		return false
	}
	flags := b[7]
	b = b[8:]
	for bit, size := range []int{4, 4, 100, 4} {
		if flags>>bit&1 == 0 {
			continue
		}
		if len(b) < size {
			return true
		}
		if bit == 0 {
			i.frames = int(min(binary.BigEndian.Uint32(b), 1<<30))
		}
		b = b[size:]
	}
	if len(b) >= 24 && b[0] != 0 {
		v := int(b[21])<<16 | int(b[22])<<8 | int(b[23])
		i.front, i.back = v>>12, v&4095
		i.exact = v != 0
	}
	return true
}

// fill makes n bytes available at off. It returns false if there are not as many.
func (d *Reader) fill(n int) bool {
	for len(d.buf)-d.off < n {
		if d.eof {
			return false
		}
		if cap(d.buf)-len(d.buf) < 4096 {
			b := make([]byte, len(d.buf)-d.off, max(1<<16, 2*(len(d.buf)-d.off)))
			copy(b, d.buf[d.off:])
			d.base += int64(d.off)
			d.buf, d.off = b, 0
		}
		m, err := d.src.Read(d.buf[len(d.buf):cap(d.buf)])
		d.buf = d.buf[:len(d.buf)+m]
		if err != nil {
			d.eof = true
			if err != io.EOF {
				d.err = err
			}
		}
	}
	return true
}

// tag returns the size of a tag that starts at b, or 0. Files can have them everywhere if
// they are made of several others.
func tag(b []byte) int64 {
	if n := id3.Size(b); n > 0 {
		return n
	}
	switch {
	case len(b) >= 3 && string(b[:3]) == "TAG":
		return id3.OldSize
	case len(b) >= 32 && string(b[:8]) == "APETAGEX":
		if b[23]&0x20 != 0 { // it is not the end of the tag
			return 32 + int64(binary.LittleEndian.Uint32(b[12:]))
		}
		return 32
	}
	return 0
}

// drop skips n bytes, or what is left of the file.
func (d *Reader) drop(n int64) {
	for n > 0 && d.fill(1) {
		m := min(n, int64(len(d.buf)-d.off))
		d.off += int(m)
		n -= m
	}
}

// sizeOf returns the size of the frame at off, or 0 if it is not known.
func (d *Reader) sizeOf(h *header) int {
	if h.bitrate > 0 {
		return h.size
	}
	if d.free > 0 && h.same(&d.last) {
		if size := d.free + h.size; size >= h.bodyAt() {
			return size
		}
		return 0 // too small for the header and its checksum
	}
	const most = 8192
	d.fill(most + 2*headerSize)
	b := d.buf[d.off:]
	next := func(at int) (header, bool) {
		if at+headerSize > len(b) {
			return header{}, false
		}
		n, ok := parseHeader(b[at:])
		return n, ok && n.same(h) && n.channels == h.channels
	}
	for at := h.bodyAt(); at+headerSize <= len(b) && at < most; at++ {
		n, ok := next(at)
		if !ok {
			continue
		}
		if _, ok := next(at + at - h.size + n.size); ok || 2*at > len(b) {
			d.free = at - h.size
			return at
		}
	}
	return 0
}

// follows reports if a frame of the same kind, a tag or the end of the file is behind the next n
// bytes. It looks at several frames if there are any.
func (d *Reader) follows(h *header, n, frames int) bool {
	for range frames {
		d.fill(n + 32)
		b := d.buf[min(len(d.buf), d.off+n):]
		if len(b) < headerSize || tag(b) > 0 {
			return true
		}
		o, ok := parseHeader(b)
		if !ok || !o.same(h) {
			return false
		}
		if n += o.size; o.bitrate == 0 {
			n += d.free
		}
	}
	return true
}

// frame returns the next frame. If the data between is damaged, it looks for frames that fit
// together. The data is valid until the next call.
func (d *Reader) frame() (data []byte, h header, lost bool, err error) {
	start := d.last.layer == 0
	for skipped := 0; ; {
		d.fill(32)
		b := d.buf[d.off:]
		if len(b) < headerSize {
			d.off = len(d.buf)
			return nil, h, lost, first(d.err, io.EOF)
		}
		if n := tag(b); n > 0 && !lost {
			d.drop(n)
			continue
		}
		if h, ok := parseHeader(b); ok {
			sure := !lost && !start && h.same(&d.last)
			size := d.sizeOf(&h)
			whole := size > 0 && d.fill(size)
			if whole && !sure {
				frames := 1
				if start && lost {
					frames = 4
				}
				if !d.follows(&h, size, frames) {
					whole = false
				}
			}
			if whole {
				data = d.buf[d.off : d.off+size : d.off+size]
				d.off += size
				d.last = h
				return data, h, lost, nil
			}
			if sure && size > 0 {
				// Many files end within a frame. If it is damage, info can tell.
				d.off = len(d.buf)
				return nil, h, lost, first(d.err, io.EOF)
			}
		}
		lost = true
		b = d.buf[d.off+1:]
		n := bytes.IndexByte(b, 0xff)
		if n < 0 {
			n = len(b)
		}
		d.off += 1 + n
		if skipped += 1 + n; start && skipped > 1<<17 {
			return nil, h, lost, errHeader
		}
	}
}

var errCut = formatError("the file is cut off")

// first returns the first error of the two that there is.
func first(a, b error) error {
	if a != nil {
		return a
	}
	return b
}

// Format returns the format of the first samples. They are in floating point.
func (d *Reader) Format() audio.Format { return d.first.format() }

// Len returns the number of samples, or -1 if the file does not say.
func (d *Reader) Len() int64 { return d.length }

// Metadata returns the tags and pictures of the file. A tag at its end is only known if the file
// can seek.
func (d *Reader) Metadata() *audio.Metadata { return &d.metadata }

// Next returns the next samples.
func (d *Reader) Next() (*audio.Buffer, error) {
	for {
		if d.length == 0 {
			return nil, io.EOF
		}
		if d.next == len(d.pieces) {
			if d.end != nil {
				err := d.end
				if d.err == nil {
					d.end = io.EOF // damage is reported only once
				}
				return nil, err
			}
			d.read()
			continue
		}
		f := &d.pieces[d.next]
		if f.lost {
			f.lost = false
			return nil, errBetween
		}
		b := d.ready[d.next]
		d.next++
		if f.err != nil {
			return nil, f.err
		}
		b.Pos = f.pos - d.lead
		lo, hi := int64(0), int64(b.Len())
		lo = max(lo, d.from-b.Pos)
		if d.info.exact && d.length > 0 {
			hi = min(hi, d.length-b.Pos)
			if hi <= 0 {
				return nil, io.EOF
			}
		}
		if lo >= hi {
			continue
		}
		if lo > 0 || hi < int64(b.Len()) {
			b = b.Slice(int(lo), int(hi))
		}
		return b, nil
	}
}

var errBetween = formatError("damaged data between frames")

// read decodes the next frames.
func (d *Reader) read() {
	workers := par.Workers(d.Workers)

	// Keep what the next frames need.
	n := len(d.pieces)
	keep := min(n, warmUp)
	cut := max(0, len(d.main)-maxBack)
	for i := range keep {
		d.pieces[i] = d.pieces[n-keep+i]
		cut = min(cut, max(0, d.pieces[i].from))
	}
	d.pieces = d.pieces[:keep]
	d.main = append(d.main[:0], d.main[cut:]...)
	for i := range d.pieces {
		d.pieces[i].from -= cut
		d.pieces[i].to -= cut
	}
	d.floor = max(0, d.floor-cut)
	d.next = keep

	for len(d.pieces) < keep+batch*workers {
		if !d.add() {
			break
		}
	}
	d.main = slices.Grow(d.main, padding)
	clear(d.main[len(d.main):][:padding])
	main := d.main[:len(d.main)+padding]

	n = len(d.pieces)
	for len(d.ready) < n {
		d.ready = append(d.ready, new(audio.Buffer))
	}
	for len(d.states) < workers {
		d.states = append(d.states, new(state))
	}
	par.EachWorker((n-keep+batch-1)/batch, workers, func(worker, i int) {
		s := d.states[worker]
		s.reset()
		from := keep + i*batch
		for j := max(0, from-warmUp); j < min(n, from+batch); j++ {
			f := &d.pieces[j]
			out := &s.unused
			if j >= from {
				out = d.ready[j]
			}
			out.Reset(f.header.format(), f.header.samples())
			if err := s.decode(f, main, out.Float); err != nil && j >= from {
				f.err = err
			}
		}
	})
}

// add reads a frame. It returns false at the end.
func (d *Reader) add() bool {
	before := d.last
	data, h, lost, err := d.frame()
	if err != nil {
		d.end = err
		if err == io.EOF && d.number+1 < d.info.frames {
			d.end = errCut
		}
		return false
	}
	if d.number%indexStep == 0 && d.number/indexStep == len(d.index) {
		d.index = append(d.index, place{d.base + int64(d.off-len(data)), d.pos})
	}
	f := piece{header: h, pos: d.pos, lost: lost}
	f.err = f.parse(data)
	if lost || !h.same(&before) {
		d.floor = len(d.main)
	}
	f.from = len(d.main) - f.side.back
	if f.from < d.floor {
		f.missing = true
	}
	d.main = append(d.main, data[f.body:]...)
	f.to = len(d.main)
	d.pieces = append(d.pieces, f)
	d.number++
	d.pos += int64(h.samples())
	return true
}

// SeekTo makes Next continue at a sample. It has to read all headers before it that were not
// read before.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return errors.New("mp3: seeking to a negative position")
	}
	d.from = sample
	target := sample + d.lead
	d.pieces, d.main, d.next, d.floor = d.pieces[:0], d.main[:0], 0, 0
	if d.length == 0 {
		return nil
	}

	// Find the frame first.
	at := 0
	for at+1 < len(d.index) && d.index[at+1].sample <= target {
		at++
	}
	if at < len(d.index) {
		if err := d.restart(at); err != nil {
			return err
		}
	} // else nothing was read yet
	for d.pos+int64(d.last.samples()) <= target {
		if !d.add() {
			if d.err != nil {
				return d.err
			}
			break // Next has the end
		}
		d.pieces, d.main, d.floor = d.pieces[:0], d.main[:0], 0
	}

	// Then go back to have all that it needs.
	number := d.number
	at = min(max(0, number-farBack)/indexStep, len(d.index)-1)
	if at < 0 {
		return nil // it is the first one
	}
	if err := d.restart(at); err != nil {
		return err
	}
	for d.number < number && d.add() {
	}
	if d.err != nil {
		return d.err
	}
	// The next call of Next keeps the last two of them.
	d.next = len(d.pieces)
	return nil
}

// restart continues reading at a place of the index.
func (d *Reader) restart(at int) error {
	p := d.index[at]
	if _, err := d.seeker.Seek(p.at, io.SeekStart); err != nil {
		return err
	}
	d.base, d.buf, d.off, d.eof, d.err, d.end = p.at, d.buf[:0], 0, false, nil, nil
	d.number, d.pos = at*indexStep, p.sample
	d.last = d.first
	return nil
}

// Decode reads a whole file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
