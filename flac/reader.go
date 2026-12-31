// Package flac encodes and decodes FLAC, which keeps every sample as it is. Files can be plain
// ones or have Ogg around FLAC.
package flac

import (
	"bytes"
	"crypto/md5"
	"encoding/binary"
	"fmt"
	"hash"
	"io"
	"math"
	"runtime"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/pack"
	"github.com/notnil/audio/internal/par"
)

func init() {
	audio.Register("flac", func(head []byte) bool {
		return bytes.HasPrefix(head, []byte("fLaC")) ||
			len(head) > 28 && string(head[:4]) == "OggS" && oggStart(head[28:]) != nil
	},
		func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

// Reader decodes a file, also one with Ogg around FLAC. It implements audio.Reader. It works on several frames
// at once, but only during calls of its methods.
type Reader struct {
	src    io.Reader
	seeker io.Seeker // or nil
	info   StreamInfo
	head   StreamInfo // of the first stream in an Ogg file
	meta   audio.Metadata
	ogg    *oggSource // or nil, else it is also src
	length int64      // of an Ogg file that can seek
	points []seekPoint
	end    int64 // size of the source, if it can seek

	// The bytes from lo to hi in buf are read but not used yet. Behind them is
	// room for loads that go too far.
	buf    []byte
	lo, hi int
	base   int64 // position of buf in the source
	srcErr error // of the last read
	short  bool  // the last read gave less than asked for

	start  int64 // position of the first frame, if the source can seek
	pos    int64 // the sample that comes next
	first  int64 // what the headers call the first sample
	origin int64 // where the current stream starts
	lost   bool  // pos may be wrong, as after damage
	unit   int   // samples in each frame, if they are numbered, or countsSamples
	spent  int   // bytes that were searched more than once

	workers int
	jobs    []job
	next    int // the first job that is not returned yet
	ready   int // number of jobs in use
	spaces  []scratch
	err     error // what to return after the jobs

	hash    hash.Hash // or nil
	raw     [][]byte  // samples to add to hash
	rawNext [][]byte
}

// job is a frame to decode.
type job struct {
	h    frameHeader
	data []byte // from the header to the check sum, with what follows
	size int    // without what follows, but with the check sum
	out  audio.Buffer
	err  error
}

const (
	padding    = 16
	readSize   = 1 << 16
	batchTotal = 1 << 15 // samples per channel for each worker

	countsSamples = -1
)

// NewReader reads the start of a file. If r is an io.Seeker, the reader can seek.
// Data without a header, as from a broadcast, works if it holds complete frames
// that describe themselves.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{src: r, length: -1, workers: runtime.GOMAXPROCS(0)}
	if s, ok := r.(io.Seeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			end, err := s.Seek(0, io.SeekEnd)
			if err != nil {
				return nil, err
			}
			if _, err := s.Seek(pos, io.SeekStart); err != nil {
				return nil, err
			}
			d.seeker, d.base, d.end = s, pos, end
		}
	}
	b, err := d.peek(10)
	if err != nil {
		return nil, err
	}
	if len(b) == 10 && string(b[:3]) == "ID3" {
		// Some programs put such tags in front although they do not belong there.
		size := int(b[6]&127)<<21 | int(b[7]&127)<<14 | int(b[8]&127)<<7 | int(b[9]&127)
		if err := d.skip(size + 10); err != nil {
			return nil, err
		}
		if b, err = d.peek(4); err != nil {
			return nil, err
		}
	}
	if bytes.HasPrefix(b, []byte("OggS")) {
		if err := d.oggReader(); err != nil {
			if err == io.EOF {
				err = frameError("no stream with FLAC in the Ogg file")
			}
			return nil, err
		}
		d.head = d.info
		return d, nil
	}
	bare := !bytes.HasPrefix(b, []byte("fLaC"))
	if !bare {
		d.lo += 4
		if err := d.readMetadata(); err != nil {
			return nil, err
		}
	}
	if d.info.SampleRate == 0 {
		// Take the format from the first frame. Look for it only near the start,
		// so that other files are turned down soon.
		if _, err := d.peek(1 << 16); err != nil {
			return nil, err
		}
		i, h := d.sync(d.lo, min(d.hi, d.lo+1<<16))
		if i < 0 {
			return nil, frameError("not a FLAC file")
		}
		d.lo = i
		if _, size, err := d.frame(); size == 0 || err != nil {
			return nil, frameError("not a FLAC file")
		}
		d.info.Format = h.format(&d.info)
		d.lost = true
	}
	d.info.Layout = parseLayout(&d.meta, d.info.Channels)
	d.start = d.base + int64(d.lo)
	d.head = d.info
	return d, nil
}

// VerifyMD5 makes the reader compare the check sum of all samples with the one in
// the file, if there is one. Next then returns an error instead of io.EOF if they
// differ. Without it, only the check sum of each frame is compared, which finds
// damage just as well, but not errors of the program that made the file. It takes
// extra time. Call it before the first call of Next. SeekTo turns it off.
func (d *Reader) VerifyMD5() {
	if d.info.MD5 != [16]byte{} && !d.lost && d.first == 0 && d.pos == 0 && d.ready == 0 {
		d.hash = md5.New()
	}
}

// Info returns what the start of the file says.
func (d *Reader) Info() StreamInfo { return d.head }

// Format returns the format of the samples. Ogg files can have several streams behind each other,
// and buffers from later ones can have another format.
func (d *Reader) Format() audio.Format { return d.head.Format }

// Metadata returns the tags and pictures of the file.
func (d *Reader) Metadata() *audio.Metadata { return &d.meta }

// Len returns the number of samples per channel, or -1 if the file does not say.
func (d *Reader) Len() int64 {
	if d.ogg != nil {
		return d.length // others may follow the first stream
	}
	if d.info.Samples == 0 {
		return -1
	}
	return d.info.Samples
}

// need makes the bytes up to an index of buf available if the source has them.
// It keeps those from lo on, whose index does not change.
func (d *Reader) need(hi int) {
	empty := 0
	for d.hi < hi && d.srcErr == nil {
		if want := max(hi, d.hi+readSize) + padding; want > len(d.buf) {
			grown := make([]byte, max(want, 2*len(d.buf)))
			copy(grown[d.lo:], d.buf[d.lo:d.hi])
			d.buf = grown
		}
		room := d.buf[d.hi:min(len(d.buf)-padding, d.hi+max(readSize, hi-d.hi))]
		n, err := d.src.Read(room)
		d.hi += n
		d.srcErr, d.short = err, n < len(room)
		if n > 0 {
			empty = 0
		} else if empty++; empty == 100 && err == nil {
			d.srcErr = io.ErrNoProgress
		}
	}
	if d.srcErr != nil && len(d.buf) >= d.hi+padding {
		clear(d.buf[d.hi : d.hi+padding])
	}
}

// compact moves the bytes that are left to the front of buf, if there are few.
func (d *Reader) compact() {
	if d.lo == d.hi || d.hi-d.lo < d.lo/4 {
		copy(d.buf, d.buf[d.lo:d.hi])
		d.base += int64(d.lo)
		d.hi -= d.lo
		d.lo = 0
	}
}

// peek returns the next n bytes, or fewer at the end.
func (d *Reader) peek(n int) ([]byte, error) {
	d.need(d.lo + n)
	b := d.buf[d.lo:min(d.lo+n, d.hi)]
	if len(b) < n && d.srcErr != nil && d.srcErr != io.EOF {
		return nil, d.srcErr
	}
	return b, nil
}

// sync finds the next frame header between two indexes of buf.
func (d *Reader) sync(lo, hi int) (int, frameHeader) {
	for {
		i := bytes.IndexByte(d.buf[lo:hi], 0xff)
		if i < 0 {
			return -1, frameHeader{}
		}
		lo += i
		if h, ok := parseHeader(d.buf[lo:min(lo+maxHeader, d.hi)], &d.info); ok {
			return lo, h
		}
		lo++
	}
}

// follows reports if a header is that of the frame behind o.
func (d *Reader) follows(h, o *frameHeader) bool {
	if h.variable != o.variable {
		return false
	}
	switch h.number {
	case o.number + uint64(o.block):
		// Old files count samples without saying so.
		if !h.variable && (d.unit == 0 || o.number > 0) {
			d.unit = countsSamples
		}
		return true
	case o.number + 1:
		if !h.variable && d.unit != countsSamples {
			d.unit = o.block
			return true
		}
	}
	return false
}

func (d *Reader) checksum(at int) uint16 { return binary.BigEndian.Uint16(d.buf[at-2:]) }

// frame finds the end of the frame at lo. The size includes the check sum, which
// is right. It is zero at the end of the source.
func (d *Reader) frame() (h frameHeader, size int, err error) {
	d.need(d.lo + maxHeader)
	if d.lo == d.hi {
		if d.srcErr != io.EOF {
			return h, 0, d.srcErr
		}
		return h, 0, nil
	}
	h, ok := parseHeader(d.buf[d.lo:d.hi], &d.info)
	if !ok {
		return h, 0, frameError("no frame where one should start")
	}
	limit := d.lo + h.largest()
	from := d.lo // the part before is in crc
	var crc uint16
	sure := true
	for i := d.lo + h.size + 2; i < limit; {
		if i+maxHeader >= d.hi {
			d.need(min(i+readSize, limit) + maxHeader)
		}
		hi := min(limit, d.hi)
		if d.srcErr == nil {
			hi = min(limit, d.hi-maxHeader)
		}
		if i >= hi {
			break
		}
		j, next := d.sync(i, hi)
		if j < 0 {
			i = hi
			continue
		}
		crc = crc16(crc, d.buf[from:j-2])
		from = j - 2
		if crc == d.checksum(j) {
			if d.follows(&next, &h) {
				return h, j - d.lo, nil
			}
			sure = false
			break
		}
		i = j + 1
	}
	if d.srcErr != nil && d.srcErr != io.EOF {
		return h, 0, d.srcErr
	}
	if sure && d.srcErr == io.EOF && d.hi <= limit && d.hi-d.lo > h.size+2 && from <= d.hi-2 &&
		crc16(crc, d.buf[from:d.hi-2]) == d.checksum(d.hi) {
		return h, d.hi - d.lo, nil
	}
	// There is no frame behind this one, or a wrong one. Decoding tells the size.
	// A right check sum in front of a header that does not follow is no proof,
	// as that is also so if there is another frame between.
	d.spent += min(d.hi, limit) - d.lo
	var out audio.Buffer
	var s scratch
	out.Reset(h.format(&d.info), h.block)
	n, err := decodeFrame(&out, &h, d.buf[d.lo:min(limit, d.hi)], &s)
	if err != nil {
		return h, 0, err
	}
	if n += 2; d.lo+n > d.hi || crc16(0, d.buf[d.lo:d.lo+n-2]) != d.checksum(d.lo+n) {
		return h, 0, frameError("the check sum of a frame is wrong")
	}
	return h, n, nil
}

// recover moves on to the next header after damage. It moves the data in buf.
func (d *Reader) recover() {
	d.lost = true
	i := d.lo + 1
	if d.spent > 1<<26+int(min(8*(d.base+int64(d.lo)), math.MaxInt/2)) {
		// Data that is made to look like many frames would take forever.
		i = d.hi
	}
	for {
		d.need(i + maxHeader)
		hi := d.hi
		if d.srcErr == nil {
			hi -= maxHeader - 1 // a header behind that may be incomplete
		}
		if j, _ := d.sync(min(i, hi), hi); j >= 0 {
			d.lo = j
			return
		}
		d.lo = hi
		if d.srcErr != nil {
			return
		}
		d.compact()
		i = d.lo
	}
}

// sampleOf returns the position of a frame, or -1 if its header does not tell.
func (d *Reader) sampleOf(h *frameHeader) int64 {
	switch {
	case h.variable || d.unit == countsSamples || h.number == 0:
		return int64(h.number)
	case d.unit > 0:
		return int64(h.number) * int64(d.unit)
	case d.info.MinBlock == d.info.MaxBlock && d.info.MaxBlock > 0:
		return int64(h.number) * int64(d.info.MaxBlock)
	}
	return -1
}

// Next returns the next samples, or io.EOF after the last ones. A
// *audio.FormatError reports damage, and the next call continues with the next
// frame that is not damaged.
func (d *Reader) Next() (*audio.Buffer, error) {
	for d.next == d.ready {
		if d.err != nil {
			if d.err == io.EOF && d.ogg != nil {
				if err := d.chain(); err == nil {
					continue
				} else if err != io.EOF {
					if _, ok := err.(*audio.FormatError); !ok {
						d.err = err
						return nil, err
					}
					d.forget(0)
					d.err = io.EOF // so that the next call looks for the stream behind it
					return nil, err
				}
				d.err = io.EOF
			}
			err := d.err
			if _, ok := err.(*audio.FormatError); ok {
				d.err = nil
				if d.recover(); d.lo == d.hi && d.srcErr != nil {
					d.err = d.srcErr
				}
			}
			return nil, err
		}
		d.batch()
	}
	j := &d.jobs[d.next]
	d.next++
	if j.err != nil {
		return nil, j.err
	}
	return &j.out, nil
}

// batch decodes the next frames.
func (d *Reader) batch() {
	d.next, d.ready = 0, 0
	d.compact()
	total := 0
	for {
		h, size, err := d.frame()
		if err != nil || size == 0 {
			d.finish(err)
			break
		}
		if d.ready == len(d.jobs) {
			d.jobs = append(d.jobs, job{})
		}
		j := &d.jobs[d.ready]
		d.ready++
		j.h, j.size = h, size
		j.data = d.buf[d.lo : d.lo+size : d.lo+size+8]
		j.out.Reset(h.format(&d.info), h.block)
		if pos := d.sampleOf(&h); pos >= 0 && d.lost {
			d.pos = max(0, pos-d.first)
		}
		d.lost = false
		j.out.Pos = d.origin + d.pos
		d.pos += int64(h.block)
		d.lo += size
		total += h.block
		if d.workers == 1 || total >= batchTotal*d.workers {
			break
		}
		if d.short && d.srcErr == nil && d.hi-d.lo < d.info.MaxFrame+maxHeader {
			break // do not wait for more of a live stream
		}
	}
	jobs := d.jobs[:d.ready]
	if n := min(d.workers, len(jobs)); len(d.spaces) < n {
		d.spaces = make([]scratch, d.workers)
	}
	if d.hash == nil {
		d.decode(jobs, nil)
		return
	}
	for len(d.rawNext) < len(jobs) {
		d.rawNext = append(d.rawNext, nil)
	}
	d.decode(jobs, d.rawNext)
	d.raw, d.rawNext = d.rawNext[:len(jobs)], d.raw[:cap(d.raw)]
	if d.workers == 1 || d.err != nil {
		d.addRaw()
	}
	if d.err == io.EOF && [16]byte(d.hash.Sum(nil)) != d.info.MD5 {
		d.err = frameError("the check sum of all samples is wrong")
	}
}

// addRaw adds waiting samples to the check sum.
func (d *Reader) addRaw() {
	for i, b := range d.raw {
		d.hash.Write(b)
		d.raw[i] = b[:0]
	}
	d.raw = d.raw[:0]
}

// decode decodes frames, and at the same time adds the samples of the ones before
// to the check sum.
func (d *Reader) decode(jobs []job, raw [][]byte) {
	n := len(jobs)
	if len(d.raw) > 0 && raw != nil {
		n++
	}
	par.EachWorker(n, d.workers, func(worker, i int) {
		if n > len(jobs) {
			if i == 0 {
				d.addRaw()
				return
			}
			i--
		}
		j := &jobs[i]
		size, err := decodeFrame(&j.out, &j.h, j.data[:cap(j.data)], &d.spaces[worker])
		if err == nil && size != j.size-2 {
			err = frameError("a frame has %d bytes, but should have %d", size+2, j.size)
		}
		j.err = err
		if raw != nil {
			raw[i] = raw[i][:0]
			if err == nil {
				raw[i] = appendRaw(raw[i], &j.out)
			}
		}
	})
}

// appendRaw adds samples in the form that the check sum is about.
func appendRaw(b []byte, s *audio.Buffer) []byte {
	size := (s.Bits + 7) / 8
	n := s.Len() * s.Channels * size
	if cap(b)-len(b) < n {
		b = append(make([]byte, 0, len(b)+n), b...)
	}
	pack.Bytes(b[len(b):len(b)+n], s.Int, size, 0)
	return b[:len(b)+n]
}

// finish sets the error to return after the frames that are ready.
func (d *Reader) finish(err error) {
	d.err = err
	if err == nil {
		d.err = io.EOF
		if d.info.Samples > 0 && d.first+d.pos < d.info.Samples {
			d.err = frameError("the file ends after %d of %d samples", d.pos, d.info.Samples)
		}
	} else if _, ok := err.(*audio.FormatError); ok && d.info.Samples > 0 && d.first+d.pos >= d.info.Samples {
		// All is there, so what follows is something else, such as a tag.
		d.err = io.EOF
	}
}

// SeekTo makes Next continue at a sample.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return fmt.Errorf("flac: cannot seek to sample %d", sample)
	}
	d.hash = nil
	d.next, d.ready = 0, 0
	if d.ogg != nil {
		if err := d.seekOgg(sample); err != nil || d.err != nil {
			return err
		}
		return d.advance(sample)
	}

	if d.unit == 0 {
		// The numbers of the first two frames tell what they count.
		if err := d.jump(d.start); err != nil {
			return err
		}
		d.frame()
	}

	// The frame that has the sample starts at lo or behind it, and before hi.
	lo, hi := d.start, d.end
	loSample, hiSample := int64(0), d.info.Samples
	for _, p := range d.points {
		if at := d.start + p.offset; p.sample <= sample && at < d.end {
			lo, loSample = max(lo, at), p.sample
		} else if at > lo && at < hi {
			hi, hiSample = at, p.sample
			break
		}
	}
	if d.info.Samples > 0 && sample >= d.info.Samples {
		d.pos, d.err = d.info.Samples, io.EOF
		return nil
	}
	// A few large frames are faster to read in order than to search.
	near := int64(max(1<<16, 2*d.info.MaxFrame))
	for tries := 0; hi-lo > near && tries < 40; tries++ {
		at := lo + (hi-lo)/2
		if hiSample > loSample && tries < 8 {
			// Guess from the average size, a little early.
			share := float64(sample-loSample) / float64(hiSample-loSample)
			at = lo + int64(share*float64(hi-lo)) - near/4
			at = min(max(at, lo+near/8), hi-near/8)
		}
		if err := d.jump(at); err != nil {
			return err
		}
		h, found := d.goodFrame(hi)
		if !found {
			hi = at
			hiSample = max(hiSample, sample+1)
			continue
		}
		pos := d.sampleOf(&h)
		if pos < 0 {
			break // the frames do not tell where they are
		}
		if pos <= sample {
			lo, loSample = d.base+int64(d.lo), pos
			if sample < pos+int64(h.block) {
				break
			}
		} else {
			hi, hiSample = at, pos
		}
	}
	if err := d.jump(lo); err != nil {
		return err
	}
	d.pos, d.lost = loSample, lo != d.start
	return d.advance(sample)
}

// advance decodes until a sample is the next one.
func (d *Reader) advance(sample int64) error {
	for {
		b, err := d.Next()
		if err == io.EOF {
			d.err = err
			return nil
		}
		if _, damaged := err.(*audio.FormatError); damaged {
			continue
		}
		if err != nil {
			return err
		}
		if end := b.Pos + int64(b.Len()); end > sample {
			d.next--
			if skip := int(sample - b.Pos); skip > 0 {
				for i := range b.Int {
					b.Int[i] = b.Int[i][skip:]
				}
				b.Pos = sample
			}
			return nil
		}
	}
}

// goodFrame moves to the next frame with a right check sum that starts before a
// position in the source.
func (d *Reader) goodFrame(before int64) (frameHeader, bool) {
	for first := true; ; first = false {
		d.need(d.lo + maxHeader)
		if _, ok := parseHeader(d.buf[d.lo:d.hi], &d.info); !ok || !first {
			d.recover()
			d.compact()
		}
		if d.base+int64(d.lo) >= before || d.lo == d.hi {
			return frameHeader{}, false
		}
		if h, size, err := d.frame(); err == nil && size > 0 {
			return h, true
		}
	}
}

// jump continues at a position of the source.
func (d *Reader) jump(at int64) error {
	d.forget(at)
	_, err := d.seeker.Seek(at, io.SeekStart)
	return err
}

// forget drops what was read.
func (d *Reader) forget(at int64) {
	d.err, d.srcErr = nil, nil
	d.next, d.ready = 0, 0
	d.lo, d.hi, d.base = 0, 0, at
}

// Decode reads a complete file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
