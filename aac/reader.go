// Package aac encodes and decodes AAC-LC, the codec of most MP4 files. It also decodes HE-AAC
// and HE-AAC v2, which add high frequencies and stereo to AAC-LC at low bitrates.
//
// Decoder and Encoder handle packets as they are in MP4 and Matroska files. Reader
// and Writer are for ADTS files, whose names end in .aac.
package aac

import (
	"bytes"
	"errors"
	"fmt"
	"io"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
)

func init() {
	audio.Register("aac", func(h []byte) bool {
		// MP3 files can start with the same tags, so look for the first frame only.
		_, err := parseHeader(h)
		return err == nil
	}, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

// header is that of an ADTS frame.
type header struct {
	object, rate, channels int
	size                   int // of the header
	length                 int // of the frame with its header
	blocks                 int
	protected              bool
}

const headerSize = 7

var errHeader = formatError("no frame header")

func parseHeader(b []byte) (h header, err error) {
	if len(b) < headerSize || b[0] != 0xff || b[1]&0xf6 != 0xf0 {
		return h, errHeader
	}
	h.object = int(b[2]>>6) + 1
	rate := int(b[2] >> 2 & 15)
	h.channels = int(b[2]&1)<<2 | int(b[3]>>6)
	h.length = int(b[3]&3)<<11 | int(b[4])<<3 | int(b[5]>>5)
	h.blocks = int(b[6]&3) + 1
	h.protected = b[1]&1 == 0
	h.size = headerSize
	if h.protected {
		h.size += 2 * h.blocks
	}
	if rate >= len(rates) || h.length < h.size {
		return h, errHeader
	}
	h.rate = rates[rate]
	return h, nil
}

// same reports if two frames can belong to the same stream.
func (h *header) same(o *header) bool {
	return h.object == o.object && h.rate == o.rate && h.channels == o.channels
}

// batch is how many frames are decoded at once by each goroutine.
const batch = 32

// Reader reads ADTS files. It decodes some frames in advance on several goroutines.
type Reader struct {
	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it. It must be set before the first call of Next.
	Workers int

	src    io.Reader
	seeker io.Seeker
	start  int64 // of the first frame, for the seeker

	buf []byte
	off int // the rest of buf from here on is not used yet
	eof bool
	err error

	first    header
	config   *Config
	format   audio.Format
	decoders []*Decoder
	metadata audio.Metadata

	frames []frame // the frames in this batch; the first one may only prepare the next
	ready  []*audio.Buffer
	errs   []error
	next   int
	number int64 // of the next frame to read
	skip   int64 // samples to drop after seeking
	seeked bool
	before [][]byte // some frames before this batch, which prepare it

	// For HE-AAC.
	follower *Decoder // knows the state before the frames that prepare
	bits     bits
}

type frame struct {
	data []byte // without the header
	pos  int64
	lost bool // damaged data came before it
}

// NewReader reads the start of an ADTS file.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{src: r}
	d.seeker, _ = r.(io.Seeker)
	base := int64(0)
	if d.seeker != nil {
		var err error
		if base, err = d.seeker.Seek(0, io.SeekCurrent); err != nil {
			d.seeker = nil
		}
	}
	skipped := int64(0)
	if d.fill(10) && string(d.buf[:3]) == "ID3" {
		b := d.buf
		size := int64(b[6]&127)<<21 | int64(b[7]&127)<<14 | int64(b[8]&127)<<7 | int64(b[9]&127) + 10
		for skipped = size; size > 0; {
			if !d.fill(1) {
				return nil, errHeader
			}
			n := min(size, int64(len(d.buf)-d.off))
			d.off += int(n)
			size -= n
		}
	}
	data, h, lost, err := d.frame()
	if err == io.EOF || lost {
		return nil, errHeader
	}
	if err != nil {
		return nil, err
	}
	d.first = h
	d.start = base + skipped
	d.config = &Config{Object: h.object, SampleRate: h.rate, ChannelConfig: h.channels, FrameLen: 1024}
	if h.channels == 0 {
		b := newBits(data)
		if b.read(3) != idPCE {
			return nil, formatError("the channels are not known")
		}
		b.pce(d.config, 0)
	}
	if err := d.config.check(); err != nil {
		return nil, err
	}
	d.off -= h.length // read it again
	if h.blocks == 1 && !d.config.detect(data) {
		// Files cut out of others start without the header for high frequencies.
		at := h.length
		for range 63 {
			if !d.fill(at + headerSize) {
				break
			}
			h, err := parseHeader(d.buf[d.off+at:])
			if err != nil || !h.same(&d.first) || h.blocks > 1 || !d.fill(at+h.length) {
				break
			}
			if d.config.detect(d.buf[d.off+at+h.size : d.off+at+h.length]) {
				break
			}
			at += h.length
		}
	}
	x, err := newDecoder(d.config)
	if err != nil {
		return nil, err
	}
	d.format = x.format
	return d, nil
}

// frameLen returns the number of samples that each block gives.
func (d *Reader) frameLen() int64 {
	n := int64(d.config.FrameLen)
	if d.config.SBR && d.config.ExtensionRate != d.config.SampleRate {
		n *= 2
	}
	return n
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

// frame returns the data of the next frame. If the header is damaged, it looks for
// the next two that fit together.
func (d *Reader) frame() (data []byte, h header, lost bool, err error) {
	for {
		if !d.fill(headerSize) {
			if d.err != nil {
				return nil, h, lost, d.err
			}
			if left := d.buf[d.off:]; !lost && len(left) > 0 && !bytes.HasPrefix([]byte("TAG"), left[:min(3, len(left))]) {
				d.off = len(d.buf)
				return nil, h, lost, formatError("the file is cut off")
			}
			return nil, h, lost, io.EOF
		}
		h, err = parseHeader(d.buf[d.off:])
		if err == nil && (d.first.rate == 0 || h.same(&d.first)) {
			whole := d.fill(h.length)
			good := whole
			if good && (lost || d.first.rate == 0) && d.fill(h.length+headerSize) {
				n, err := parseHeader(d.buf[d.off+h.length:])
				good = err == nil && n.same(&h)
			}
			if good {
				data = d.buf[d.off+h.size : d.off+h.length : d.off+h.length]
				d.off += h.length
				return data, h, lost, nil
			}
			if !whole && !lost && d.first.rate != 0 {
				if d.err != nil {
					return nil, h, lost, d.err
				}
				d.off = len(d.buf)
				return nil, h, lost, formatError("the file is cut off")
			}
		}
		if string(d.buf[d.off:d.off+3]) == "TAG" && d.eof && len(d.buf)-d.off == 128 {
			d.off = len(d.buf) // an ID3v1 tag
			continue
		}
		lost = true
		d.off++
	}
}

// Format returns the format of the samples, which are in floating point.
func (d *Reader) Format() audio.Format { return d.format }

// Config describes the stream.
func (d *Reader) Config() Config { return *d.config }

// Len returns -1, as ADTS files do not tell how long they are.
func (d *Reader) Len() int64 { return -1 }

// Metadata returns no tags, as this package does not read them.
func (d *Reader) Metadata() *audio.Metadata { return &d.metadata }

// Next returns the next samples.
func (d *Reader) Next() (*audio.Buffer, error) {
	for {
		if d.next == len(d.frames) {
			if d.err != nil {
				return nil, d.err
			}
			if err := d.read(); err != nil {
				return nil, err
			}
		}
		i := d.next
		d.next++
		if err := d.errs[i]; err != nil {
			d.errs[i] = nil
			return nil, err
		}
		if d.frames[i].lost {
			d.frames[i].lost = false
			d.next--
			return nil, formatError("damaged data between frames")
		}
		b := d.ready[i]
		b.Pos = d.frames[i].pos
		if d.skip > 0 {
			n := min(d.skip, int64(b.Len()))
			d.skip -= n
			if int(n) == b.Len() {
				continue
			}
			b = b.Slice(int(n), b.Len())
		}
		return b, nil
	}
}

// read decodes the next frames.
func (d *Reader) read() error {
	workers := par.Workers(d.Workers)
	d.frames, d.next = d.frames[:0], 0
	size := d.frameLen()
	var end error
	var packets []byte // memory for them
	for len(d.frames) < batch*workers {
		data, h, lost, err := d.frame()
		if err != nil {
			end = err
			break
		}
		if cap(packets)-len(packets) < len(data) {
			packets = make([]byte, 0, max(batch*len(data), 1<<12))
		}
		at := len(packets)
		packets = append(packets, data...)
		f := frame{packets[at:len(packets):len(packets)], d.number * size, lost}
		if h.blocks > 1 {
			// These are rare, so it is fine that they are split by decoding them.
			if h.protected {
				end = fmt.Errorf("aac: %w: check sums between blocks", audio.ErrUnsupported)
				break
			}
			parts, err := d.split(f.data, h.blocks)
			if err != nil {
				end = err
				break
			}
			for _, p := range parts {
				f.data, f.pos = p, d.number*size
				d.frames = append(d.frames, f)
				f.lost = false
				d.number++
			}
			continue
		}
		d.frames = append(d.frames, f)
		d.number++
	}
	if end != nil && end != io.EOF {
		// It comes behind the frames before it.
		var damage *audio.FormatError
		if errors.As(end, &damage) {
			d.eof, d.off = true, len(d.buf)
		} else {
			d.err = end
		}
	}
	n := len(d.frames)
	if n == 0 {
		return end
	}
	for len(d.ready) < max(n, batch*workers) {
		d.ready = append(d.ready, new(audio.Buffer))
	}
	d.errs = append(d.errs[:0], make([]error, n)...)
	for len(d.decoders) < workers {
		x, err := newDecoder(d.config)
		if err != nil {
			return err
		}
		d.decoders = append(d.decoders, x)
	}
	if d.config.SBR {
		if err := d.decodeHigh(workers); err != nil {
			return err
		}
	} else if workers == 1 {
		x := d.decoders[0]
		if d.seeked {
			x.Reset()
			if len(d.before) > 0 {
				x.Decode(d.before[len(d.before)-1])
			}
			d.seeked = false
		}
		d.decode(x, 0, n)
		d.before = append(d.before[:0], d.frames[n-1].data)
	} else {
		d.seeked = true // no decoder will have the state after the last frame
		par.EachWorker((n+batch-1)/batch, workers, func(worker, i int) {
			x := d.decoders[worker]
			x.Reset()
			if i > 0 {
				x.Decode(d.frames[i*batch-1].data) // only for what it leaves to the next one
			} else if len(d.before) > 0 {
				x.Decode(d.before[len(d.before)-1])
			}
			d.decode(x, i*batch, min(n, (i+1)*batch))
		})
		d.before = append(d.before[:0], d.frames[n-1].data)
	}
	if end != nil && end != io.EOF && d.err == nil {
		d.err = nil
		d.frames = append(d.frames, frame{})
		d.errs = append(d.errs, end)
		d.ready = append(d.ready, new(audio.Buffer))
	}
	return nil
}

// decode decodes some of the frames.
func (d *Reader) decode(x *Decoder, from, to int) {
	for i := from; i < to; i++ {
		var b *audio.Buffer
		b, d.errs[i] = x.Decode(d.frames[i].data)
		if b != nil {
			x.out, *d.ready[i] = *d.ready[i], x.out
		}
	}
}

// prepare is how many packets of HE-AAC to decode before others for the same samples as from a decoder that
// started long before: one for the core, one for the high frequencies, and one whose last samples
// are right.
const prepare = 3

// decodeHigh decodes the frames of HE-AAC.
func (d *Reader) decodeHigh(workers int) error {
	n := len(d.frames)
	if d.config.PS || workers == 1 {
		// These need all packets in order.
		x := d.decoders[0]
		if d.seeked {
			x.Reset()
			for _, p := range d.before {
				x.Decode(p)
			}
			d.before, d.seeked = d.before[:0], false
		}
		d.decode(x, 0, n)
		return nil
	}

	if d.follower == nil {
		x, err := newDecoder(d.config)
		if err != nil {
			return err
		}
		d.follower = x
	}
	if d.seeked {
		d.follower.Reset()
		d.seeked = false
	}
	// All packets, with those before this batch.
	packets := d.before
	for i := range d.frames {
		packets = append(packets, d.frames[i].data)
	}
	first := len(d.before)
	pieces, good := make([][]piece, len(packets)), make([]bool, len(packets))
	par.EachWorker((len(packets)+batch-1)/batch, workers, func(worker, i int) {
		x := d.decoders[worker]
		for j := i * batch; j < min(len(packets), (i+1)*batch); j++ {
			pieces[j], good[j] = x.scan(packets[j])
		}
	})
	// The state before the first packet that prepares each part.
	parts := (n + batch - 1) / batch
	states := make([]snapshot, parts)
	last := max(len(packets)-prepare, 0)
	h := d.follower.high
	for i := range states {
		if first+i*batch <= prepare {
			states[i] = h.snapshot()
		}
	}
	for j := range last {
		if i := j + prepare - first; i >= 0 && i%batch == 0 && i/batch < parts {
			states[i/batch] = h.snapshot()
		}
		h.follow(&d.bits, packets[j], pieces[j], good[j])
	}
	par.EachWorker(parts, workers, func(worker, i int) {
		x := d.decoders[worker]
		x.Reset()
		x.high.restore(states[i])
		for j := max(first+i*batch-prepare, 0); j < first+i*batch; j++ {
			x.Decode(packets[j])
		}
		d.decode(x, i*batch, min(n, (i+1)*batch))
	})
	d.before = append([][]byte(nil), packets[last:]...)
	return nil
}

// split finds the raw data blocks of a frame.
func (d *Reader) split(data []byte, n int) ([][]byte, error) {
	x, err := newDecoder(d.config)
	if err != nil {
		return nil, err
	}
	var parts [][]byte
	x.out.Reset(x.format, x.config.FrameLen)
	x.b.reset(data)
	for range n {
		from := x.b.pos / 8
		if err := x.block(x.out.Float); err != nil {
			return nil, err
		}
		parts = append(parts, data[from:x.b.pos/8])
	}
	return parts, nil
}

// SeekTo makes Next continue at a sample. It reads the headers of all frames before
// it.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return errors.New("aac: seeking to a negative position")
	}
	if _, err := d.seeker.Seek(d.start, io.SeekStart); err != nil {
		return err
	}
	d.buf, d.off, d.eof, d.err = d.buf[:0], 0, false, nil
	d.frames, d.next, d.before, d.number = d.frames[:0], 0, nil, 0
	d.seeked = true
	size := d.frameLen()
	need := int64(1)
	if d.config.SBR {
		need = 64 // up to a header, which tells how the high frequencies are divided
	}
	for d.number < sample/size {
		data, h, _, err := d.frame()
		if err != nil {
			if err == io.EOF {
				d.skip = 0
				return nil
			}
			return err
		}
		if d.number+int64(h.blocks) > sample/size {
			d.off -= h.length // the start is in the middle of it
			break
		}
		d.number += int64(h.blocks)
		if left := sample/size - d.number; left < need && h.blocks == 1 {
			d.before = append(d.before, bytes.Clone(data))
		}
	}
	d.skip = sample - d.number*size
	return nil
}

// Decode reads a whole ADTS file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
