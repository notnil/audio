package wav

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"

	"github.com/notnil/audio"
	"github.com/notnil/audio/pcm"
)

// Options changes how a file is written.
type Options struct {
	// Encoding is how to store the samples: one of the little endian encodings,
	// U8, ALaw or MuLaw. By default it is the smallest that holds the samples of
	// the format.
	Encoding pcm.Encoding

	// Samples is the number of samples per channel, if it is known beforehand.
	// The header then has the right size even if the output cannot seek.
	Samples int64

	// Metadata has the tags to store. Those that WAV has no place for are left
	// out, as are pictures.
	Metadata *audio.Metadata

	known bool // Samples is right even if it is zero
}

// Writer writes a file. It implements audio.Writer.
type Writer struct {
	w        io.Writer
	seeker   io.WriteSeeker // or nil
	format   audio.Format
	encoding pcm.Encoding
	declared int64 // size of the samples in the header, or -1

	base     int64 // position of the file in the output
	ds64     int   // positions within the header
	fact     int
	header   int
	size     int64 // of the samples so far, in bytes
	buf      []byte
	finished bool
	err      error
}

// NewWriter writes the header of a file. If w is an io.WriteSeeker, Close puts
// the size into the header. Otherwise the header says that the size is unknown,
// which most programs accept, unless Options has it.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if o == nil {
		o = &Options{}
	}
	e := o.Encoding
	if e == 0 {
		switch {
		case f.Bits == 0:
			e = pcm.F32LE
		case f.Bits <= 8:
			e = pcm.U8
		case f.Bits <= 16:
			e = pcm.S16LE
		case f.Bits <= 24:
			e = pcm.S24LE
		default:
			e = pcm.S32LE
		}
	}
	tag, bits := tagPCM, e.Bits()
	switch e {
	case pcm.F32LE, pcm.F64LE:
		tag, bits = tagFloat, 8*e.Size()
	case pcm.ALaw:
		tag, bits = tagALaw, 8
	case pcm.MuLaw:
		tag, bits = tagMuLaw, 8
	case pcm.U8, pcm.S16LE, pcm.S24LE, pcm.S32LE:
	default:
		return nil, fmt.Errorf("wav: files cannot have samples of type %v", e)
	}
	frame := f.Channels * e.Size()
	if frame > 0xffff || int64(f.SampleRate) > 0xffffffff/int64(frame) {
		return nil, fmt.Errorf("wav: %d channels at %d Hz are too much", f.Channels, f.SampleRate)
	}
	d := &Writer{w: w, format: f, encoding: e, declared: -1}
	if s, ok := w.(io.WriteSeeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, d.base = s, pos
		}
	}
	if o.Samples > 0 || o.known {
		d.declared = o.Samples * int64(frame)
	}

	le := binary.LittleEndian
	h := append([]byte("RIFF"), 0, 0, 0, 0)
	h = append(h, "WAVE"...)
	d.ds64 = len(h)
	h = append(h, "JUNK"...) // becomes a ds64 chunk if the file is large
	h = le.AppendUint32(h, 28)
	h = append(h, make([]byte, 28)...)

	valid := bits
	if tag == tagPCM && f.Bits != 0 {
		valid = min(valid, f.Bits)
	}
	extensible := f.Channels > 2 || bits > 16 && tag == tagPCM || valid != bits ||
		f.Layout != 0 && f.Layout != audio.DefaultLayout(f.Channels)
	size := 18
	stored := tag
	if extensible {
		size, stored = 40, tagExtensible
	} else if tag == tagPCM {
		size = 16
	}
	h = append(h, "fmt "...)
	h = le.AppendUint32(h, uint32(size))
	h = le.AppendUint16(h, uint16(stored))
	h = le.AppendUint16(h, uint16(f.Channels))
	h = le.AppendUint32(h, uint32(f.SampleRate))
	h = le.AppendUint32(h, uint32(f.SampleRate*frame))
	h = le.AppendUint16(h, uint16(frame))
	h = le.AppendUint16(h, uint16(8*e.Size()))
	if size >= 18 {
		h = le.AppendUint16(h, uint16(size-18))
	}
	if extensible {
		h = le.AppendUint16(h, uint16(valid))
		h = le.AppendUint32(h, uint32(f.Speakers()))
		h = le.AppendUint16(h, uint16(tag))
		h = append(h, guidTail...)
	}
	if tag != tagPCM {
		h = append(h, "fact"...)
		h = le.AppendUint32(h, 4)
		d.fact = len(h)
		h = append(h, 0, 0, 0, 0)
	}
	if o.Metadata != nil {
		h = appendInfo(h, o.Metadata)
	}
	h = append(h, "data"...)
	h = append(h, 0, 0, 0, 0)
	d.header = len(h)
	d.setSizes(h, d.declared)
	if _, err := w.Write(h); err != nil {
		return nil, err
	}
	return d, nil
}

func appendInfo(h []byte, m *audio.Metadata) []byte {
	start := len(h)
	h = append(h, "LIST\x00\x00\x00\x00INFO"...)
	empty := len(h)
	for _, t := range infoTags {
		v := m.Get(t[1])
		if v == "" || len(v) > maxMeta/16 {
			continue
		}
		h = append(h, t[0]...)
		h = binary.LittleEndian.AppendUint32(h, uint32(len(v)+1))
		h = append(h, v...)
		h = append(h, make([]byte, 1+(len(v)+1)&1)...)
	}
	if len(h) == empty {
		return h[:start]
	}
	binary.LittleEndian.PutUint32(h[start+4:], uint32(len(h)-start-8))
	return h
}

// setSizes writes the size of the samples to a header, or that it is unknown if
// it is negative.
func (d *Writer) setSizes(h []byte, size int64) {
	le := binary.LittleEndian
	riff, data, samples := uint32(unknown), uint32(unknown), uint32(unknown)
	if size >= 0 {
		total := int64(len(h)) - 8 + size + size&1
		count := size / int64(d.format.Channels*d.encoding.Size())
		if total < unknown {
			riff, data = uint32(total), uint32(size)
		} else {
			copy(h, "RF64")
			copy(h[d.ds64:], "ds64")
			le.PutUint64(h[d.ds64+8:], uint64(total))
			le.PutUint64(h[d.ds64+16:], uint64(size))
			le.PutUint64(h[d.ds64+24:], uint64(count))
		}
		samples = uint32(min(count, unknown))
	}
	le.PutUint32(h[4:], riff)
	le.PutUint32(h[len(h)-4:], data)
	if d.fact > 0 {
		le.PutUint32(h[d.fact:], samples)
	}
}

// Write adds the samples of a buffer. It must have the channels and sample rate
// of the file; the kind and size of the samples may differ.
func (d *Writer) Write(b *audio.Buffer) error {
	if d.err != nil {
		return d.err
	}
	if d.finished {
		return errors.New("wav: write after Close")
	}
	if err := b.Validate(); err != nil {
		return err
	}
	if b.Channels != d.format.Channels || b.SampleRate != d.format.SampleRate {
		return fmt.Errorf("wav: %d channels at %d Hz in a file with %d at %d Hz",
			b.Channels, b.SampleRate, d.format.Channels, d.format.SampleRate)
	}
	// Large buffers go in parts that fit the cache.
	n, step := b.Len(), max(1<<17/(b.Channels*d.encoding.Size()), 1)
	for lo := 0; lo < n; lo += step {
		part := b
		if n > step {
			part = b.Slice(lo, min(lo+step, n))
		}
		d.buf = pcm.Append(d.buf[:0], part, d.encoding)
		if _, d.err = d.w.Write(d.buf); d.err != nil {
			return d.err
		}
		d.size += int64(len(d.buf))
	}
	return nil
}

// Close completes the file. It does not close the writer underneath.
func (d *Writer) Close() error {
	if d.finished || d.err != nil {
		return d.err
	}
	d.finished = true
	// Without a size in the header, readers would take the padding for a sample.
	if d.size&1 != 0 && (d.seeker != nil || d.declared >= 0) {
		if _, d.err = d.w.Write([]byte{0}); d.err != nil {
			return d.err
		}
	}
	if d.size == d.declared {
		return nil
	}
	if d.seeker == nil {
		if d.declared >= 0 {
			d.err = fmt.Errorf("wav: %d bytes of samples, but the header says %d", d.size, d.declared)
		}
		return d.err
	}
	d.err = d.patch()
	return d.err
}

func (d *Writer) patch() error {
	end, err := d.seeker.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	// The header starts with the fields that do not depend on the size, so only
	// the ones that do are written again.
	h := make([]byte, d.header)
	copy(h, "RIFF")
	copy(h[d.ds64:], "JUNK")
	binary.LittleEndian.PutUint32(h[d.ds64+4:], 28)
	d.setSizes(h, d.size)
	put := func(lo, hi int) {
		if err == nil {
			_, err = d.seeker.Seek(d.base+int64(lo), io.SeekStart)
		}
		if err == nil {
			_, err = d.seeker.Write(h[lo:hi])
		}
	}
	put(0, 8)
	put(d.ds64, d.ds64+36)
	if d.fact > 0 {
		put(d.fact, d.fact+4)
	}
	put(d.header-4, d.header)
	if err == nil {
		_, err = d.seeker.Seek(end, io.SeekStart)
	}
	return err
}

// Encode writes a buffer as a complete file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	var opts Options
	if o != nil {
		opts = *o
	}
	opts.Samples, opts.known = int64(b.Len()), true
	d, err := NewWriter(w, b.Format, &opts)
	if err != nil {
		return err
	}
	if err := d.Write(b); err != nil {
		return err
	}
	return d.Close()
}

// Decode reads a complete file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
