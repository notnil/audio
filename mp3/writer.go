package mp3

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/id3"
)

// Writer writes MP3 files.
type Writer struct {
	w      io.Writer
	e      *Encoder
	seeker io.WriteSeeker // or nil if w cannot seek
	at     int64          // of the first frame, for the seeker
	index  int            // of the bitrate of that frame

	places []int64 // where frames begin
	size   int64
	closed bool
	err    error
}

// NewWriter returns a writer of MP3 files for mono or stereo. If w is an io.WriteSeeker, Close
// writes at the start how long the file is. Otherwise players have to guess, and can not remove
// the silence that the encoder adds at the end.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	e, err := NewEncoder(f, o)
	if err != nil {
		return nil, err
	}
	x := &Writer{w: w, e: e}
	if o != nil && o.Metadata != nil {
		if _, err := w.Write(id3.Append(nil, o.Metadata)); err != nil {
			return nil, err
		}
	}
	if s, ok := w.(io.WriteSeeker); ok {
		if x.at, err = s.Seek(0, io.SeekCurrent); err == nil {
			x.seeker = s
		}
	}
	// The first frame needs 192 bytes, and has the bitrate that is nearest to the average.
	h := &e.header
	average := int(e.control.target+float32(8*(headerSize+h.sideSize()))) / 8
	x.index = e.least
	for x.index < 14 && (h.sizeAt(x.index) < 192 || x.index < e.most && h.sizeAt(x.index) < average) {
		x.index++
	}
	_, x.err = w.Write(x.info())
	return x, x.err
}

// Write encodes samples.
func (w *Writer) Write(b *audio.Buffer) error {
	if w.closed {
		return errors.New("mp3: Write after Close")
	}
	if w.err != nil {
		return w.err
	}
	return w.frames(w.e.Encode(b))
}

func (w *Writer) frames(list [][]byte, err error) error {
	n := 0
	for _, f := range list {
		w.places = append(w.places, w.size)
		w.size += int64(len(f))
		n += len(f)
	}
	if err == nil && n > 0 {
		_, err = w.w.Write(bytes.Join(list, nil))
	}
	w.err = err
	return err
}

// Close writes the last frames. It does not close the writer underneath.
func (w *Writer) Close() error {
	if w.closed || w.err != nil {
		w.closed = true
		return w.err
	}
	w.closed = true
	if err := w.frames(w.e.Flush()); err != nil || w.seeker == nil {
		return err
	}
	end, err := w.seeker.Seek(0, io.SeekCurrent)
	if err == nil {
		_, err = w.seeker.Seek(w.at, io.SeekStart)
	}
	if err == nil {
		_, err = w.w.Write(w.info())
	}
	if err == nil {
		_, err = w.seeker.Seek(end, io.SeekStart)
	}
	w.err = err
	return err
}

// info makes the first frame. Its numbers are zero while the size is not known.
func (w *Writer) info() []byte {
	h := &w.e.header
	b := h.append(nil, w.index, false)
	b = append(b, make([]byte, h.sizeAt(w.index)-headerSize)...)
	// Decoders that do not know of it find silence.
	tag := b[headerSize+h.sideSize():]
	name := "Xing"
	if w.e.constant {
		name = "Info"
	}
	copy(tag, name)
	binary.BigEndian.PutUint32(tag[4:], 15) // everything is there
	n := len(w.places)
	total := w.size + int64(len(b))
	if n > 0 {
		binary.BigEndian.PutUint32(tag[8:], uint32(n))
		binary.BigEndian.PutUint32(tag[12:], uint32(total))
	}
	for i := range 100 {
		at := int64(i) * 256 / 100
		if n > 0 {
			at = (w.places[i*n/100] + int64(len(b))) * 256 / total
		}
		tag[16+i] = byte(min(at, 255))
	}
	binary.BigEndian.PutUint32(tag[116:], 50) // the quality, which nobody uses

	// Players look for the name of the encoder that began with this part before they trust the
	// lengths of the silence.
	x := tag[120:]
	copy(x, "LAME-Go")
	x[9] = 4 // average bitrate
	if w.e.constant {
		x[9] = 1
	}
	limit := w.e.header.sampleRate() / 2 * int(layouts()[3*h.version+h.rate][0].starts[w.e.usable[0]]) / lines
	x[10] = byte(min(limit/100, 255))
	x[20] = byte(min(int(bitrates[min(h.version, 1)][2][w.index]), 255))
	end := int64(0)
	if n > 0 {
		end = int64(n*h.samples()) - w.e.samples - Delay
	}
	lengths := Delay<<12 | int(min(max(end, 0), 4095))
	x[21], x[22], x[23] = byte(lengths>>16), byte(lengths>>8), byte(lengths)
	binary.BigEndian.PutUint32(x[28:], uint32(total))
	at := headerSize + h.sideSize() + 120 + 34
	binary.BigEndian.PutUint16(b[at:], checksum(b[:at]))
	return b
}

// checksum is the one of the first frame, a CRC-16.
func checksum(b []byte) (c uint16) {
	for _, v := range b {
		c ^= uint16(v)
		for range 8 {
			c = c>>1 ^ 0xa001*(c&1)
		}
	}
	return c
}

// memory is a file for Encode.
type memory struct {
	b  []byte
	at int
}

func (m *memory) Write(b []byte) (int, error) {
	n := copy(m.b[m.at:], b)
	m.b = append(m.b, b[n:]...)
	m.at += len(b)
	return len(b), nil
}

func (m *memory) Seek(offset int64, whence int) (int64, error) {
	if whence == io.SeekStart {
		m.at = int(offset)
	}
	return int64(m.at), nil
}

// Encode writes a whole file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	m := new(memory)
	x, err := NewWriter(m, b.Format, o)
	if err != nil {
		return err
	}
	if err := x.Write(b); err != nil {
		return err
	}
	if err := x.Close(); err != nil {
		return err
	}
	_, err = w.Write(m.b)
	return err
}
