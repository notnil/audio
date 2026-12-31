package aac

import (
	"bytes"
	"errors"
	"fmt"
	"io"

	"github.com/notnil/audio"
)

// Writer writes ADTS files.
type Writer struct {
	w      io.Writer
	e      *Encoder
	header [headerSize]byte
	closed bool
	err    error
}

// NewWriter returns a writer of ADTS files for up to six channels.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	e, err := NewEncoder(f, o)
	if err != nil {
		return nil, err
	}
	c := &e.config
	if c.ChannelConfig > 7 {
		return nil, fmt.Errorf("aac: %w: %d channels in ADTS files", audio.ErrUnsupported, f.Channels)
	}
	x := &Writer{w: w, e: e}
	index := 0
	for rates[index] != c.SampleRate {
		index++
	}
	x.header = [headerSize]byte{0xff, 0xf1, byte(c.Object-1)<<6 | byte(index)<<2 | byte(c.ChannelConfig>>2), byte(c.ChannelConfig&3) << 6, 0, 0x1f, 0xfc}
	return x, nil
}

// Write encodes samples.
func (w *Writer) Write(b *audio.Buffer) error {
	if w.closed {
		return errors.New("aac: Write after Close")
	}
	if w.err != nil {
		return w.err
	}
	packets, err := w.e.Encode(b)
	return w.packets(packets, err)
}

func (w *Writer) packets(packets [][]byte, err error) error {
	for _, p := range packets {
		if err != nil {
			break
		}
		n := len(p) + headerSize
		h := w.header
		h[3] |= byte(n >> 11)
		h[4] = byte(n >> 3)
		h[5] |= byte(n << 5)
		if _, err = w.w.Write(append(h[:], p...)); err != nil {
			break
		}
	}
	w.err = err
	return err
}

// Close writes the last packets. It does not close the writer underneath.
func (w *Writer) Close() error {
	if w.closed || w.err != nil {
		w.closed = true
		return w.err
	}
	w.closed = true
	return w.packets(w.e.Flush())
}

// Encode writes a whole ADTS file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	var out bytes.Buffer
	x, err := NewWriter(&out, b.Format, o)
	if err != nil {
		return err
	}
	if err := x.Write(b); err != nil {
		return err
	}
	if err := x.Close(); err != nil {
		return err
	}
	_, err = w.Write(out.Bytes())
	return err
}
