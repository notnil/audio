package vorbis

import (
	"bytes"
	"errors"
	"io"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/ogg"
)

// Writer writes Ogg files. It implements audio.Writer.
type Writer struct {
	w      *ogg.Writer
	e      *Encoder
	last   []byte // one packet waits, since the last one is special
	end    int64  // of last
	start  int64  // of the page
	begun  bool
	closed bool
	err    error
}

// NewWriter returns a writer of Ogg files.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	e, err := NewEncoder(f, o)
	if err != nil {
		return nil, err
	}
	const serial = 0x766f7262 // files with several streams need different ones
	return &Writer{w: ogg.NewWriter(w, serial), e: e}, nil
}

// header writes the first three packets. The sound begins on a new page.
func (w *Writer) header() error {
	if w.begun {
		return nil
	}
	w.begun = true
	for i, h := range w.e.Config().Headers {
		if err := w.w.Packet(h, 0); err != nil {
			return err
		}
		if i != 1 {
			if err := w.w.Flush(false); err != nil {
				return err
			}
		}
	}
	return nil
}

// Write encodes samples.
func (w *Writer) Write(b *audio.Buffer) error {
	if w.closed {
		return errors.New("vorbis: Write after Close")
	}
	if w.err != nil {
		return w.err
	}
	packets, err := w.e.Encode(b)
	if err != nil {
		return err // the file is still good
	}
	w.err = w.packets(packets)
	return w.err
}

func (w *Writer) packets(packets [][]byte) error {
	if err := w.header(); err != nil {
		return err
	}
	for _, p := range packets {
		if w.last != nil {
			if err := w.w.Packet(w.last, w.end); err != nil {
				return err
			}
			if w.end-w.start >= int64(w.e.format.SampleRate) { // pages last a second
				if err := w.w.Flush(false); err != nil {
					return err
				}
				w.start = w.end
			}
		}
		w.end += int64(w.e.Config().Samples(w.last, p))
		w.last = p
	}
	return nil
}

// Close writes the last packets. It does not close the writer underneath.
func (w *Writer) Close() error {
	if w.closed || w.err != nil {
		w.closed = true
		return w.err
	}
	w.closed = true
	packets, err := w.e.Flush()
	if err == nil {
		err = w.packets(packets)
	}
	if err == nil && w.last != nil {
		// The position says how many samples of the last packet belong to the sound.
		err = w.w.Packet(w.last, w.e.samples)
	}
	if err == nil {
		err = w.w.Flush(true)
	}
	w.err = err
	return err
}

// Encode writes a whole Ogg file.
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
