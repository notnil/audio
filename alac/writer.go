package alac

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"strings"

	"github.com/notnil/audio"
)

// Writer writes CAF files. It implements audio.Writer.
type Writer struct {
	w      io.Writer
	seeker io.WriteSeeker // or nil
	base   int64          // of the file in the output
	e      *Encoder
	head   []byte // without the configuration, the table and the packets
	kuki   int64  // where the configuration is in the file
	table  []byte // the sizes of the packets
	count  int64
	size   int64    // of all packets
	kept   [][]byte // if the output cannot seek
	closed bool
	err    error
}

// NewWriter writes the start of a file. If w is no io.WriteSeeker, the packets stay in memory until
// Close, as their sizes go in front of them then.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	if o == nil {
		o = &Options{}
	}
	e, err := NewEncoder(f, o)
	if err != nil {
		return nil, err
	}
	d := &Writer{w: w, e: e}
	if s, ok := w.(io.WriteSeeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, d.base = s, pos
		}
	}
	d.head = d.header(o.Metadata)
	if d.seeker == nil {
		return d, nil
	}
	d.kuki = int64(len(d.head))
	b := appendChunk(d.head, "kuki", e.Config().Append(nil))
	b = binary.BigEndian.AppendUint64(append(b, "data"...), math.MaxUint64) // up to the end of the file
	_, err = w.Write(append(b, 0, 0, 0, 0))
	return d, err
}

func appendChunk(b []byte, kind string, body []byte) []byte {
	b = binary.BigEndian.AppendUint64(append(b, kind...), uint64(len(body)))
	return append(b, body...)
}

func (d *Writer) header(meta *audio.Metadata) []byte {
	be := binary.BigEndian
	c := &d.e.config
	desc := be.AppendUint64(nil, math.Float64bits(float64(c.SampleRate)))
	desc = append(desc, "alac"...)
	desc = be.AppendUint32(desc, map[int]uint32{16: 1, 20: 2, 24: 3, 32: 4}[c.Bits])
	desc = be.AppendUint32(desc, 0) // the packets have different sizes
	desc = be.AppendUint32(desc, uint32(c.PacketSamples))
	desc = be.AppendUint32(desc, uint32(c.Channels))
	desc = be.AppendUint32(desc, 0)
	b := appendChunk([]byte("caff\x00\x01\x00\x00"), "desc", desc)
	if c.Channels > 2 {
		b = appendChunk(b, "chan", append(be.AppendUint32(nil, orders[c.Channels-1].tag), make([]byte, 8)...))
	}
	if meta == nil {
		return b
	}
	info, count := make([]byte, 4), uint32(0)
	for _, t := range meta.Tags {
		if t.Name == "" || t.Value == "" || strings.Contains(t.Name+t.Value, "\x00") || len(info)+len(t.Value) > maxMeta/2 {
			continue
		}
		name := strings.ToLower(t.Name)
		for _, x := range infoTags {
			if t.Name == x[1] {
				name = x[0]
			}
		}
		info = append(append(info, name...), 0)
		info = append(append(info, t.Value...), 0)
		count++
	}
	if count == 0 {
		return b
	}
	be.PutUint32(info, count)
	return appendChunk(b, "info", info)
}

// Write encodes samples.
func (d *Writer) Write(b *audio.Buffer) error {
	if d.closed {
		return errors.New("alac: Write after Close")
	}
	if d.err != nil {
		return d.err
	}
	packets, err := d.e.Encode(b)
	if err != nil {
		return err // the file is still good
	}
	d.err = d.packets(packets)
	return d.err
}

func (d *Writer) packets(packets [][]byte) error {
	for _, p := range packets {
		for shift := 28; shift > 0; shift -= 7 {
			if n := len(p) >> shift; n > 0 {
				d.table = append(d.table, byte(n&127|128))
			}
		}
		d.table = append(d.table, byte(len(p)&127))
		d.count++
		d.size += int64(len(p))
	}
	if d.seeker == nil {
		d.kept = append(d.kept, packets...)
		return nil
	}
	_, err := d.w.Write(bytes.Join(packets, nil))
	return err
}

// Close completes the file. It does not close the writer underneath.
func (d *Writer) Close() error {
	if d.closed || d.err != nil {
		d.closed = true
		return d.err
	}
	d.closed = true
	packets, err := d.e.Flush()
	if err == nil {
		err = d.packets(packets)
	}
	if err == nil {
		err = d.finish()
	}
	d.err = err
	return err
}

func (d *Writer) finish() error {
	be := binary.BigEndian
	c := d.e.Config()
	table := be.AppendUint64(nil, uint64(d.count))
	table = be.AppendUint64(table, uint64(d.e.samples))
	table = be.AppendUint32(table, 0)
	table = be.AppendUint32(table, uint32(d.count*int64(c.PacketSamples)-d.e.samples))
	pakt := appendChunk(nil, "pakt", append(table, d.table...))
	kuki := appendChunk(nil, "kuki", c.Append(nil))
	size := be.AppendUint64([]byte("data"), uint64(d.size+4))
	if d.seeker == nil {
		b := append(append(append(d.head, kuki...), pakt...), size...)
		if _, err := d.w.Write(append(b, 0, 0, 0, 0)); err != nil {
			return err
		}
		_, err := d.w.Write(bytes.Join(d.kept, nil))
		d.kept = nil
		return err
	}
	if _, err := d.w.Write(pakt); err != nil {
		return err
	}
	end, err := d.seeker.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if _, err := d.seeker.Seek(d.base+d.kuki, io.SeekStart); err != nil {
		return err
	}
	if _, err := d.seeker.Write(append(kuki, size...)); err != nil {
		return err
	}
	_, err = d.seeker.Seek(end, io.SeekStart)
	return err
}

// Encode writes a whole CAF file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	d, err := NewWriter(struct{ io.Writer }{w}, b.Format, o)
	if err != nil {
		return err
	}
	if err := d.Write(b); err != nil {
		return err
	}
	return d.Close()
}
