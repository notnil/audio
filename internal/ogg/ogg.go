// Package ogg reads and writes the pages of Ogg files.
package ogg

import (
	"bytes"
	"encoding/binary"
	"io"
)

// Flags of a page.
const (
	Continued = 1 << iota // it starts in the middle of a packet
	First
	Last
)

const (
	headSize = 27
	maxPage  = headSize + 255 + 255*255
)

// Page is a piece of a stream.
type Page struct {
	Flags byte

	// Granule is the position at the end of the last packet that ends here. What it
	// counts depends on the codec. It is -1 if no packet ends here.
	Granule int64

	Serial   uint32 // names the stream
	Sequence uint32
	Offset   int64 // where it starts in the file

	// Damaged is set if something between the page before and this one is no page.
	Damaged bool

	sizes, body []byte
}

// Size returns the number of bytes in the file.
func (p *Page) Size() int { return headSize + len(p.sizes) + len(p.body) }

// Reader finds pages.
type Reader struct {
	src io.Reader
	buf []byte
	off int
	pos int64 // of off
	err error // of src
}

// NewReader reads pages from r. Offset is where r is in the file.
func NewReader(r io.Reader, offset int64) *Reader { return &Reader{src: r, pos: offset} }

// Reset goes on at another place, to which the caller has moved the source.
func (r *Reader) Reset(offset int64) {
	r.buf, r.off, r.pos, r.err = r.buf[:0], 0, offset, nil
}

// Offset returns where the next page should start.
func (r *Reader) Offset() int64 { return r.pos }

// Ready reports if the next page can be read without more from the source.
func (r *Reader) Ready() bool {
	b := r.buf[r.off:]
	if len(b) < headSize || len(b) < headSize+int(b[26]) {
		return false
	}
	size := headSize + int(b[26])
	for _, s := range b[headSize:size] {
		size += int(s)
	}
	return len(b) >= size
}

func (r *Reader) fill(n int) bool {
	for len(r.buf)-r.off < n {
		if r.err != nil {
			return false
		}
		if cap(r.buf)-r.off < n || cap(r.buf) == len(r.buf) {
			b := r.buf
			if cap(b) < 2*maxPage {
				b = make([]byte, 2*maxPage)
			}
			b = b[:cap(b)]
			r.buf, r.off = b[:copy(b, r.buf[r.off:])], 0
		}
		m, err := r.src.Read(r.buf[len(r.buf):cap(r.buf)])
		r.buf = r.buf[:len(r.buf)+m]
		r.err = err
	}
	return true
}

func (r *Reader) skip(n int) {
	r.off += n
	r.pos += int64(n)
}

// Next returns the next page, or io.EOF. The page is valid until the next call.
func (r *Reader) Next() (*Page, error) {
	damaged := false
	for {
		if !r.fill(headSize) {
			if r.err != io.EOF {
				return nil, r.err
			}
			r.skip(len(r.buf) - r.off)
			return nil, io.EOF
		}
		if p := r.page(); p != nil {
			p.Damaged = damaged
			return p, nil
		}
		damaged = true
		// Look for the next one.
		rest := r.buf[r.off+1:]
		i := bytes.Index(rest, []byte("OggS"))
		if i < 0 {
			i = len(rest) - 3
		}
		r.skip(1 + i)
	}
}

// page reads the page at off if there is one.
func (r *Reader) page() *Page {
	b := r.buf[r.off:]
	if string(b[:4]) != "OggS" || b[4] != 0 {
		return nil
	}
	head := headSize + int(b[26])
	if !r.fill(head) {
		return nil
	}
	size := head
	for _, s := range r.buf[r.off+headSize : r.off+head] {
		size += int(s)
	}
	if !r.fill(size) {
		return nil
	}
	b = r.buf[r.off : r.off+size : r.off+size]
	le := binary.LittleEndian
	if checksum(b) != le.Uint32(b[22:]) {
		return nil
	}
	p := &Page{
		Flags: b[5], Granule: int64(le.Uint64(b[6:])), Serial: le.Uint32(b[14:]),
		Sequence: le.Uint32(b[18:]), Offset: r.pos, sizes: b[headSize:head], body: b[head:],
	}
	r.skip(size)
	return p
}

// Packets puts the packets of a stream together from its pages.
type Packets struct {
	part    []byte // the start of a packet
	open    bool   // part is in use
	started bool
	next    uint32 // sequence number
}

// Reset forgets the pages so far.
func (a *Packets) Reset() { *a = Packets{part: a.part[:0]} }

// Add calls emit for each packet that ends on a page, with memory that is valid until
// emit returns. It reports if pages are missing before this one.
func (a *Packets) Add(p *Page, emit func(packet []byte)) (missing bool) {
	missing = a.started && p.Sequence != a.next
	a.started, a.next = true, p.Sequence+1
	if missing || p.Flags&Continued == 0 {
		a.open = false
	}
	drop := p.Flags&Continued != 0 && !a.open // its start is missing
	body := p.body
	size := 0
	for _, s := range p.sizes {
		size += int(s)
		if s == 255 {
			continue
		}
		data := body[:size:size]
		body, size = body[size:], 0
		switch {
		case drop:
			drop = false
		case a.open:
			a.part = append(a.part, data...)
			a.open = false
			emit(a.part)
		default:
			emit(data)
		}
	}
	if size > 0 && !drop {
		if !a.open {
			a.part = a.part[:0]
		}
		if len(a.part)+size > maxPacket {
			a.open = false
			return missing
		}
		a.part, a.open = append(a.part, body[:size]...), true
	}
	return missing
}

const maxPacket = 1 << 26 // even pictures should be smaller

// Writer writes the pages of one stream.
type Writer struct {
	w        io.Writer
	serial   uint32
	sequence uint32
	flags    byte
	granule  int64 // of the last packet that ends on this page
	sizes    []byte
	body     []byte
	out      []byte
}

// NewWriter writes a stream with a serial number.
func NewWriter(w io.Writer, serial uint32) *Writer {
	return &Writer{w: w, serial: serial, flags: First, granule: -1}
}

// Pending returns the bytes on the page that is not written yet.
func (w *Writer) Pending() int { return len(w.body) }

// Packet adds a packet, which ends at a position.
func (w *Writer) Packet(data []byte, granule int64) error {
	for {
		if len(w.sizes) == 255 {
			if err := w.page(0); err != nil {
				return err
			}
		}
		n := min(len(data), 255)
		w.sizes = append(w.sizes, byte(n))
		w.body = append(w.body, data[:n]...)
		data = data[n:]
		if n < 255 {
			w.granule = granule
			return nil
		}
		if len(w.sizes) == 255 {
			if err := w.page(0); err != nil {
				return err
			}
			w.flags = Continued
		}
	}
}

// Flush ends the page. If last is set, it is the last one of the stream.
func (w *Writer) Flush(last bool) error {
	if last {
		return w.page(Last)
	}
	if len(w.sizes) == 0 {
		return nil
	}
	return w.page(0)
}

func (w *Writer) page(flags byte) error {
	le := binary.LittleEndian
	b := append(w.out[:0], "OggS\x00"...)
	b = append(b, w.flags|flags)
	b = le.AppendUint64(b, uint64(w.granule))
	b = le.AppendUint32(b, w.serial)
	b = le.AppendUint32(b, w.sequence)
	b = le.AppendUint32(b, 0)
	b = append(b, byte(len(w.sizes)))
	b = append(b, w.sizes...)
	b = append(b, w.body...)
	le.PutUint32(b[22:], checksum(b))
	w.out = b
	w.sizes, w.body = w.sizes[:0], w.body[:0]
	w.sequence++
	w.flags, w.granule = 0, -1
	_, err := w.w.Write(b)
	return err
}

// crc has the check sums of a byte with 0 to 7 zero bytes behind it.
var crc = func() (t [8][256]uint32) {
	for i := range 256 {
		c := uint32(i) << 24
		for range 8 {
			c = c<<1 ^ uint32(int32(c)>>31)&0x04c11db7
		}
		t[0][i] = c
	}
	for k := 1; k < 8; k++ {
		for i := range 256 {
			c := t[k-1][i]
			t[k][i] = c<<8 ^ t[0][c>>24]
		}
	}
	return t
}()

// checksum returns that of a page, as if its own field was zero.
func checksum(b []byte) uint32 {
	c := update(0, b[:22])
	c = update(c, []byte{0, 0, 0, 0})
	return update(c, b[26:])
}

func update(c uint32, b []byte) uint32 {
	for len(b) >= 8 {
		x := binary.BigEndian.Uint32(b) ^ c
		y := binary.BigEndian.Uint32(b[4:])
		c = crc[7][x>>24] ^ crc[6][x>>16&255] ^ crc[5][x>>8&255] ^ crc[4][x&255] ^
			crc[3][y>>24] ^ crc[2][y>>16&255] ^ crc[1][y>>8&255] ^ crc[0][y&255]
		b = b[8:]
	}
	for _, v := range b {
		c = c<<8 ^ crc[0][byte(c>>24)^v]
	}
	return c
}

// Sign sets the check sums of all pages in a file, for tests that damage it.
func Sign(file []byte) {
	for {
		i := bytes.Index(file, []byte("OggS"))
		if i < 0 || len(file)-i < headSize {
			return
		}
		file = file[i:]
		size := headSize + int(file[26])
		if size > len(file) {
			return
		}
		for _, s := range file[headSize:size] {
			size += int(s)
		}
		if size > len(file) {
			return
		}
		binary.LittleEndian.PutUint32(file[22:], checksum(file[:size]))
		file = file[size:]
	}
}
