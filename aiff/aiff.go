// Package aiff reads and writes AIFF files with uncompressed samples, and AIFF-C files, which can
// also have floating point, little endian, A-law and mu-law samples.
//
// Importing it lets audio.Open read such files.
package aiff

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"math/bits"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/id3"
	"github.com/notnil/audio/pcm"
)

func init() {
	audio.Register("aiff", match, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

func match(head []byte) bool {
	return len(head) >= 12 && string(head[:4]) == "FORM" && (string(head[8:12]) == "AIFF" || string(head[8:12]) == "AIFC")
}

func formatError(format string, args ...any) error {
	return &audio.FormatError{Format: "aiff", Reason: fmt.Sprintf(format, args...)}
}

// maxMeta limits how much of a chunk other than the samples is read.
const maxMeta = 1 << 26

// textChunks has the names of the chunks with tags.
var textChunks = [...][2]string{
	{"NAME", "TITLE"},
	{"AUTH", "ARTIST"},
	{"(c) ", "COPYRIGHT"},
	{"ANNO", "COMMENT"},
}

// kind is a way to store samples in AIFF-C.
type kind struct {
	name     string
	encoding pcm.Encoding // or zero if the size of the samples tells
}

var kinds = [...]kind{
	{"NONE", 0}, {"twos", 0}, {"sowt", 0}, {"in24", pcm.S24BE}, {"in32", pcm.S32BE}, {"42ni", pcm.S24LE}, {"23ni", pcm.S32LE},
	{"fl32", pcm.F32BE}, {"FL32", pcm.F32BE}, {"fl64", pcm.F64BE}, {"FL64", pcm.F64BE}, {"raw ", pcm.U8},
	{"alaw", pcm.ALaw}, {"ALAW", pcm.ALaw}, {"ulaw", pcm.MuLaw}, {"ULAW", pcm.MuLaw},
}

// Reader reads a file. It implements audio.Reader.
type Reader struct {
	r        io.Reader
	seeker   io.Seeker // or nil
	format   audio.Format
	encoding pcm.Encoding
	frame    int // bytes of a sample of all channels
	drop     int // unused lower bits
	meta     audio.Metadata

	start int64 // of the samples in the file, if it can seek
	size  int64 // of all samples in bytes
	pos   int64 // in bytes from the start of the samples
	data  []byte
	buf   audio.Buffer
	err   error
}

// NewReader reads the start of a file, up to the first sample. If r is an io.Seeker, the reader can
// seek and also finds what is behind the samples.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{r: r, size: -1}
	at := int64(0)
	if s, ok := r.(io.Seeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, at = s, pos
		}
	}
	var head [12]byte
	if _, err := io.ReadFull(r, head[:]); err != nil {
		return nil, short(err, "the file is too short")
	}
	if !match(head[:]) {
		return nil, formatError("not an AIFF file")
	}
	at += 12
	compressed := head[11] == 'C'
	samples := int64(-1) // from the description
	for {
		var head [8]byte
		if _, err := io.ReadFull(r, head[:]); err != nil {
			if d.size >= 0 && samples >= 0 && (err == io.EOF || err == io.ErrUnexpectedEOF) {
				break
			}
			return nil, short(err, "no samples")
		}
		at += 8
		id, size := string(head[:4]), int64(binary.BigEndian.Uint32(head[4:]))
		switch {
		case id == "SSND" && d.size < 0:
			var head [8]byte
			if size < 8 {
				return nil, formatError("the chunk of the samples is too short")
			}
			if _, err := io.ReadFull(r, head[:]); err != nil {
				return nil, short(err, "no samples")
			}
			offset := int64(binary.BigEndian.Uint32(head[:]))
			if offset > size-8 {
				return nil, formatError("the samples start behind their chunk")
			}
			d.start, d.size = at+8+offset, size-8-offset
			if d.seeker == nil {
				if samples < 0 {
					return nil, fmt.Errorf("aiff: the description of the samples is behind them: %w", audio.ErrNotSeekable)
				}
				if _, err := io.CopyN(io.Discard, r, offset); err != nil {
					return nil, short(err, "no samples")
				}
				return d, d.limit(samples)
			}
			if err := d.next(at + size + size&1); err != nil {
				return nil, err
			}
		case id == "COMM" || id == "ID3 " || id == "id3 " || text(id) != "":
			body, err := chunk(r, size)
			if err != nil {
				if d.size >= 0 && samples >= 0 {
					break // the samples are there
				}
				return nil, err
			}
			switch tag := text(id); {
			case id == "COMM":
				if samples, err = d.parseFormat(body, compressed); err != nil {
					return nil, err
				}
			case tag == "":
				if n := id3.Size(body); n > 0 {
					id3.Read(body[:min(n, int64(len(body)))], &d.meta)
				}
			default:
				if v := strings.TrimRight(decode(body), "\x00 "); v != "" {
					d.meta.Tags = append(d.meta.Tags, audio.Tag{Name: tag, Value: v})
				}
			}
		case d.seeker != nil:
			if err := d.next(at + size + size&1); err != nil {
				return nil, err
			}
		default:
			if _, err := io.CopyN(io.Discard, r, size+size&1); err != nil {
				return nil, short(err, "the file ends in a chunk")
			}
		}
		at += size + size&1
	}
	end, err := d.seeker.Seek(0, io.SeekEnd)
	if err != nil {
		return nil, err
	}
	d.size = min(d.size, max(end-d.start, 0))
	if err := d.next(d.start); err != nil {
		return nil, err
	}
	return d, d.limit(samples)
}

func (d *Reader) next(at int64) error {
	_, err := d.seeker.Seek(at, io.SeekStart)
	return err
}

// limit leaves out what is behind the samples in their chunk.
func (d *Reader) limit(samples int64) error {
	d.size = min(d.size/int64(d.frame), samples) * int64(d.frame)
	return nil
}

func text(id string) string {
	for _, t := range textChunks {
		if id == t[0] {
			return t[1]
		}
	}
	return ""
}

// decode takes UTF-8, or else Latin-1.
func decode(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	r := make([]rune, len(b))
	for i, c := range b {
		r[i] = rune(c)
	}
	return string(r)
}

func short(err error, reason string) error {
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return formatError("%s", reason)
	}
	return err
}

// chunk reads the body of a chunk and the byte that pads it.
func chunk(r io.Reader, size int64) ([]byte, error) {
	if size > maxMeta {
		return nil, formatError("a chunk of %d bytes is too large", size)
	}
	body, err := io.ReadAll(io.LimitReader(r, size+size&1))
	if err != nil {
		return nil, err
	}
	if int64(len(body)) < size {
		return nil, formatError("the file ends in a chunk")
	}
	return body[:size], nil
}

func (d *Reader) parseFormat(b []byte, compressed bool) (samples int64, err error) {
	if len(b) < 18 {
		return 0, formatError("the description of the samples is too short")
	}
	be := binary.BigEndian
	d.format.Channels = int(be.Uint16(b))
	samples = int64(be.Uint32(b[2:]))
	size := int(be.Uint16(b[6:]))
	rate, ok := parseRate(b[8:18])
	if !ok || d.format.Channels == 0 {
		return 0, formatError("%d channels at a rate of %x", d.format.Channels, b[8:18])
	}
	d.format.SampleRate = rate
	name := "NONE"
	if compressed && len(b) >= 22 {
		name = string(b[18:22])
	}
	i := slices.IndexFunc(kinds[:], func(k kind) bool { return k.name == name })
	if i < 0 {
		return 0, fmt.Errorf("aiff: %w: samples of type %q", audio.ErrUnsupported, name)
	}
	d.encoding, d.drop = kinds[i].encoding, 0
	if d.encoding == 0 {
		if size < 1 || size > 32 {
			return 0, formatError("samples of %d bits", size)
		}
		order := [...]pcm.Encoding{pcm.S8, pcm.S16BE, pcm.S24BE, pcm.S32BE}
		if name == "sowt" {
			order = [...]pcm.Encoding{pcm.S8, pcm.S16LE, pcm.S24LE, pcm.S32LE}
		}
		d.encoding = order[(size-1)/8]
		d.drop = -size & 7
	}
	d.format.Bits = d.encoding.Bits()
	if d.drop > 0 {
		d.format.Bits -= d.drop
	}
	d.frame = d.format.Channels * d.encoding.Size()
	return samples, nil
}

// parseRate reads a number with 80 bits. The result is rounded.
func parseRate(b []byte) (int, bool) {
	exp := int(binary.BigEndian.Uint16(b)) - 16383
	m := binary.BigEndian.Uint64(b[2:])
	if exp < 0 || exp > 30 || m>>63 == 0 {
		return 0, false
	}
	v := (m>>(62-exp) + 1) >> 1
	return int(v), v <= math.MaxInt32
}

func appendRate(b []byte, rate int) []byte {
	n := bits.Len64(uint64(rate))
	b = binary.BigEndian.AppendUint16(b, uint16(16383+n-1))
	return binary.BigEndian.AppendUint64(b, uint64(rate)<<(64-n))
}

// Format returns the format of the samples.
func (d *Reader) Format() audio.Format { return d.format }

// Encoding returns how the file stores the samples.
func (d *Reader) Encoding() pcm.Encoding { return d.encoding }

// Metadata returns the tags and pictures of the file.
func (d *Reader) Metadata() *audio.Metadata { return &d.meta }

// Len returns the number of samples per channel.
func (d *Reader) Len() int64 { return d.size / int64(d.frame) }

// Next returns the next samples, or io.EOF at the end.
func (d *Reader) Next() (*audio.Buffer, error) {
	if d.err != nil {
		return nil, d.err
	}
	// Blocks of about 64 KB are fast and still fit the second level cache.
	want := min(int64(max(1<<16/d.frame, 1)*d.frame), d.size-d.pos)
	if want <= 0 {
		return nil, io.EOF
	}
	d.data = slices.Grow(d.data[:0], int(want))[:want]
	n, err := io.ReadFull(d.r, d.data)
	if err == io.ErrUnexpectedEOF || err == io.EOF {
		err = formatError("the file ends %d bytes too early", d.size-d.pos-int64(n))
	}
	d.err = err
	pos := d.pos / int64(d.frame)
	n -= n % d.frame
	d.pos += int64(n)
	if n == 0 {
		d.err = io.EOF // behind the error
		return nil, err
	}
	pcm.Decode(&d.buf, d.format, d.data[:n], d.encoding)
	if d.drop > 0 {
		for _, s := range d.buf.Int {
			for i := range s {
				s[i] >>= d.drop & 31
			}
		}
		d.buf.Bits = d.format.Bits
	}
	d.buf.Pos = pos
	return &d.buf, nil
}

// SeekTo makes Next continue at a sample.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return fmt.Errorf("aiff: cannot seek to sample %d", sample)
	}
	pos := min(sample, d.Len()) * int64(d.frame)
	if err := d.next(d.start + pos); err != nil {
		return err
	}
	d.pos, d.err = pos, nil
	return nil
}

// Decode reads a complete file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}

// Options changes how a file is written.
type Options struct {
	// Encoding is how to store the samples: S8, one of the big endian encodings, ALaw or MuLaw. By
	// default it is the smallest that holds the samples of the format.
	Encoding pcm.Encoding

	// Samples is the number of samples per channel. It is only needed if the output cannot seek,
	// as the start of the file has it.
	Samples int64

	// Metadata has the tags and pictures to store. They go into a chunk with ID3 if AIFF has no
	// place for all of them.
	Metadata *audio.Metadata
}

// Writer writes a file. It implements audio.Writer.
type Writer struct {
	w        io.Writer
	seeker   io.WriteSeeker // or nil
	format   audio.Format
	encoding pcm.Encoding
	declared int64 // bytes of samples in the header
	base     int64 // position of the file in the output
	header   []byte
	count    int // where the header has the number of samples
	size     int64
	buf      []byte
	finished bool
	err      error
}

// NewWriter writes the start of a file. The sizes in it are right after Close if w is an
// io.WriteSeeker, or if Options has the number of samples.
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
			e = pcm.F32BE
		default:
			e = [...]pcm.Encoding{pcm.S8, pcm.S16BE, pcm.S24BE, pcm.S32BE}[(f.Bits-1)/8]
		}
	}
	size, name := e.Bits(), ""
	switch e {
	case pcm.S8, pcm.S16BE, pcm.S24BE, pcm.S32BE:
		if f.Bits > 0 {
			size = min(size, max(f.Bits, size-7))
		}
	case pcm.F32BE:
		size, name = 32, "fl32"
	case pcm.F64BE:
		size, name = 64, "fl64"
	case pcm.ALaw:
		size, name = 16, "alaw"
	case pcm.MuLaw:
		size, name = 16, "ulaw"
	default:
		return nil, fmt.Errorf("aiff: files cannot have samples of type %v", e)
	}
	if f.Channels > math.MaxUint16 || f.SampleRate > math.MaxInt32 {
		return nil, fmt.Errorf("aiff: %d channels at %d Hz are too much", f.Channels, f.SampleRate)
	}
	d := &Writer{w: w, format: f, encoding: e}
	if s, ok := w.(io.WriteSeeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, d.base = s, pos
		}
	}
	d.declared = max(o.Samples, 0) * d.frame()

	be := binary.BigEndian
	h := append([]byte("FORM"), 0, 0, 0, 0)
	comm := be.AppendUint16(nil, uint16(f.Channels))
	comm = append(comm, 0, 0, 0, 0)
	comm = be.AppendUint16(comm, uint16(size))
	comm = appendRate(comm, f.SampleRate)
	if name == "" {
		h = append(h, "AIFF"...)
	} else {
		h = append(h, "AIFCFVER\x00\x00\x00\x04\xa2\x80\x51\x40"...)
		comm = append(append(comm, name...), 0, 0) // without a longer name
	}
	d.count = len(h) + 8 + 2
	h = appendChunk(h, "COMM", comm)
	if o.Metadata != nil {
		h = appendMeta(h, o.Metadata)
	}
	d.header = append(h, "SSND\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"...)
	if err := d.setSizes(d.declared); err != nil {
		return nil, err
	}
	_, err := w.Write(d.header)
	return d, err
}

func (d *Writer) frame() int64 { return int64(d.format.Channels * d.encoding.Size()) }

func appendChunk(h []byte, id string, body []byte) []byte {
	h = binary.BigEndian.AppendUint32(append(h, id...), uint32(len(body)))
	h = append(h, body...)
	if len(body)&1 != 0 {
		h = append(h, 0)
	}
	return h
}

func appendMeta(h []byte, m *audio.Metadata) []byte {
	simple := len(m.Pictures) == 0
	for _, t := range m.Tags {
		simple = simple && slices.ContainsFunc(textChunks[:], func(x [2]string) bool { return x[1] == t.Name })
	}
	if simple {
		for _, x := range textChunks {
			for _, t := range m.Tags {
				if t.Name == x[1] && t.Value != "" && len(t.Value) <= maxMeta {
					h = appendChunk(h, x[0], []byte(t.Value))
				}
			}
		}
		return h
	}
	if b := id3.Append(nil, m); len(b) > 0 && len(b) <= maxMeta {
		h = appendChunk(h, "ID3 ", b)
	}
	return h
}

func (d *Writer) setSizes(size int64) error {
	total := int64(len(d.header)) - 8 + size + size&1
	if total > math.MaxUint32 {
		return fmt.Errorf("aiff: %d bytes are too much for a file", total)
	}
	be, h := binary.BigEndian, d.header
	be.PutUint32(h[4:], uint32(total))
	be.PutUint32(h[d.count:], uint32(size/d.frame()))
	be.PutUint32(h[len(h)-12:], uint32(size+8))
	return nil
}

// Write adds the samples of a buffer. It must have the channels and sample rate of the file; the
// kind and size of the samples may differ.
func (d *Writer) Write(b *audio.Buffer) error {
	if d.err != nil {
		return d.err
	}
	if d.finished {
		return fmt.Errorf("aiff: write after Close")
	}
	if err := b.Validate(); err != nil {
		return err
	}
	if b.Channels != d.format.Channels || b.SampleRate != d.format.SampleRate {
		return fmt.Errorf("aiff: %d channels at %d Hz in a file with %d at %d Hz",
			b.Channels, b.SampleRate, d.format.Channels, d.format.SampleRate)
	}
	// Large buffers go in parts that fit the cache.
	n, step := b.Len(), max(1<<17/int(d.frame()), 1)
	for lo := 0; lo < n; lo += step {
		d.buf = pcm.Append(d.buf[:0], b.Slice(lo, min(lo+step, n)), d.encoding)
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
	d.err = d.finish()
	return d.err
}

func (d *Writer) finish() error {
	if d.size&1 != 0 {
		if _, err := d.w.Write([]byte{0}); err != nil {
			return err
		}
	}
	if d.size == d.declared {
		return nil
	}
	if d.seeker == nil {
		return fmt.Errorf("aiff: %d samples, but the start of the file says %d", d.size/d.frame(), d.declared/d.frame())
	}
	if err := d.setSizes(d.size); err != nil {
		return err
	}
	end, err := d.seeker.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if _, err := d.seeker.Seek(d.base, io.SeekStart); err != nil {
		return err
	}
	if _, err := d.seeker.Write(d.header); err != nil {
		return err
	}
	_, err = d.seeker.Seek(end, io.SeekStart)
	return err
}

// Encode writes a buffer as a complete file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	var opts Options
	if o != nil {
		opts = *o
	}
	opts.Samples = int64(b.Len())
	var file bytes.Buffer
	d, err := NewWriter(&file, b.Format, &opts)
	if err != nil {
		return err
	}
	if err := d.Write(b); err != nil {
		return err
	}
	if err := d.Close(); err != nil {
		return err
	}
	_, err = w.Write(file.Bytes())
	return err
}
