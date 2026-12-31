// Package wav reads and writes WAV files with uncompressed samples, including
// RF64 files of more than 4 GB, and those with A-law and mu-law samples.
//
// Importing it lets audio.Open read such files.
package wav

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"slices"
	"unicode/utf8"

	"github.com/notnil/audio"
	"github.com/notnil/audio/pcm"
)

func init() {
	audio.Register("wav", match, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

func match(head []byte) bool {
	if len(head) < 12 || string(head[8:12]) != "WAVE" {
		return false
	}
	switch string(head[:4]) {
	case "RIFF", "RIFX", "RF64", "BW64":
		return true
	}
	return false
}

// Values of the format tag.
const (
	tagPCM        = 1
	tagFloat      = 3
	tagALaw       = 6
	tagMuLaw      = 7
	tagExtensible = 0xfffe
)

// The end of the identifiers that hold a format tag in their first two bytes.
const guidTail = "\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"

// unknown is the size of a chunk in files that were written as a stream, or
// whose real size is in the ds64 chunk.
const unknown = 0xffffffff

// maxMeta limits how much of a chunk other than the samples is read.
const maxMeta = 1 << 24

// Names of the tags in a LIST INFO chunk.
var infoTags = [...][2]string{
	{"INAM", "TITLE"},
	{"IART", "ARTIST"},
	{"IPRD", "ALBUM"},
	{"ICRD", "DATE"},
	{"ITRK", "TRACKNUMBER"},
	{"IGNR", "GENRE"},
	{"ICMT", "COMMENT"},
	{"ICOP", "COPYRIGHT"},
	{"ISFT", "ENCODER"},
}

func formatError(format string, args ...any) error {
	return &audio.FormatError{Format: "wav", Reason: fmt.Sprintf(format, args...)}
}

// Reader reads a file. It implements audio.Reader.
type Reader struct {
	r        io.Reader
	seeker   io.Seeker // or nil
	format   audio.Format
	encoding pcm.Encoding
	frame    int // bytes of a sample of all channels, with padding
	drop     int // unused lower bits
	meta     audio.Metadata

	start int64 // of the samples in the file, if it can seek
	size  int64 // of all samples in bytes, or -1 if not known
	pos   int64 // in bytes from the start of the samples
	data  []byte
	buf   audio.Buffer
	err   error
}

// NewReader reads the start of a file, up to the first sample. If r is an
// io.Seeker, the reader can seek and also finds tags at the end of the file.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{r: r, size: -1}
	var head [12]byte
	if _, err := io.ReadFull(r, head[:]); err != nil {
		if err == io.EOF || err == io.ErrUnexpectedEOF {
			err = formatError("the file is too short")
		}
		return nil, err
	}
	if !match(head[:]) {
		return nil, formatError("not a WAV file")
	}
	var order binary.ByteOrder = binary.LittleEndian
	if string(head[:4]) == "RIFX" {
		order = binary.BigEndian
	}
	big := int64(-1) // size of the samples from the ds64 chunk
	for {
		id, size, err := chunkHead(r, order)
		if err != nil {
			if err == io.EOF || err == io.ErrUnexpectedEOF {
				err = formatError("no samples")
			}
			return nil, err
		}
		if id == "data" {
			d.size = int64(size)
			if size == unknown {
				d.size = big
			}
			break
		}
		switch id {
		case "fmt ", "ds64", "LIST":
			body, err := chunk(r, size)
			if err != nil {
				return nil, err
			}
			switch {
			case id == "fmt ":
				if err := d.parseFormat(body, order); err != nil {
					return nil, err
				}
			case id == "LIST":
				d.parseList(body, order)
			case len(body) >= 16:
				if big = int64(binary.LittleEndian.Uint64(body[8:])); big < 0 {
					return nil, formatError("bad size of the samples")
				}
			}
		default:
			if _, err := io.CopyN(io.Discard, r, int64(size)+int64(size&1)); err != nil {
				return nil, formatError("the file ends in the chunk %q", id)
			}
		}
	}
	if d.frame == 0 {
		return nil, formatError("no format before the samples")
	}
	if s, ok := r.(io.Seeker); ok {
		if start, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.start, d.seeker = start, s
			if err := d.readEnd(order); err != nil {
				return nil, err
			}
		}
	}
	return d, nil
}

func chunkHead(r io.Reader, order binary.ByteOrder) (id string, size uint32, err error) {
	var head [8]byte
	if _, err := io.ReadFull(r, head[:]); err != nil {
		return "", 0, err
	}
	return string(head[:4]), order.Uint32(head[4:]), nil
}

// chunk reads the body of a chunk and the byte that pads it.
func chunk(r io.Reader, size uint32) ([]byte, error) {
	if size > maxMeta {
		return nil, formatError("a chunk of %d bytes is too large", size)
	}
	body, err := io.ReadAll(io.LimitReader(r, int64(size)))
	if err != nil {
		return nil, err
	}
	if len(body) < int(size) {
		return nil, formatError("the file ends in a chunk")
	}
	if size&1 != 0 {
		var pad [1]byte
		if _, err := io.ReadFull(r, pad[:]); err != nil && err != io.EOF {
			return nil, err
		}
	}
	return body, nil
}

// readEnd limits the size to what the file has, and reads the tags behind the
// samples.
func (d *Reader) readEnd(order binary.ByteOrder) error {
	end, err := d.seeker.Seek(0, io.SeekEnd)
	if err != nil {
		return err
	}
	if have := max(end-d.start, 0); d.size < 0 || d.size > have {
		d.size = have
	} else if next := d.start + d.size + d.size&1; next < end {
		if _, err := d.seeker.Seek(next, io.SeekStart); err != nil {
			return err
		}
		for {
			id, size, err := chunkHead(d.r, order)
			if err != nil {
				break
			}
			if id == "LIST" {
				body, err := chunk(d.r, size)
				if err != nil {
					break
				}
				d.parseList(body, order)
			} else if _, err := d.seeker.Seek(int64(size)+int64(size&1), io.SeekCurrent); err != nil {
				break
			}
		}
	}
	_, err = d.seeker.Seek(d.start, io.SeekStart)
	return err
}

func (d *Reader) parseFormat(b []byte, order binary.ByteOrder) error {
	if len(b) < 16 {
		return formatError("the format is too short")
	}
	tag := order.Uint16(b)
	d.format.Channels = int(order.Uint16(b[2:]))
	rate := order.Uint32(b[4:])
	d.frame = int(order.Uint16(b[12:]))
	bits := int(order.Uint16(b[14:]))
	if d.format.Channels == 0 || rate == 0 || rate > 1<<31-1 {
		return formatError("%d channels at %d Hz", d.format.Channels, rate)
	}
	d.format.SampleRate = int(rate)
	if tag == tagExtensible {
		if len(b) < 40 {
			return formatError("the format is too short")
		}
		if string(b[26:40]) != guidTail {
			return fmt.Errorf("wav: %w: samples of type %x", audio.ErrUnsupported, b[24:40])
		}
		tag = order.Uint16(b[24:])
		if valid := int(order.Uint16(b[18:])); valid > 0 && valid <= bits && tag == tagPCM {
			bits = valid
		}
		if l := audio.Layout(order.Uint32(b[20:])); l.Channels() == d.format.Channels {
			d.format.Layout = l
		}
	}
	if d.frame%d.format.Channels != 0 || d.frame == 0 {
		return formatError("%d channels do not fit %d bytes", d.format.Channels, d.frame)
	}
	size := d.frame / d.format.Channels
	big := order == binary.BigEndian
	pick := func(little, bigEndian pcm.Encoding) pcm.Encoding {
		if big {
			return bigEndian
		}
		return little
	}
	d.encoding = 0
	switch {
	case tag == tagPCM && size == 1:
		d.encoding = pcm.U8
	case tag == tagPCM && size == 2:
		d.encoding = pick(pcm.S16LE, pcm.S16BE)
	case tag == tagPCM && size == 3:
		d.encoding = pick(pcm.S24LE, pcm.S24BE)
	case tag == tagPCM && size == 4:
		d.encoding = pick(pcm.S32LE, pcm.S32BE)
	case tag == tagFloat && size == 4:
		d.encoding = pick(pcm.F32LE, pcm.F32BE)
	case tag == tagFloat && size == 8:
		d.encoding = pick(pcm.F64LE, pcm.F64BE)
	case tag == tagALaw && size == 1:
		d.encoding = pcm.ALaw
	case tag == tagMuLaw && size == 1:
		d.encoding = pcm.MuLaw
	default:
		return fmt.Errorf("wav: %w: samples of type %d with %d bytes", audio.ErrUnsupported, tag, size)
	}
	d.format.Bits, d.drop = d.encoding.Bits(), 0
	if tag == tagPCM {
		if bits == 0 || bits > 8*size {
			return formatError("%d bits do not fit %d bytes", bits, size)
		}
		d.format.Bits, d.drop = bits, 8*size-bits
	}
	return nil
}

func (d *Reader) parseList(b []byte, order binary.ByteOrder) {
	if len(b) < 4 || string(b[:4]) != "INFO" {
		return
	}
	for b = b[4:]; len(b) >= 8; {
		size := int64(order.Uint32(b[4:]))
		if size > int64(len(b)-8) {
			return
		}
		value := b[8 : 8+size]
		if i := bytes.IndexByte(value, 0); i >= 0 {
			value = value[:i]
		}
		for _, t := range infoTags {
			if string(b[:4]) == t[0] && len(value) > 0 {
				d.meta.Tags = append(d.meta.Tags, audio.Tag{Name: t[1], Value: text(value)})
			}
		}
		b = b[min(8+size+size&1, int64(len(b))):]
	}
}

// text decodes UTF-8, or else Latin-1.
func text(b []byte) string {
	if utf8.Valid(b) {
		return string(b)
	}
	r := make([]rune, len(b))
	for i, c := range b {
		r[i] = rune(c)
	}
	return string(r)
}

// Format returns the format of the samples.
func (d *Reader) Format() audio.Format { return d.format }

// Encoding returns how the file stores the samples.
func (d *Reader) Encoding() pcm.Encoding { return d.encoding }

// Metadata returns the tags of the file.
func (d *Reader) Metadata() *audio.Metadata { return &d.meta }

// Len returns the number of samples per channel, or -1 if it is not known.
func (d *Reader) Len() int64 {
	if d.size < 0 {
		return -1
	}
	return d.size / int64(d.frame)
}

// Next returns the next samples, or io.EOF at the end.
func (d *Reader) Next() (*audio.Buffer, error) {
	if d.err != nil {
		return nil, d.err
	}
	// Blocks of about 64 KB are fast and still fit the second level cache.
	want := int64(max(1<<16/d.frame, 1) * d.frame)
	if d.size >= 0 {
		want = min(want, (d.size-d.pos)/int64(d.frame)*int64(d.frame))
	}
	if want <= 0 {
		return nil, io.EOF
	}
	d.data = slices.Grow(d.data[:0], int(want))[:want]
	n, err := io.ReadFull(d.r, d.data)
	if err != nil {
		if err == io.ErrUnexpectedEOF {
			err = io.EOF
		}
		d.err = err
	}
	pos := d.pos / int64(d.frame)
	n -= n % d.frame
	d.pos += int64(n)
	if n == 0 {
		if d.err == io.EOF && d.size >= 0 {
			d.err = formatError("the file ends %d bytes too early", d.size-d.pos)
		}
		return nil, d.err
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
		return fmt.Errorf("wav: cannot seek to sample %d", sample)
	}
	pos := min(sample, d.Len()) * int64(d.frame)
	if _, err := d.seeker.Seek(d.start+pos, io.SeekStart); err != nil {
		return err
	}
	d.pos, d.err = pos, nil
	return nil
}
