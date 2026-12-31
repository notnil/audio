package flac

import (
	"encoding/binary"
	"io"
	"slices"
	"strconv"
	"strings"

	"github.com/notnil/audio"
)

// Types of metadata blocks.
const (
	blockStreamInfo = 0
	blockPadding    = 1
	blockSeekTable  = 3
	blockComment    = 4
	blockPicture    = 6
	blockInvalid    = 127
)

// StreamInfo is what the start of a file says about all of it. Values that are
// not known are zero.
type StreamInfo struct {
	audio.Format

	// MinBlock and MaxBlock are the smallest and largest number of samples per
	// channel in a frame. The last frame does not count for the smallest.
	MinBlock, MaxBlock int

	// MinFrame and MaxFrame are the sizes of the frames in bytes.
	MinFrame, MaxFrame int

	// Samples is the number of samples per channel.
	Samples int64

	// MD5 is the check sum of the samples.
	MD5 [16]byte
}

const infoSize = 34

func parseStreamInfo(b []byte) (s StreamInfo, err error) {
	if len(b) != infoSize {
		return s, frameError("stream information of %d bytes", len(b))
	}
	be := binary.BigEndian
	s.MinBlock, s.MaxBlock = int(be.Uint16(b)), int(be.Uint16(b[2:]))
	s.MinFrame = int(be.Uint32(b[3:]) & 0xffffff)
	s.MaxFrame = int(be.Uint32(b[6:]) & 0xffffff)
	v := be.Uint64(b[10:])
	s.SampleRate = int(v >> 44)
	s.Channels = int(v>>41&7) + 1
	s.Bits = int(v>>36&31) + 1
	s.Samples = int64(v & (1<<36 - 1))
	copy(s.MD5[:], b[18:])
	if s.SampleRate == 0 || s.Bits < 4 {
		return s, frameError("samples of %d bits at %d Hz", s.Bits, s.SampleRate)
	}
	return s, nil
}

func (s *StreamInfo) append(b []byte) []byte {
	be := binary.BigEndian
	b = be.AppendUint16(b, uint16(s.MinBlock))
	b = be.AppendUint16(b, uint16(s.MaxBlock))
	b = append(b, byte(s.MinFrame>>16), byte(s.MinFrame>>8), byte(s.MinFrame))
	b = append(b, byte(s.MaxFrame>>16), byte(s.MaxFrame>>8), byte(s.MaxFrame))
	samples := uint64(s.Samples)
	if samples >= 1<<36 {
		samples = 0 // too many to say
	}
	b = be.AppendUint64(b, uint64(s.SampleRate)<<44|uint64(s.Channels-1)<<41|uint64(s.Bits-1)<<36|samples)
	return append(b, s.MD5[:]...)
}

type seekPoint struct {
	sample, offset int64 // offset is from the first frame
}

func parseSeekTable(b []byte) []seekPoint {
	var points []seekPoint
	for ; len(b) >= 18; b = b[18:] {
		p := seekPoint{int64(binary.BigEndian.Uint64(b)), int64(binary.BigEndian.Uint64(b[8:]))}
		if p.sample >= 0 && p.offset >= 0 { // others are placeholders
			points = append(points, p)
		}
	}
	slices.SortFunc(points, func(a, b seekPoint) int { return int(min(max(a.sample-b.sample, -1), 1)) })
	return points
}

// parseComment adds the tags of a Vorbis comment, whose numbers are little
// endian.
func parseComment(m *audio.Metadata, b []byte) {
	next := func() (string, bool) {
		if len(b) < 4 {
			return "", false
		}
		n := binary.LittleEndian.Uint32(b)
		if uint64(n) > uint64(len(b)-4) {
			return "", false
		}
		s := string(b[4 : 4+n])
		b = b[4+n:]
		return s, true
	}
	if _, ok := next(); !ok || len(b) < 4 { // the name of the encoder
		return
	}
	b = b[4:] // the number of tags is not needed
	for {
		s, ok := next()
		if !ok {
			return
		}
		if name, value, ok := strings.Cut(s, "="); ok {
			m.Tags = append(m.Tags, audio.Tag{Name: strings.ToUpper(name), Value: value})
		}
	}
}

func parsePicture(b []byte) (p audio.Picture, ok bool) {
	number := func() int {
		if len(b) < 4 {
			ok = false
			return 0
		}
		v := binary.BigEndian.Uint32(b)
		b = b[4:]
		return int(v & (1<<31 - 1))
	}
	data := func() []byte {
		n := number()
		if n > len(b) {
			ok = false
			return nil
		}
		d := b[:n]
		b = b[n:]
		return d
	}
	ok = true
	p.Type = number()
	p.MIME = string(data())
	p.Description = string(data())
	p.Width, p.Height, p.Depth = number(), number(), number()
	number() // colors in the palette
	p.Data = data()
	return p, ok
}

// layoutTag names the speakers in files where they are not the usual ones.
const layoutTag = "WAVEFORMATEXTENSIBLE_CHANNEL_MASK"

func parseLayout(m *audio.Metadata, channels int) audio.Layout {
	v := strings.TrimPrefix(strings.ToLower(m.Get(layoutTag)), "0x")
	if n, err := strconv.ParseUint(v, 16, 32); err == nil && audio.Layout(n).Channels() == channels {
		return audio.Layout(n)
	}
	return 0
}

const maxBlockSize = 1<<24 - 1

func appendBlockHeader(b []byte, kind, size int) []byte {
	return append(b, byte(kind), byte(size>>16), byte(size>>8), byte(size))
}

func appendComment(b []byte, tags []audio.Tag) []byte {
	const vendor = "github.com/notnil/audio"
	size := 8 + len(vendor)
	n := 0
	for _, t := range tags {
		if s := 5 + len(t.Name) + len(t.Value); size+s <= maxBlockSize && validName(t.Name) {
			size += s
			n++
		}
	}
	le := binary.LittleEndian
	b = appendBlockHeader(b, blockComment, size)
	b = le.AppendUint32(b, uint32(len(vendor)))
	b = append(b, vendor...)
	b = le.AppendUint32(b, uint32(n))
	left := maxBlockSize - 8 - len(vendor)
	for _, t := range tags {
		if s := 5 + len(t.Name) + len(t.Value); s <= left && validName(t.Name) {
			left -= s
			b = le.AppendUint32(b, uint32(s-4))
			b = append(append(append(b, t.Name...), '='), t.Value...)
		}
	}
	return b
}

func validName(s string) bool {
	for _, c := range []byte(s) {
		if c < 0x20 || c > 0x7d || c == '=' {
			return false
		}
	}
	return s != ""
}

func appendPicture(b []byte, p *audio.Picture) []byte {
	size := 32 + len(p.MIME) + len(p.Description) + len(p.Data)
	if size > maxBlockSize {
		return b
	}
	be := binary.BigEndian
	b = appendBlockHeader(b, blockPicture, size)
	b = be.AppendUint32(b, uint32(p.Type))
	b = be.AppendUint32(b, uint32(len(p.MIME)))
	b = append(b, p.MIME...)
	b = be.AppendUint32(b, uint32(len(p.Description)))
	b = append(b, p.Description...)
	for _, v := range []int{p.Width, p.Height, p.Depth, 0, len(p.Data)} {
		b = be.AppendUint32(b, uint32(v))
	}
	return append(b, p.Data...)
}

// readMetadata reads all blocks in front of the first frame.
func (d *Reader) readMetadata() error {
	for {
		h, err := d.peek(4)
		if err != nil {
			return err
		}
		if len(h) < 4 {
			return frameError("the file ends in its metadata")
		}
		if h[0] == 0xff {
			return nil // a frame, though the block before was not marked as the last one
		}
		last, kind, size := h[0]&0x80 != 0, h[0]&0x7f, int(h[1])<<16|int(h[2])<<8|int(h[3])
		d.lo += 4
		switch kind {
		case blockStreamInfo, blockSeekTable, blockComment, blockPicture:
			b, err := d.take(size)
			if err != nil {
				return err
			}
			switch kind {
			case blockStreamInfo:
				if d.info.SampleRate == 0 {
					if d.info, err = parseStreamInfo(b); err != nil {
						return err
					}
				}
			case blockSeekTable:
				d.points = parseSeekTable(b)
			case blockComment:
				parseComment(&d.meta, b)
			case blockPicture:
				if p, ok := parsePicture(b); ok {
					d.meta.Pictures = append(d.meta.Pictures, p)
				}
			}
		case blockInvalid:
			return frameError("bad metadata")
		default:
			if err := d.skip(size); err != nil {
				return err
			}
		}
		if last {
			return nil
		}
	}
}

// take reads the body of a block into its own memory.
func (d *Reader) take(size int) ([]byte, error) {
	b := append([]byte(nil), d.buf[d.lo:min(d.lo+size, d.hi)]...)
	d.lo += len(b)
	if n := size - len(b); n > 0 {
		// The size may be a lie, so let the memory grow with the data.
		rest, err := io.ReadAll(io.LimitReader(d.src, int64(n)))
		if err != nil {
			return nil, err
		}
		d.base += int64(len(rest))
		if len(rest) < n {
			return nil, frameError("the file ends in its metadata")
		}
		b = append(b, rest...)
	}
	return b, nil
}

func (d *Reader) skip(size int) error {
	have := min(size, d.hi-d.lo)
	d.lo += have
	n, err := io.CopyN(io.Discard, d.src, int64(size-have))
	d.base += n
	if err == io.EOF {
		return frameError("the file ends in its metadata")
	}
	return err
}
