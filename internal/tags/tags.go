// Package tags reads and writes the comments of FLAC and Ogg files.
package tags

import (
	"encoding/base64"
	"encoding/binary"
	"strings"

	"github.com/notnil/audio"
)

const pictureTag = "METADATA_BLOCK_PICTURE"

// Parse adds the tags of a Vorbis comment, whose numbers are little
// endian.
func Parse(m *audio.Metadata, b []byte) {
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
			name = strings.ToUpper(name)
			if name == pictureTag {
				if b, err := base64.StdEncoding.DecodeString(value); err == nil {
					if p, ok := ParsePicture(b); ok {
						m.Pictures = append(m.Pictures, p)
						continue
					}
				}
			}
			m.Tags = append(m.Tags, audio.Tag{Name: name, Value: value})
		}
	}
}

// ParsePicture reads the picture block of FLAC files.
func ParsePicture(b []byte) (p audio.Picture, ok bool) {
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

// Append adds a comment of at most limit bytes. Tags that do not fit are left out.
func Append(b []byte, tags []audio.Tag, limit int) []byte {
	const vendor = "github.com/notnil/audio"
	size := 8 + len(vendor)
	n := 0
	for _, t := range tags {
		if s := 5 + len(t.Name) + len(t.Value); size+s <= limit && validName(t.Name) {
			size += s
			n++
		}
	}
	le := binary.LittleEndian
	b = le.AppendUint32(b, uint32(len(vendor)))
	b = append(b, vendor...)
	b = le.AppendUint32(b, uint32(n))
	left := limit - 8 - len(vendor)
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

// PictureSize returns the size of a picture block.
func PictureSize(p *audio.Picture) int {
	return 32 + len(p.MIME) + len(p.Description) + len(p.Data)
}

// AppendPicture adds a picture block.
func AppendPicture(b []byte, p *audio.Picture) []byte {
	be := binary.BigEndian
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

// Picture puts a picture in a tag, as Ogg files need it.
func Picture(p *audio.Picture) audio.Tag {
	return audio.Tag{Name: pictureTag, Value: base64.StdEncoding.EncodeToString(AppendPicture(nil, p))}
}
