package opus

import (
	"encoding/binary"
	"fmt"
	"slices"

	"github.com/notnil/audio"
)

// Config is what containers say about a track.
type Config struct {
	Channels int

	// PreSkip is the number of samples to drop from the start of the output.
	PreSkip int

	// SampleRate is that of the source of the encoder. It does not matter for
	// decoding, whose output always has 48 kHz. Zero means that it is not known.
	SampleRate int

	// Gain is by how much to change the volume, in 1/256 dB.
	Gain int

	// Family says what the channels are: 0 is for mono and stereo, 1 for up to 8
	// speakers in the order of Vorbis, 2 for ambisonics, and 255 for anything else.
	Family int

	// For all families but 0, a packet has several streams, of which the first
	// ones have two channels. Mapping has the channel of the streams for each
	// channel of the output, or 255 for silence.
	Streams, Coupled int
	Mapping          []byte
}

const magic = "OpusHead"

// ParseConfig reads the header of Ogg files, which is also the CodecPrivate of
// Matroska and WebM files.
func ParseConfig(b []byte) (*Config, error) {
	if len(b) < 19 || string(b[:8]) != magic {
		return nil, formatError("no header")
	}
	if b[8]>>4 != 0 {
		return nil, fmt.Errorf("opus: %w: version %d", audio.ErrUnsupported, b[8])
	}
	c := &Config{
		Channels:   int(b[9]),
		PreSkip:    int(binary.LittleEndian.Uint16(b[10:])),
		SampleRate: int(min(binary.LittleEndian.Uint32(b[12:]), 1<<31-1)),
		Gain:       int(int16(binary.LittleEndian.Uint16(b[16:]))),
		Family:     int(b[18]),
	}
	return c.parseMapping(b[19:])
}

// ParseMP4Config reads the content of the dOps box of MP4 files.
func ParseMP4Config(b []byte) (*Config, error) {
	if len(b) < 11 {
		return nil, formatError("no header")
	}
	if b[0] != 0 {
		return nil, fmt.Errorf("opus: %w: version %d", audio.ErrUnsupported, b[0])
	}
	c := &Config{
		Channels:   int(b[1]),
		PreSkip:    int(binary.BigEndian.Uint16(b[2:])),
		SampleRate: int(min(binary.BigEndian.Uint32(b[4:]), 1<<31-1)),
		Gain:       int(int16(binary.BigEndian.Uint16(b[8:]))),
		Family:     int(b[10]),
	}
	return c.parseMapping(b[11:])
}

func (c *Config) parseMapping(b []byte) (*Config, error) {
	if c.Family != 0 {
		if len(b) < 2+c.Channels {
			return nil, formatError("short header")
		}
		c.Streams, c.Coupled = int(b[0]), int(b[1])
		c.Mapping = slices.Clone(b[2 : 2+c.Channels])
	}
	if err := c.validate(); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *Config) validate() error {
	if c.Channels < 1 || c.Channels > 255 {
		return formatError("bad number of channels")
	}
	if c.PreSkip < 0 || c.PreSkip > 1<<16-1 || c.Gain < -1<<15 || c.Gain > 1<<15-1 {
		return formatError("bad header")
	}
	switch c.Family {
	case 0:
		if c.Channels > 2 {
			return formatError("bad number of channels")
		}
		return nil
	case 1:
		if c.Channels > 8 {
			return formatError("bad number of channels")
		}
	case 2, 255:
	default:
		return fmt.Errorf("opus: %w: channel mapping family %d", audio.ErrUnsupported, c.Family)
	}
	if c.Streams < 1 || c.Coupled < 0 || c.Coupled > c.Streams || c.Streams+c.Coupled > 255 || len(c.Mapping) != c.Channels {
		return formatError("bad channel mapping")
	}
	for _, m := range c.Mapping {
		if int(m) >= c.Streams+c.Coupled && m != 255 {
			return formatError("bad channel mapping")
		}
	}
	return nil
}

// Append adds the header of Ogg and Matroska files to b.
func (c *Config) Append(b []byte) []byte {
	b = append(b, magic...)
	b = append(b, 1, byte(c.Channels))
	b = binary.LittleEndian.AppendUint16(b, uint16(c.PreSkip))
	b = binary.LittleEndian.AppendUint32(b, uint32(c.SampleRate))
	b = binary.LittleEndian.AppendUint16(b, uint16(c.Gain))
	return c.appendMapping(b)
}

// AppendMP4 adds the content of the dOps box of MP4 files to b.
func (c *Config) AppendMP4(b []byte) []byte {
	b = append(b, 0, byte(c.Channels))
	b = binary.BigEndian.AppendUint16(b, uint16(c.PreSkip))
	b = binary.BigEndian.AppendUint32(b, uint32(c.SampleRate))
	b = binary.BigEndian.AppendUint16(b, uint16(c.Gain))
	return c.appendMapping(b)
}

func (c *Config) appendMapping(b []byte) []byte {
	b = append(b, byte(c.Family))
	if c.Family != 0 {
		b = append(b, byte(c.Streams), byte(c.Coupled))
		b = append(b, c.Mapping...)
	}
	return b
}

const (
	fl  = audio.FrontLeft
	fr  = audio.FrontRight
	fc  = audio.FrontCenter
	lfe = audio.LowFrequency
	bl  = audio.BackLeft
	br  = audio.BackRight
	bc  = audio.BackCenter
	sl  = audio.SideLeft
	sr  = audio.SideRight
)

// speakers has the order of Vorbis.
var speakers = [9][]audio.Layout{
	1: {fc},
	2: {fl, fr},
	3: {fl, fc, fr},
	4: {fl, fr, bl, br},
	5: {fl, fc, fr, bl, br},
	6: {fl, fc, fr, bl, br, lfe},
	7: {fl, fc, fr, sl, sr, bc, lfe},
	8: {fl, fc, fr, sl, sr, bl, br, lfe},
}

// format returns the format of the output, and the channel of the streams for each of
// its channels.
func (c *Config) format() (audio.Format, []int) {
	f := audio.Format{SampleRate: Rate, Channels: c.Channels}
	from := make([]int, c.Channels)
	if c.Family == 0 {
		for i := range from {
			from[i] = i
		}
		return f, from
	}
	for i, m := range c.Mapping {
		from[i] = int(m)
	}
	if c.Family != 1 {
		return f, from
	}
	for _, s := range speakers[c.Channels] {
		f.Layout |= s
	}
	for i, s := range speakers[c.Channels] {
		from[f.Layout.Index(s)] = int(c.Mapping[i])
	}
	if f.Layout == audio.DefaultLayout(f.Channels) {
		f.Layout = 0
	}
	return f, from
}
