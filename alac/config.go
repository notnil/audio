// Package alac encodes and decodes Apple Lossless, which keeps every sample as it is.
//
// Decoder and Encoder handle packets as they are in MP4 files, whose names end in .m4a. Reader and
// Writer are for CAF files.
package alac

import (
	"encoding/binary"
	"fmt"

	"github.com/notnil/audio"
)

// Config describes a stream. Files store it in a form that Apple calls the magic cookie.
type Config struct {
	SampleRate int
	Channels   int // 1 to 8
	Bits       int // 16, 20, 24 or 32

	// PacketSamples is the number of samples per channel in all packets but the last one.
	PacketSamples int

	// MaxPacket is the size of the largest packet in bytes, and Bitrate the average number of
	// bits per second. They are zero if not known.
	MaxPacket, Bitrate int

	// Parameters of the entropy coder.
	mean, rate, limit uint8
}

const (
	defaultSamples = 4096
	maxSamples     = 1 << 16

	defaultMean  = 10
	defaultRate  = 40
	defaultLimit = 14
)

func formatError(format string, args ...any) error {
	return &audio.FormatError{Format: "alac", Reason: fmt.Sprintf(format, args...)}
}

// ParseConfig reads the configuration of a file. That of an MP4 file is in the box "alac" of the
// sample entry; it can have the header of the box in front, and that of others.
func ParseConfig(b []byte) (*Config, error) {
	for len(b) >= 12 && (string(b[4:8]) == "frma" || string(b[4:8]) == "alac") {
		b = b[12:]
	}
	if len(b) == 28 && binary.BigEndian.Uint32(b) == 0 {
		b = b[4:] // the version of the box
	}
	if len(b) < 24 {
		return nil, formatError("a configuration of %d bytes", len(b))
	}
	be := binary.BigEndian
	c := &Config{
		PacketSamples: int(be.Uint32(b)), Bits: int(b[5]), rate: b[6], mean: b[7], limit: b[8], Channels: int(b[9]),
		MaxPacket: int(be.Uint32(b[12:])), Bitrate: int(be.Uint32(b[16:])), SampleRate: int(int32(be.Uint32(b[20:]))),
	}
	if b[4] != 0 {
		return nil, fmt.Errorf("alac: %w: version %d", audio.ErrUnsupported, b[4])
	}
	return c, c.check()
}

func (c *Config) check() error {
	switch {
	case c.SampleRate <= 0:
		return formatError("bad sample rate %d", c.SampleRate)
	case c.Channels < 1 || c.Channels > 8:
		return formatError("%d channels", c.Channels)
	case c.Bits != 16 && c.Bits != 20 && c.Bits != 24 && c.Bits != 32:
		return formatError("samples of %d bits", c.Bits)
	case uint(c.PacketSamples-1) >= maxSamples:
		return formatError("packets of %d samples", c.PacketSamples)
	}
	return nil
}

// Append adds the configuration in the form that files store.
func (c *Config) Append(b []byte) []byte {
	be := binary.BigEndian
	b = be.AppendUint32(b, uint32(c.PacketSamples))
	b = append(b, 0, byte(c.Bits), c.rate, c.mean, c.limit, byte(c.Channels), 0, 255)
	b = be.AppendUint32(b, uint32(c.MaxPacket))
	b = be.AppendUint32(b, uint32(c.Bitrate))
	b = be.AppendUint32(b, uint32(c.SampleRate))
	if c.Channels > 2 {
		b = be.AppendUint32(b, 24)
		b = append(b, "chan\x00\x00\x00\x00"...)
		b = be.AppendUint32(b, orders[c.Channels-1].tag)
		b = append(b, make([]byte, 8)...)
	}
	return b
}

// Format returns the format of the samples.
func (c *Config) Format() audio.Format {
	return audio.Format{SampleRate: c.SampleRate, Channels: c.Channels, Bits: c.Bits, Layout: orders[c.Channels-1].layout}
}

// order is how a number of channels is stored.
type order struct {
	tag      uint32 // of Apple, for the speakers
	layout   audio.Layout
	channels []int // where the stored channels are in a buffer
	elements []int // how many channels are coded together
}

// orders has the only layouts that the format knows.
var orders = [8]order{
	{100<<16 | 1, audio.Mono, []int{0}, []int{1}},
	{101<<16 | 2, audio.Stereo, []int{0, 1}, []int{2}},
	{113<<16 | 3, audio.Surround30, []int{2, 0, 1}, []int{1, 2}},
	{116<<16 | 4, audio.Surround30 | audio.BackCenter, []int{2, 0, 1, 3}, []int{1, 2, 1}},
	{120<<16 | 5, audio.Surround50, []int{2, 0, 1, 3, 4}, []int{1, 2, 2}},
	{124<<16 | 6, audio.Surround51, []int{2, 0, 1, 4, 5, 3}, []int{1, 2, 2, 1}},
	{142<<16 | 7, audio.Surround61, []int{2, 0, 1, 5, 6, 4, 3}, []int{1, 2, 2, 1, 1}},
	{127<<16 | 8, audio.Surround51 | audio.FrontLeftOfCenter | audio.FrontRightOfCenter, []int{2, 4, 5, 0, 1, 6, 7, 3}, []int{1, 2, 2, 2, 1}},
}
