package aac

import (
	"errors"
	"fmt"

	"github.com/notnil/audio"
)

// Config describes a stream of AAC, as the AudioSpecificConfig of MP4 and Matroska
// files does.
type Config struct {
	// Object is the kind of AAC: 2 is AAC-LC.
	Object int

	SampleRate int

	// ChannelConfig is the number for the usual sets of channels, from 1 to 7, 11
	// and 12. Zero means that Elements describes them.
	ChannelConfig int

	// FrameLen is the number of samples in a packet for each channel, 1024 or
	// 960.
	FrameLen int

	// SBR tells that the stream is HE-AAC: a decoder with spectral band
	// replication gives twice as many samples, at ExtensionRate. PS stands for
	// parametric stereo.
	SBR, PS       bool
	ExtensionRate int

	elements []element
}

// Kinds of syntactic elements.
const (
	idSCE = iota // one channel
	idCPE        // two channels
	idCCE        // coupling
	idLFE        // one channel with low frequencies
	idDSE        // other data
	idPCE        // description of the channels
	idFIL        // padding and extensions
	idEND
)

// element is one that has channels.
type element struct {
	kind, tag int
	speakers  [2]audio.Layout // zero if unknown
}

var rates = [...]int{96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350}

const (
	fl, fr   = audio.FrontLeft, audio.FrontRight
	fc, lfe  = audio.FrontCenter, audio.LowFrequency
	sl, sr   = audio.SideLeft, audio.SideRight
	bl, br   = audio.BackLeft, audio.BackRight
	flc, frc = audio.FrontLeftOfCenter, audio.FrontRightOfCenter
)

var (
	center = element{idSCE, 0, [2]audio.Layout{fc}}
	front  = element{idCPE, 0, [2]audio.Layout{fl, fr}}
	side   = element{idCPE, 0, [2]audio.Layout{sl, sr}}
	low    = element{idLFE, 0, [2]audio.Layout{lfe}}
	behind = element{idSCE, 0, [2]audio.Layout{audio.BackCenter}}
)

// channelConfigs has the elements of each channel configuration. Those of the same
// kind are told apart by their order.
var channelConfigs = [...][]element{
	1:  {center},
	2:  {front},
	3:  {center, front},
	4:  {center, front, behind},
	5:  {center, front, side},
	6:  {center, front, side, low},
	7:  {center, {idCPE, 0, [2]audio.Layout{flc, frc}}, front, side, low},
	11: {center, front, side, behind, low},
	12: {center, front, side, {idCPE, 0, [2]audio.Layout{bl, br}}, low},
}

// ParseConfig reads an AudioSpecificConfig.
func ParseConfig(data []byte) (*Config, error) {
	b := newBits(data)
	c := new(Config)
	object := func() int {
		v := int(b.read(5))
		if v == 31 {
			v = 32 + int(b.read(6))
		}
		return v
	}
	rate := func() int {
		i := b.read(4)
		if i == 15 {
			return int(b.read(24))
		}
		if int(i) >= len(rates) {
			return 0
		}
		return rates[i]
	}
	c.Object = object()
	c.SampleRate = rate()
	c.ChannelConfig = int(b.read(4))
	if c.Object == 5 || c.Object == 29 {
		c.SBR, c.PS = true, c.Object == 29
		c.ExtensionRate = rate()
		c.Object = object()
	}
	switch c.Object {
	case 1, 2, 3, 4, 6, 7, 17, 19, 20, 21, 22, 23:
	default:
		return nil, fmt.Errorf("aac: %w: audio object type %d", audio.ErrUnsupported, c.Object)
	}
	c.FrameLen = 1024
	if b.read(1) != 0 {
		c.FrameLen = 960
	}
	if b.read(1) != 0 {
		b.read(14) // delay of the core coder
	}
	extended := b.read(1) != 0
	if c.ChannelConfig == 0 {
		b.pce(c, 0)
	}
	if c.Object == 6 || c.Object == 20 {
		b.read(3)
	}
	if extended {
		if c.Object == 17 || c.Object == 19 || c.Object == 20 || c.Object == 23 {
			b.read(3)
		}
		b.read(1)
	}
	// Tools that older decoders do not know are announced behind the end.
	if !c.SBR && b.end-b.pos >= 16 && b.read(11) == 0x2b7 && object() == 5 && b.read(1) != 0 {
		c.SBR = true
		c.ExtensionRate = rate()
		if b.end-b.pos >= 12 && b.read(11) == 0x548 {
			c.PS = b.read(1) != 0
		}
	}
	if b.pos > b.end {
		return nil, errors.New("aac: the configuration is cut off")
	}
	return c, c.check()
}

func (c *Config) check() error {
	if c.SampleRate <= 0 {
		return formatError("bad sample rate")
	}
	if c.ChannelConfig != 0 {
		if c.ChannelConfig < 0 || c.ChannelConfig >= len(channelConfigs) || channelConfigs[c.ChannelConfig] == nil {
			return fmt.Errorf("aac: %w: channel configuration %d", audio.ErrUnsupported, c.ChannelConfig)
		}
		c.elements = channelConfigs[c.ChannelConfig]
	}
	if len(c.elements) == 0 {
		return formatError("no channels")
	}
	return nil
}

// Append adds the AudioSpecificConfig to b. Only the usual channel configurations
// can be written.
func (c *Config) Append(b []byte) []byte {
	var v uint64
	n := 0
	put := func(x uint64, bits int) { v, n = v<<bits|x, n+bits }
	rate := func(rate int) {
		index := 15
		for i, r := range rates {
			if r == rate {
				index = i
			}
		}
		put(uint64(index), 4)
		if index == 15 {
			put(uint64(rate), 24)
		}
	}
	put(uint64(c.Object), 5)
	rate(c.SampleRate)
	put(uint64(c.ChannelConfig), 4)
	if c.FrameLen == 960 {
		put(1, 1)
	} else {
		put(0, 1)
	}
	put(0, 2)
	flush := func() {
		for ; n >= 8; n -= 8 {
			b = append(b, byte(v>>(n-8)))
		}
	}
	flush()
	if c.SBR {
		// Older decoders do not read this far.
		put(0x2b7, 11)
		put(5, 5)
		put(1, 1)
		rate(c.ExtensionRate)
		flush()
		if c.PS {
			put(0x548, 11)
			put(1, 1)
		}
	}
	put(0, -n&7)
	flush()
	return b
}

// format returns the format of the samples and, for each channel in the order of
// the elements, the channel of the buffer.
func (c *Config) format() (audio.Format, []int) {
	f := audio.Format{SampleRate: c.SampleRate}
	known := true
	for _, e := range c.elements {
		for i := range e.channels() {
			f.Channels++
			s := e.speakers[i]
			known = known && s != 0 && f.Layout&s == 0
			f.Layout |= s
		}
	}
	if !known {
		f.Layout = 0
	}
	var order []int
	for _, e := range c.elements {
		for i := range e.channels() {
			if known {
				order = append(order, f.Layout.Index(e.speakers[i]))
			} else {
				order = append(order, len(order))
			}
		}
	}
	if f.Layout == audio.DefaultLayout(f.Channels) {
		f.Layout = 0
	}
	return f, order
}

func (e *element) channels() int {
	if e.kind == idCPE {
		return 2
	}
	return 1
}

// pce reads a program config element behind its tag. Its end is aligned to bytes
// from the position start.
func (b *bits) pce(c *Config, start int) {
	b.read(4) // tag
	b.read(2)
	index := b.read(4)
	if c.SampleRate == 0 && int(index) < len(rates) {
		c.SampleRate = rates[index]
	}
	front, side, back, low := b.read(4), b.read(4), b.read(4), b.read(2)
	data, coupling := b.read(3), b.read(4)
	for range 2 {
		if b.read(1) != 0 {
			b.read(4) // mixdown elements
		}
	}
	if b.read(1) != 0 {
		b.read(3)
	}
	c.elements = nil
	list := func(n uint, single audio.Layout, pairs ...[2]audio.Layout) {
		var es []element
		count := 0
		for range n {
			e := element{kind: int(b.read(1)), tag: int(b.read(4))}
			count += e.kind
			es = append(es, e)
		}
		// The pairs go outward from the center.
		pairs = pairs[max(0, len(pairs)-count):]
		for i := range es {
			if es[i].kind == idSCE {
				es[i].speakers[0], single = single, 0
			} else if len(pairs) > 0 {
				es[i].speakers, pairs = pairs[0], pairs[1:]
			}
		}
		c.elements = append(c.elements, es...)
	}
	list(front, fc, [2]audio.Layout{flc, frc}, [2]audio.Layout{fl, fr})
	list(side, 0, [2]audio.Layout{sl, sr})
	list(back, audio.BackCenter, [2]audio.Layout{bl, br})
	if side == 0 && c.elementsCount() <= 5 {
		// The usual five channels have those behind at the sides.
		for i := range c.elements {
			if c.elements[i].speakers[0] == bl {
				c.elements[i].speakers = [2]audio.Layout{sl, sr}
			}
		}
	}
	for i := range low {
		e := element{kind: idLFE, tag: int(b.read(4))}
		if i == 0 {
			e.speakers[0] = lfe
		}
		c.elements = append(c.elements, e)
	}
	b.read(4 * data)
	b.pos += 5 * int(coupling)
	b.pos += (start - b.pos) & 7
	b.pos += 8 * int(b.read(8)) // comment
}

func (c *Config) elementsCount() int {
	n := 0
	for i := range c.elements {
		n += c.elements[i].channels()
	}
	return n
}

func formatError(reason string) error { return &audio.FormatError{Format: "aac", Reason: reason} }
