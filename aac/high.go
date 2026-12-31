package aac

import (
	"fmt"

	"github.com/notnil/audio"
)

// highDecoder is the part of a decoder that HE-AAC needs.
type highDecoder struct {
	config   *Config
	format   audio.Format
	elements []replicator // of the configuration
	core     [][]float32  // the channels of AAC-LC, in the order of the elements
	stereo   *parametric  // for mono
	same     bool         // the sample rate is that of the core
	work     sbrWork

	found, foundStereo bool // data in any packet
}

func newHighDecoder(c *Config) (*highDecoder, error) {
	h := &highDecoder{config: c}
	switch c.ExtensionRate {
	case 2 * c.SampleRate:
	case c.SampleRate:
		h.same = true
	default:
		return nil, fmt.Errorf("aac: %w: HE-AAC with %d Hz from %d Hz", audio.ErrUnsupported, c.ExtensionRate, c.SampleRate)
	}
	sbrBooks.Do(initSBR)
	h.format, _ = c.format()
	h.format.SampleRate = c.ExtensionRate
	for range h.format.Channels {
		h.core = append(h.core, make([]float32, c.FrameLen))
	}
	h.elements = make([]replicator, len(c.elements))
	if c.PS && h.format.Channels == 1 {
		h.stereo = new(parametric)
		h.format = audio.Format{SampleRate: c.ExtensionRate, Channels: 2}
	}
	return h, nil
}

func (h *highDecoder) resetState() {
	clear(h.elements)
	if h.stereo != nil {
		*h.stereo = parametric{}
	}
}

// extension reads a fill element behind an element with channels.
func (h *highDecoder) extension(b *bits, at, end int) {
	kind := b.read(4)
	e := &h.config.elements[at]
	if kind != 13 && kind != 14 || e.kind == idLFE {
		return
	}
	h.found = true
	r := &h.elements[at]
	r.read(b, end, e.channels(), h.config.FrameLen/64, 2*h.config.SampleRate, kind == 14, func(b *bits, end int) {
		h.foundStereo = true
		if h.stereo != nil {
			h.stereo.read(b, end, h.config.FrameLen/32)
		}
	})
}

// decodeHigh decodes a packet of HE-AAC.
func (d *Decoder) decodeHigh() (*audio.Buffer, error) {
	h := d.high
	for i := range h.elements {
		h.elements[i].present, h.elements[i].reset = false, false
	}
	if h.stereo != nil {
		h.stereo.present = false
	}
	// The core writes its channels where they are in the buffer.
	if err := d.block(h.core); err != nil {
		return nil, err
	}
	slots := d.config.FrameLen / 32
	size := 2 * d.config.FrameLen
	if h.same {
		size = d.config.FrameLen
	}
	d.out.Reset(d.format, size)
	if h.stereo != nil {
		r := &h.elements[0]
		if !r.present {
			r.off()
		}
		x, y := r.process(0, h.core[0], &h.work), h.work.x[1][:slots+ahead]
		if h.stereo.on {
			h.stereo.apply(x, y)
			r.ch[1].synthesize(d.out.Float[1], y[:slots], &h.work)
		}
		r.ch[0].synthesize(d.out.Float[0], x[:slots], &h.work)
		if !h.stereo.on {
			copy(d.out.Float[1], d.out.Float[0])
			r.ch[1].voices = r.ch[0].voices
		}
		return &d.out, nil
	}
	ch := 0
	for i := range h.elements {
		r := &h.elements[i]
		if !r.present {
			r.off()
		}
		for j := range d.config.elements[i].channels() {
			at := d.order[ch]
			x := r.process(j, h.core[at], &h.work)
			r.ch[j].synthesize(d.out.Float[at], x[:slots], &h.work)
			ch++
		}
	}
	return &d.out, nil
}

// detect looks for HE-AAC in a packet and changes the configuration to it. It reports if the packet
// has any.
func (c *Config) detect(packet []byte) bool {
	try := *c
	if !try.SBR {
		try.SBR, try.ExtensionRate = true, 2*c.SampleRate
	}
	d, err := newDecoder(&try)
	if err != nil {
		return false
	}
	if _, err := d.Decode(packet); err != nil || !d.high.found {
		return false
	}
	c.SBR, c.ExtensionRate = true, try.ExtensionRate
	c.PS = c.PS || d.high.foundStereo
	return true
}
