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

	scanning bool
	pieces   []piece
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

// forget removes the state but for the bands, after a damaged packet.
func (h *highDecoder) forget() {
	for i := range h.elements {
		r := &h.elements[i]
		*r = replicator{header: r.header, bands: r.bands, limits: r.limits}
	}
	if h.stereo != nil {
		*h.stereo = parametric{}
	}
}

func (h *highDecoder) resetState() {
	clear(h.elements)
	if h.stereo != nil {
		*h.stereo = parametric{}
	}
}

// extension reads a fill element behind an element with channels.
func (h *highDecoder) extension(b *bits, at, end int) {
	if h.scanning {
		h.pieces = append(h.pieces, piece{at, b.pos, end})
		return
	}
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

// begin is called before a packet, and end behind it.
func (h *highDecoder) begin() {
	for i := range h.elements {
		h.elements[i].present, h.elements[i].reset = false, false
	}
	if h.stereo != nil {
		h.stereo.present = false
	}
}

func (h *highDecoder) end() {
	for i := range h.elements {
		if r := &h.elements[i]; !r.present {
			r.off()
		}
	}
}

// Most of the state of a decoder depends on the last two packets only. The rest is in a snapshot,
// which can be had without decoding the sound. So packets can be decoded on several goroutines,
// but for parametric stereo, whose filters go on forever.
type snapshot []struct {
	header sbrHeader
	bands  *sbrBands
	limits []int
	ch     [2]course
}

func (h *highDecoder) snapshot() snapshot {
	s := make(snapshot, len(h.elements))
	for i := range s {
		r := &h.elements[i]
		s[i].header, s[i].bands, s[i].limits = r.header, r.bands, r.limits
		s[i].ch = [2]course{r.ch[0].course, r.ch[1].course}
	}
	return s
}

func (h *highDecoder) restore(s snapshot) {
	for i := range s {
		r := &h.elements[i]
		r.header, r.bands, r.limits = s[i].header, s[i].bands, s[i].limits
		r.ch[0].course, r.ch[1].course = s[i].ch[0], s[i].ch[1]
	}
}

// piece is where a packet has data for high frequencies.
type piece struct{ element, start, end int }

// scan finds them. It returns nil and false if the packet is damaged.
func (d *Decoder) scan(packet []byte) ([]piece, bool) {
	h := d.high
	h.scanning, h.pieces = true, nil
	d.b.reset(packet)
	err := d.block(h.core)
	h.scanning = false
	return h.pieces, err == nil
}

// follow brings the state behind a packet that was scanned.
func (h *highDecoder) follow(b *bits, packet []byte, pieces []piece, good bool) {
	h.begin()
	b.reset(packet)
	for _, p := range pieces {
		b.pos = p.start
		h.extension(b, p.element, p.end)
	}
	if !good {
		h.forget()
		return
	}
	h.end()
	for i := range h.elements {
		r := &h.elements[i]
		if !r.present {
			continue
		}
		for j := range h.config.elements[i].channels() {
			r.ch[j].pass(r.bands, r.reset)
		}
	}
}

// decodeHigh decodes a packet of HE-AAC.
func (d *Decoder) decodeHigh() (*audio.Buffer, error) {
	h := d.high
	h.begin()
	// The core writes its channels where they are in the buffer.
	if err := d.block(h.core); err != nil {
		clear(d.tails)
		h.forget()
		return nil, err
	}
	h.end()
	slots := d.config.FrameLen / 32
	size := 2 * d.config.FrameLen
	if h.same {
		size = d.config.FrameLen
	}
	d.out.Reset(d.format, size)
	if h.stereo != nil {
		r := &h.elements[0]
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
		for j := range d.config.elements[i].channels() {
			at := d.order[ch]
			x := r.process(j, h.core[at], &h.work)
			r.ch[j].synthesize(d.out.Float[at], x[:slots], &h.work)
			ch++
		}
	}
	return &d.out, nil
}

// Detect looks for HE-AAC in the first packet of a stream and returns the AudioSpecificConfig for
// what it finds. That is config itself if it tells everything already. Encoders often leave HE-AAC
// out of it, so that older decoders play at least the lower half of the frequencies.
func Detect(config, packet []byte) []byte {
	c, err := ParseConfig(config)
	if err != nil {
		return config
	}
	old := *c
	if c.detect(packet); c.SBR == old.SBR && c.PS == old.PS || c.ChannelConfig == 0 {
		return config
	}
	return c.Append(nil)
}

// detect changes the configuration to HE-AAC if a packet has some. It reports if there is nothing
// more to find in others.
func (c *Config) detect(packet []byte) bool {
	try := *c
	if !try.SBR {
		d, err := newDecoder(c)
		if err != nil {
			return true
		}
		if _, err := d.Decode(packet); err != nil || !d.replicated {
			return err == nil
		}
		try.SBR, try.ExtensionRate = true, 2*c.SampleRate
	}
	d, err := newDecoder(&try)
	if err != nil {
		return true
	}
	if _, err := d.Decode(packet); err != nil {
		return false
	}
	if !d.high.found {
		return true
	}
	c.SBR, c.ExtensionRate = true, try.ExtensionRate
	c.PS = c.PS || d.high.foundStereo
	return c.PS || d.format.Channels > 1 || d.high.elements[0].bands != nil
}
