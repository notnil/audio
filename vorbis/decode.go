package vorbis

import (
	"math"
	mathbits "math/bits"
	"sync"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/dct"
)

// Decoder decodes packets, as Matroska and WebM files have them.
type Decoder struct {
	config *Config
	format audio.Format
	to     []int // the channel of the output for each one of the stream
	banks  [2]*filterbank

	before int         // lines of the last block, or 0
	tails  [][]float32 // the second halves of that block

	shapes  []shape
	silent  []bool
	quiet   []bool
	ends    []int
	list    [][]float32
	spectra [][]float32
	mixed   []float32
	classes []uint8
	y, tmp  []float32
	out     audio.Buffer
	parts   [][]float32
}

// NewDecoder returns a decoder. The configuration comes from ParseConfig or NewConfig, and
// can be used by several decoders.
func NewDecoder(c *Config) (*Decoder, error) {
	if len(c.modes) == 0 {
		return nil, formatError("no header")
	}
	d := &Decoder{config: c}
	d.format, d.to = c.format()
	most := c.sizes[1]
	for i, n := range c.sizes {
		d.banks[i] = bank(n)
	}
	for range c.Channels {
		d.tails = append(d.tails, make([]float32, most/2))
		d.spectra = append(d.spectra, make([]float32, most))
	}
	d.shapes, d.ends = make([]shape, c.Channels), make([]int, c.Channels)
	d.silent, d.quiet = make([]bool, c.Channels), make([]bool, c.Channels)
	d.parts = make([][]float32, c.Channels)
	d.y, d.tmp = make([]float32, most), make([]float32, 2*most)
	room := 0
	for i := range c.residues {
		room = max(room, c.residues[i].room(c.Channels, most))
		if c.residues[i].kind == 2 {
			d.mixed = make([]float32, most*c.Channels)
		}
	}
	d.classes = make([]uint8, room)
	return d, nil
}

// Reset forgets the packets so far. Call it before packets from another place.
func (d *Decoder) Reset() { d.before = 0 }

// Format returns the format of the samples, which have floating point.
func (d *Decoder) Format() audio.Format { return d.format }

// Decode decodes a packet. The buffer is valid until the next call. The first packet after the
// start or Reset gives no samples, since each block of samples needs two packets.
func (d *Decoder) Decode(packet []byte) (*audio.Buffer, error) {
	n := d.config.lines(packet)
	if n == 0 {
		return nil, errDamaged
	}
	size := 0
	if d.before > 0 {
		size = d.before/2 + n/2
	}
	d.out.Reset(d.format, size)
	copy(d.parts, d.out.Float)
	d.decode(packet, d.parts)
	return &d.out, nil
}

var errDamaged = formatError("damaged packet")

// lines returns how many lines the block of a packet has, or 0 if it is not one.
func (c *Config) lines(packet []byte) int {
	if len(packet) == 0 || packet[0]&1 != 0 {
		return 0
	}
	i := int(packet[0]>>1) & (1<<mathbits.Len(uint(len(c.modes)-1)) - 1)
	if i >= len(c.modes) {
		return 0
	}
	return c.sizes[c.modes[i].long]
}

// Samples returns how many samples the decoder returns for a packet, given the one before it, or
// nil if there is none. It is 0 for damaged packets.
func (c *Config) Samples(before, packet []byte) int {
	a, b := c.lines(before), c.lines(packet)
	if a == 0 || b == 0 {
		return 0
	}
	return (a + b) / 2
}

// decode writes the samples of a packet to out, which has the right length. If that is zero,
// it only prepares for the next packet.
func (d *Decoder) decode(packet []byte, out [][]float32) {
	c := d.config
	r := bits{b: packet}
	r.read(1)
	m := &c.modes[r.read(mathbits.Len(uint(len(c.modes)-1)))]
	if m.long == 1 {
		r.read(2) // the kinds of its neighbors, which we know
	}
	n := c.sizes[m.long]
	p := m.mapping
	for i := range d.shapes {
		d.silent[i] = !p.parts[p.mux[i]].floor.read(&r, &d.shapes[i])
		clear(d.spectra[i][:n])
		d.ends[i] = 0
	}
	// Both channels of a pair have lines if one of them does. All of the output of a silent
	// one is still zero.
	quiet := d.quiet
	copy(quiet, d.silent)
	for _, x := range p.pairs {
		if !quiet[x.magnitude] || !quiet[x.angle] {
			quiet[x.magnitude], quiet[x.angle] = false, false
		}
	}
	for i, part := range p.parts {
		channels := p.list[i]
		if len(channels) == 0 {
			continue
		}
		list := d.list[:0]
		for _, k := range channels {
			if !quiet[k] {
				list = append(list, d.spectra[k][:n])
			}
		}
		d.list = list
		if len(list) == 0 {
			continue
		}
		x := part.residue
		end := 0
		switch {
		case x.kind != 2:
			end = x.read(&r, list, d.classes)
		case len(channels) == 1:
			list[0] = d.spectra[channels[0]][:n]
			end = x.read(&r, list, d.classes)
		default:
			mixed := d.mixed[:n*len(channels)]
			clear(mixed)
			list = append(list[:0], mixed)
			end = x.read(&r, list, d.classes)
			end = (end + len(channels) - 1) / len(channels)
			if len(channels) == 2 {
				apart(d.spectra[channels[0]][:end], d.spectra[channels[1]][:end], mixed[:2*end])
				break
			}
			for j, k := range channels {
				s := d.spectra[k][:end]
				for i := range s {
					s[i] = mixed[i*len(channels)+j]
				}
			}
		}
		for _, k := range channels {
			d.ends[k] = end
		}
	}
	for i := len(p.pairs) - 1; i >= 0; i-- {
		x := p.pairs[i]
		end := max(d.ends[x.magnitude], d.ends[x.angle])
		d.ends[x.magnitude], d.ends[x.angle] = end, end
		decouple(d.spectra[x.magnitude][:end], d.spectra[x.angle][:end])
	}
	b := d.banks[m.long]
	for i := range d.shapes {
		x := d.spectra[i][:n]
		tail := d.tails[i][:n/2]
		o := out[d.to[i]]
		if d.silent[i] || d.ends[i] == 0 {
			clear(d.y[:n])
		} else {
			p.parts[p.mux[i]].floor.apply(x, &d.shapes[i], d.ends[i])
			b.plan.Transform(d.y[:n], x, d.tmp)
		}
		if len(o) > 0 {
			d.join(o, d.tails[i][:d.before/2], d.y[:n])
		}
		dct.Mirror(tail, d.y[:n/2])
	}
	d.before = n
}

// join makes samples of the end of the last block and the start of this one.
func (d *Decoder) join(out, tail, y []float32) {
	n := len(y)
	b := y[n/2:]
	if d.before >= n {
		flat := (d.before - n) / 2
		copy(out, tail[:flat])
		dct.Overlap(out[flat:], tail[flat:], b, bank(n).window)
		return
	}
	flat := (n - d.before) / 2
	dct.Overlap(out[:d.before], tail, b[flat:], bank(d.before).window)
	for i, v := range b[:flat] {
		out[len(out)-1-i] = -v
	}
}

// filterbank turns spectra into samples.
type filterbank struct {
	plan   *dct.Plan
	window []float32 // its rising half
}

// banks are for 32 to 4096 lines.
var banks = func() (t [8]func() *filterbank) {
	for i := range t {
		t[i] = sync.OnceValue(func() *filterbank {
			n := 32 << i
			b := &filterbank{plan: dct.New(n), window: make([]float32, n)}
			for i := range b.window {
				s := math.Sin((float64(i) + 0.5) / float64(n) * math.Pi / 2)
				b.window[i] = float32(math.Sin(math.Pi / 2 * s * s))
			}
			return b
		})
	}
	return t
}()

func bank(n int) *filterbank { return banks[mathbits.Len(uint(n))-6]() }

// decoupleGo turns magnitudes and angles back into two channels.
func decoupleGo(m, a []float32) {
	a = a[:len(m)]
	for i, x := range m {
		y := a[i]
		d := y
		if !(x > 0) {
			d = -y
		}
		if y > 0 {
			a[i] = x - d
		} else {
			m[i], a[i] = x+d, x
		}
	}
}

// apartGo splits lines of two channels that come in turns.
func apartGo(a, b, both []float32) {
	b, both = b[:len(a)], both[:2*len(a)]
	for i := range a {
		a[i], b[i] = both[2*i], both[2*i+1]
	}
}
