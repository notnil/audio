package aac

import (
	"fmt"
	"math"

	"github.com/notnil/audio"
)

var errDamaged = formatError("damaged packet")

// Decoder decodes packets, the access units of MP4 and Matroska files. Each one
// gives Config.FrameLen samples. The first packet starts before the sound: encoders
// add one or two packets there, and containers tell how many samples to drop.
type Decoder struct {
	config Config
	format audio.Format
	order  []int
	bank   *filterbank
	bands  bands
	b      bits
	ch     [2]channel
	tails  []tail
	work   work
	out    audio.Buffer
	noise  uint32
	ms     [120]bool
	high   *highDecoder // of HE-AAC

	replicated bool // there was data for high frequencies
}

// bands has the borders of the bands and the limits of TNS.
type bands struct {
	long, short       []uint16
	tnsLong, tnsShort int
}

// info is the part of a channel that two channels can share.
type info struct {
	sequence, shape byte
	bands           int // for each group
	groups          int
	size            [8]int // windows in each group
	offsets         []uint16
}

type channel struct {
	info
	books  [120]byte
	scales [120]int16 // the gain, or the direction of intensity stereo
	spec   [1024]float32
	tns    tns
}

type tns struct {
	count   [8]int
	filters [8][3]tnsFilter
}

type tnsFilter struct {
	length, order int
	down          bool
	coefs         [12]float32
}

// NewDecoder returns a decoder for a stream with this AudioSpecificConfig, which is
// the decoder-specific information of an MP4 file and the CodecPrivate of a
// Matroska file.
//
// Not all files tell that they have HE-AAC, since older decoders can play the lower half of its
// frequencies. This is what the decoder gives then. Detect finds out more from the first packet.
func NewDecoder(config []byte) (*Decoder, error) {
	c, err := ParseConfig(config)
	if err != nil {
		return nil, err
	}
	return newDecoder(c)
}

func newDecoder(c *Config) (*Decoder, error) {
	if c.Object != 2 {
		return nil, fmt.Errorf("aac: %w: audio object type %d", audio.ErrUnsupported, c.Object)
	}
	tables.Do(initTables)
	d := &Decoder{config: *c}
	d.format, d.order = c.format()
	d.bank = filterbanks[0]()
	if c.FrameLen == 960 {
		d.bank = filterbanks[1]()
	}
	d.bands = bandsFor(c.SampleRate, c.FrameLen)
	d.tails = make([]tail, len(d.order))
	if c.SBR {
		var err error
		if d.high, err = newHighDecoder(c); err != nil {
			return nil, err
		}
		d.format = d.high.format
	}
	return d, nil
}

func bandsFor(rate, frame int) bands {
	b := func() bands {
		switch {
		case rate >= 75132:
			return bands{long96[:], short96[:], 31, 9}
		case rate >= 55426:
			return bands{long64[:], short64[:], 34, 10}
		case rate >= 46009:
			return bands{long48[:], short48[:], 40, 14}
		case rate >= 37566:
			return bands{long48[:], short48[:], 42, 14}
		case rate >= 27713:
			return bands{long32[:], short48[:], 51, 14}
		case rate >= 18783:
			return bands{long24[:], short24[:], 46, 14}
		case rate >= 9391:
			return bands{long16[:], short16[:], 42, 14}
		}
		return bands{long8[:], short8[:], 39, 14}
	}()
	if frame != 1024 {
		cut := func(t []uint16, end int) []uint16 {
			var c []uint16
			for _, v := range t {
				if int(v) >= end {
					break
				}
				c = append(c, v)
			}
			return append(c, uint16(end))
		}
		b.long, b.short = cut(b.long, frame), cut(b.short, frame/8)
	}
	return b
}

// Format returns the format of the decoded audio, with samples in floating point.
func (d *Decoder) Format() audio.Format { return d.format }

// Config returns what the stream says about itself.
func (d *Decoder) Config() Config { return d.config }

// Reset prepares for packets that do not follow the last one, such as after
// seeking. The first packet then only gives sound that fades in.
func (d *Decoder) Reset() {
	clear(d.tails)
	if d.high != nil {
		d.high.resetState()
	}
}

// Decode decodes a packet. The buffer is valid until the next call. After an error
// the next packets can still be decoded.
func (d *Decoder) Decode(packet []byte) (*audio.Buffer, error) {
	d.b.reset(packet)
	if d.high != nil {
		return d.decodeHigh()
	}
	d.out.Reset(d.format, d.config.FrameLen)
	if err := d.block(d.out.Float); err != nil {
		clear(d.tails) // the next packet should not depend on those before this one
		return nil, err
	}
	return &d.out, nil
}

// block decodes a raw data block.
func (d *Decoder) block(out [][]float32) error {
	b := &d.b
	start := b.pos
	// The noise of a packet depends on nothing else, so packets can be decoded in
	// any order.
	d.noise = uint32(b.end-b.pos)*2654435761 | 1
	done, used := 0, 0 // channels and elements
	last := -1         // element
	var seen uint64
	for {
		if b.pos > b.end {
			return errDamaged
		}
		kind := int(b.read(3))
		switch kind {
		case idEND:
			b.pos += (start - b.pos) & 7
			if b.pos > b.end {
				return errDamaged
			}
			if done != len(d.order) {
				if done == 0 && b.pos-start <= 8 {
					return errDamaged
				}
				// Missing channels are silent.
				ch := 0
				for i := range d.config.elements {
					for range d.config.elements[i].channels() {
						if seen>>i&1 == 0 {
							clear(out[d.order[ch]])
							d.tails[ch] = tail{}
						}
						ch++
					}
				}
			}
			return nil
		case idSCE, idLFE, idCPE:
			tag := int(b.read(4))
			at, ch := d.find(kind, tag, seen, used)
			if at < 0 {
				return formatError("a packet has channels that the configuration does not have")
			}
			seen |= 1 << at
			used++
			n := 1
			if kind == idCPE {
				n = 2
			}
			if err := d.element(n); err != nil {
				return err
			}
			for i := range n {
				if d.high != nil && d.high.scanning {
					break
				}
				c := &d.ch[i]
				d.bank.synthesize(out[d.order[ch+i]], c.spec[:], c.sequence, c.shape, &d.tails[ch+i], &d.work)
			}
			done += n
			last = at
		case idCCE:
			return fmt.Errorf("aac: %w: coupling channels", audio.ErrUnsupported)
		case idDSE:
			b.read(4)
			align := b.read(1) != 0
			n := b.read(8)
			if n == 255 {
				n += b.read(8)
			}
			if align {
				b.pos += (start - b.pos) & 7
			}
			b.pos += 8 * int(n)
		case idPCE:
			var c Config
			b.pce(&c, start)
		case idFIL:
			n := b.read(4)
			if n == 15 {
				n += b.read(8) - 1
			}
			next := b.pos + 8*int(n)
			if kind := b.peek() >> 60; n > 0 && (kind == 13 || kind == 14) {
				d.replicated = true
			}
			if d.high != nil && last >= 0 && n > 0 && next <= b.end {
				d.high.extension(b, last, next)
			}
			b.pos = next
		}
	}
}

// find returns the element of the configuration that one of a packet is, and its
// first channel.
func (d *Decoder) find(kind, tag int, seen uint64, used int) (at, ch int) {
	for i := range d.config.elements {
		e := &d.config.elements[i]
		if e.kind == kind && seen>>i&1 == 0 && (d.config.ChannelConfig != 0 || e.tag == tag) {
			return i, ch
		}
		ch += e.channels()
	}
	return -1, 0
}

// element reads the spectrum of one or two channels and undoes the tools.
func (d *Decoder) element(channels int) error {
	b := &d.b
	common, mask := false, uint(0)
	if channels == 2 {
		if common = b.read(1) != 0; common {
			if err := d.info(&d.ch[0].info); err != nil {
				return err
			}
			d.ch[1].info = d.ch[0].info
			in := &d.ch[0].info
			switch mask = b.read(2); mask {
			case 1:
				for i := range in.groups * in.bands {
					d.ms[i] = b.read(1) != 0
				}
			case 2:
				for i := range d.ms {
					d.ms[i] = true
				}
			case 3:
				return errDamaged
			}
		}
	}
	for i := range channels {
		if err := d.channel(&d.ch[i], common); err != nil {
			return err
		}
	}
	if common {
		d.stereo(mask)
	} else {
		for i := range channels {
			d.fillNoise(&d.ch[i], nil, nil)
			for _, book := range d.ch[i].books[:d.ch[i].groups*d.ch[i].bands] {
				if book >= bookIntensity {
					return errDamaged
				}
			}
		}
	}
	for i := range channels {
		d.ch[i].filter(&d.bands, d.config.FrameLen/8)
	}
	return nil
}

func (d *Decoder) info(in *info) error {
	b := &d.b
	b.read(1)
	in.sequence, in.shape = byte(b.read(2)), byte(b.read(1))
	in.groups, in.size[0] = 1, 1
	if in.sequence == eightShort {
		in.bands = int(b.read(4))
		in.offsets = d.bands.short
		for range 7 {
			if b.read(1) == 0 {
				in.size[in.groups] = 0
				in.groups++
			}
			in.size[in.groups-1]++
		}
	} else {
		in.bands = int(b.read(6))
		in.offsets = d.bands.long
		if b.read(1) != 0 {
			return fmt.Errorf("aac: %w: prediction", audio.ErrUnsupported)
		}
	}
	if in.bands >= len(in.offsets) {
		return errDamaged
	}
	return nil
}

func (d *Decoder) channel(c *channel, common bool) error {
	b := &d.b
	global := int(b.read(8))
	if !common {
		if err := d.info(&c.info); err != nil {
			return err
		}
	}
	short := c.sequence == eightShort

	// The codebooks, in runs of bands.
	lengthBits, escape := uint(5), 31
	if short {
		lengthBits, escape = 3, 7
	}
	for g := range c.groups {
		for i := 0; i < c.bands; {
			book := byte(b.read(4))
			n := 0
			for {
				v := int(b.read(lengthBits))
				n += v
				if v != escape {
					break
				}
				if n > c.bands {
					return errDamaged
				}
			}
			if book == 12 || n > c.bands-i || b.pos > b.end {
				return errDamaged
			}
			for range n {
				c.books[g*c.bands+i] = book
				i++
			}
		}
	}

	// The scale factors are coded as differences.
	gain, noise, direction, first := global, global-90, 0, true
	for i, book := range c.books[:c.groups*c.bands] {
		if book == bookZero {
			continue
		}
		delta := 0
		if book == bookNoise && first {
			first = false
			delta = int(b.read(9)) - 256
		} else {
			e := tables.scale.find(b.peek())
			b.pos += int(e & 31)
			delta = int(e>>5) - 60
		}
		switch book {
		case bookNoise:
			noise += delta
			c.scales[i] = int16(min(max(noise, -156), 255))
		case bookIntensity, bookInPhase:
			direction += delta
			c.scales[i] = int16(min(max(direction, -155), 256))
		default:
			gain += delta
			if gain < 0 || gain > 255 {
				return errDamaged
			}
			c.scales[i] = int16(gain)
		}
	}

	var pulses [4]struct{ at, size int }
	count := 0
	if b.read(1) != 0 {
		if short {
			return errDamaged
		}
		count = int(b.read(2)) + 1
		start := int(b.read(6))
		if start >= len(c.offsets) {
			return errDamaged
		}
		at := int(c.offsets[start])
		for i := range count {
			at += int(b.read(5))
			pulses[i].at, pulses[i].size = at, int(b.read(4))
			if at >= d.config.FrameLen {
				return errDamaged
			}
		}
	}
	c.tns.count = [8]int{}
	if b.read(1) != 0 {
		if err := c.tns.read(b, short); err != nil {
			return err
		}
	}
	if b.read(1) != 0 {
		return fmt.Errorf("aac: %w: gain control", audio.ErrUnsupported)
	}
	if b.pos > b.end {
		return errDamaged
	}

	clear(c.spec[:])
	// The scale is such that the transform gives samples from -1 to 1.
	scale := tables.gain[156:]
	unit := float32(1) / 32768 / float32(d.config.FrameLen)
	if short {
		unit *= 8
	}
	windows := c.spec[:]
	size := d.config.FrameLen / 8
	for g := range c.groups {
		for i := range c.bands {
			book := c.books[g*c.bands+i]
			if book == bookZero || book > bookEscape {
				continue
			}
			lo, hi := int(c.offsets[i]), int(c.offsets[i+1])
			gain := scale[c.scales[g*c.bands+i]] * unit
			for w := range c.size[g] {
				if err := b.spectrum(windows[w*size+lo:w*size+hi], int(book), gain); err != nil {
					return err
				}
			}
		}
		windows = windows[c.size[g]*size:]
	}
	for _, p := range pulses[:count] {
		// These add to the values before they are raised to their power.
		band := 0
		for int(c.offsets[band+1]) <= p.at {
			band++
		}
		if band >= c.bands || c.books[band] == bookZero || c.books[band] > bookEscape {
			continue
		}
		gain := float64(scale[c.scales[band]] * unit)
		v := math.Round(math.Pow(math.Abs(float64(c.spec[p.at]))/gain, 0.75)) + float64(p.size)
		c.spec[p.at] = float32(math.Copysign(math.Pow(v, 4./3)*gain, positiveUp(c.spec[p.at])))
	}
	return nil
}

// positiveUp returns the sign for a pulse: zeros count as negative.
func positiveUp(v float32) float64 {
	if v > 0 {
		return 1
	}
	return -1
}

func (t *tns) read(b *bits, short bool) error {
	windows, countBits, lengthBits, orderBits, most := 1, uint(2), uint(6), uint(5), 12
	if short {
		windows, countBits, lengthBits, orderBits, most = 8, 1, 4, 3, 7
	}
	for w := range windows {
		t.count[w] = int(b.read(countBits))
		if t.count[w] == 0 {
			continue
		}
		size := b.read(1) + 3
		for i := range t.count[w] {
			f := &t.filters[w][i]
			f.length, f.order = int(b.read(lengthBits)), int(b.read(orderBits))
			if f.order > most {
				return errDamaged
			}
			if f.order == 0 {
				continue
			}
			f.down = b.read(1) != 0
			n := size - b.read(1)
			// From the reflection coefficients to those of the filter.
			var a [13]float32
			for m := 1; m <= f.order; m++ {
				q := int(int32(b.read(n)<<(32-n)) >> (32 - n))
				r := tnsCoefs[size-3][q+8]
				p := a
				for j := 1; j < m; j++ {
					a[j] = p[j] + float32(r*p[m-j])
				}
				a[m] = r
			}
			copy(f.coefs[:], a[1:])
		}
	}
	return nil
}

// tnsCoefs has the values of codes from -8 to 7, for three and four bits.
var tnsCoefs = func() (t [2][16]float32) {
	for i := range t {
		for j := range t[i] {
			half := float64(int(4) << i)
			if j >= 8 {
				t[i][j] = float32(math.Sin(float64(j-8) * math.Pi / 2 / (half - 0.5)))
			} else {
				t[i][j] = float32(math.Sin(float64(j-8) * math.Pi / 2 / (half + 0.5)))
			}
		}
	}
	return
}()

// filter undoes the prediction along the spectrum that shapes noise in time.
func (c *channel) filter(limits *bands, size int) {
	windows, most := 1, limits.tnsLong
	if c.sequence == eightShort {
		windows, most = 8, limits.tnsShort
	}
	most = min(most, c.bands)
	for w := range windows {
		spec := c.spec[w*size:]
		top := len(c.offsets) - 1
		for i := range c.tns.count[w] {
			f := &c.tns.filters[w][i]
			bottom := max(top-f.length, 0)
			lo, hi := int(c.offsets[min(bottom, most)]), int(c.offsets[min(top, most)])
			top = bottom
			if f.order == 0 || lo >= hi {
				continue
			}
			unpredict(spec[lo:hi], f)
		}
	}
}

func unpredict(x []float32, f *tnsFilter) {
	var last [16]float32 // the latest one first
	coefs := f.coefs[:f.order&15]
	for i := range x {
		at := i
		if f.down {
			at = len(x) - 1 - i
		}
		v := x[at]
		for j, a := range coefs {
			v -= float32(a * last[j])
		}
		copy(last[1:], last[:len(coefs)])
		last[0] = v
		x[at] = v
	}
}

// stereo undoes the tools for two channels.
func (d *Decoder) stereo(mask uint) {
	l, r := &d.ch[0], &d.ch[1]
	var both *[120]bool
	if mask != 0 {
		both = &d.ms
	}
	d.fillNoise(l, r, both)
	d.fillNoise(r, nil, nil)
	size := d.config.FrameLen / 8
	window := 0
	for g := range l.groups {
		for i := range l.bands {
			at := g*l.bands + i
			lo, hi := int(l.offsets[i]), int(l.offsets[i+1])
			ms := mask != 0 && d.ms[at]
			switch book := r.books[at]; {
			case book >= bookIntensity:
				gain := tables.gain[256-int(r.scales[at])]
				if (book == bookIntensity) != (ms && mask == 1) {
					gain = -gain
				}
				for w := window; w < window+l.size[g]; w++ {
					src, dst := l.spec[w*size+lo:w*size+hi], r.spec[w*size+lo:w*size+hi]
					for j, v := range src {
						dst[j] = v * gain
					}
				}
			case ms && book != bookNoise && l.books[at] < bookNoise:
				for w := window; w < window+l.size[g]; w++ {
					midSide(l.spec[w*size+lo:w*size+hi], r.spec[w*size+lo:w*size+hi])
				}
			}
		}
		window += l.size[g]
	}
}

// fillNoise puts noise into the bands of c that have only its power. Where both has
// them marked, r gets the same noise if it has some there too.
func (d *Decoder) fillNoise(c, r *channel, both *[120]bool) {
	size := d.config.FrameLen / 8
	unit := float64(1) / 32768 / float64(d.config.FrameLen)
	if c.sequence == eightShort {
		unit *= 8
	}
	window := 0
	for g := range c.groups {
		for i := range c.bands {
			at := g*c.bands + i
			if c.books[at] != bookNoise {
				continue
			}
			lo, hi := int(c.offsets[i]), int(c.offsets[i+1])
			for w := window; w < window+c.size[g]; w++ {
				dst := c.spec[w*size+lo : w*size+hi]
				var sum float32
				for j := range dst {
					d.noise = d.noise*1664525 + 1013904223
					v := float32(int32(d.noise)>>8) / (1 << 23)
					dst[j] = v
					sum += float32(v * v)
				}
				scale := func(c *channel) float32 {
					return float32(math.Exp2(float64(c.scales[at])/4) * unit / math.Sqrt(float64(sum)))
				}
				if r != nil && both != nil && both[at] && r.books[at] == bookNoise {
					other, s := r.spec[w*size+lo:w*size+hi], scale(r)
					for j, v := range dst {
						other[j] = v * s
					}
				}
				s := scale(c)
				for j := range dst {
					dst[j] *= s
				}
			}
			if r != nil && both != nil && both[at] && r.books[at] == bookNoise {
				r.books[at] = bookEscape + 1 // done
			}
		}
		window += c.size[g]
	}
}

func midSideGo(l, r []float32) {
	r = r[:len(l)]
	for i, m := range l {
		l[i], r[i] = m+r[i], m-r[i]
	}
}
