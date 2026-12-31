package aac

import (
	"math"
	"sync"

	"github.com/notnil/audio/internal/dct"
)

// Units of time are slots of the filterbank. A packet has 32 (or 30) of them.
const (
	maxSlots  = 32
	ahead     = 6 // slots that envelopes can reach into the next packet
	history   = 8 // slots of the packet before that the high frequencies are made of too
	lowSlots  = maxSlots + history
	highSlots = maxSlots + ahead
)

// slot has the values of the subbands, real and imaginary parts.
type (
	slot    [2][64]float32
	lowSlot [2][32]float32
)

// replicator makes the high frequencies of an element with one or two channels.
type replicator struct {
	header  sbrHeader
	bands   *sbrBands // nil until there is a header
	reset   bool
	present bool // this packet has data
	coupled bool
	ch      [2]replica
}

// replica is the state of a channel.
type replica struct {
	sbrChannel

	recent [288]float32 // of the core
	voices [1152]float32

	low     [lowSlots]lowSlot
	overlap [ahead]slot // what envelopes gave for this packet in the last one
	reach   int         // how many of them
	first   int         // the subband where the high frequencies started in the last packet
	count   int

	chirp     [maxNoise]float32
	pastGain  [4][maxReplica]float32 // of the last slots
	pastNoise [4][maxReplica]float32
	tone      [64]bool // subbands with a sine at the end of the last packet
	sudden0   bool     // the last packet ended with a sudden sound
	noiseAt   int
	phase     int

	energy [maxEnvelopes][maxReplica]float32
	floors [2][maxNoise]float32
}

// sbrWork is memory for one channel.
type sbrWork struct {
	core  [288 + 1024]float32
	voice [1152 + 128*maxSlots]float32
	high  [highSlots]slot
	x     [2][highSlots]slot
	a, b  [64]float32
	c, s  [64]float32
	tmp   [128]float32
}

var bankPlans = sync.OnceValue(func() [2]*dct.Plan { return [2]*dct.Plan{dct.New(32), dct.New(64)} })

// twiddles for the subbands of the analysis and of the synthesis with half the rate.
var bankTwiddles = sync.OnceValue(func() (t [2][2][32]float32) {
	for k := range 32 {
		im, re := math.Sincos(-math.Pi * 0.75 * (float64(k) + 0.5) / 32)
		t[0][0][k], t[0][1][k] = float32(2*re), float32(2*im)
		im, re = math.Sincos(-math.Pi * (float64(k) + 0.5) / 128)
		t[1][0][k], t[1][1][k] = float32(re), float32(im)
	}
	return
})

// off stops the high frequencies until the next header.
func (r *replicator) off() { r.bands, r.present = nil, false }

// read reads the data for an element. Anything wrong with it turns the high frequencies off.
func (r *replicator) read(b *bits, end, channels, slots, rate int, crc bool, ps func(b *bits, end int)) {
	if crc {
		b.read(10)
	}
	if b.flag() {
		h := b.sbrHeader()
		if r.bands == nil || h.frequencies != r.header.frequencies {
			bands, err := newBands(h.frequencies, rate)
			if err != nil {
				r.off()
				return
			}
			r.bands, r.reset = bands, true
		}
		r.header = h
		r.bands.limit(h.limiterBands)
	}
	if r.bands == nil {
		return
	}
	if err := r.data(b, end, channels, slots, ps); err != nil || b.pos > end {
		r.off()
		return
	}
	r.present = true
}

func (r *replicator) data(b *bits, end, channels, slots int, ps func(b *bits, end int)) error {
	c0, c1 := &r.ch[0].sbrChannel, &r.ch[1].sbrChannel
	if b.flag() {
		b.read(uint(4 * channels))
	}
	r.coupled = channels == 2 && b.flag()
	if err := c0.grid(b, r.header.coarse, slots); err != nil {
		return err
	}
	if channels == 2 {
		if r.coupled {
			c1.class, c1.envelopes, c1.borders, c1.fine = c0.class, c0.envelopes, c0.borders, c0.fine
			c1.pointer, c1.noises, c1.middle, c1.coarse = c0.pointer, c0.noises, c0.middle, c0.coarse
		} else if err := c1.grid(b, r.header.coarse, slots); err != nil {
			return err
		}
	}
	for i := range channels {
		r.ch[i].directions(b)
	}
	c0.filters(b, r.bands)
	if r.coupled {
		c1.filter = c0.filter
	} else if channels == 2 {
		c1.filters(b, r.bands)
	}
	if r.coupled {
		for i := range 2 {
			if err := r.ch[i].envelope(b, r.bands, i == 1); err != nil {
				return err
			}
			if err := r.ch[i].floor(b, r.bands, i == 1); err != nil {
				return err
			}
		}
	} else {
		for i := range channels {
			if err := r.ch[i].envelope(b, r.bands, false); err != nil {
				return err
			}
		}
		for i := range channels {
			if err := r.ch[i].floor(b, r.bands, false); err != nil {
				return err
			}
		}
	}
	for i := range channels {
		r.ch[i].tones(b, r.bands)
	}
	if b.flag() {
		n := int(b.read(4))
		if n == 15 {
			n += int(b.read(8))
		}
		stop := b.pos + 8*n
		if stop > end {
			return errSBR
		}
		for stop-b.pos >= 8 {
			if b.read(2) != 2 || ps == nil {
				break // nothing else is defined
			}
			ps(b, stop)
			ps = nil
		}
		b.pos = stop
	}
	r.dequantize(channels)
	return nil
}

// dequantize computes the energies and the noise relative to them.
func (r *replicator) dequantize(channels int) {
	const unit = 64. / (1 << 30)
	exp := func(v float64) float32 { return float32(math.Exp2(v)) }
	if r.coupled {
		a, b := &r.ch[0], &r.ch[1]
		step, center := 0.5, 24.
		if a.coarse {
			step, center = 1, 12
		}
		for e := range a.envelopes {
			for k := range r.bandsOf(&a.sbrChannel, e) {
				sum := math.Exp2(float64(a.energies[e+1][k])*step+1) * unit
				side := math.Exp2((center - float64(b.energies[e+1][k])) * step)
				a.energy[e][k], b.energy[e][k] = float32(sum/(1+side)), float32(sum*side/(1+side))
			}
		}
		for i := range a.noises {
			for k := range len(r.bands.noise) - 1 {
				sum := math.Exp2(7 - float64(a.noise[i+1][k]))
				side := math.Exp2(12 - float64(b.noise[i+1][k]))
				a.floors[i][k], b.floors[i][k] = float32(sum/(1+side)), float32(sum*side/(1+side))
			}
		}
		return
	}
	for i := range channels {
		c := &r.ch[i]
		step := 0.5
		if c.coarse {
			step = 1
		}
		for e := range c.envelopes {
			for k := range r.bandsOf(&c.sbrChannel, e) {
				c.energy[e][k] = exp(float64(c.energies[e+1][k])*step) * unit
			}
		}
		for i := range c.noises {
			for k := range len(r.bands.noise) - 1 {
				c.floors[i][k] = exp(6 - float64(c.noise[i+1][k]))
			}
		}
	}
}

// bandsOf returns the number of bands of an envelope.
func (r *replicator) bandsOf(c *sbrChannel, e int) int {
	if c.fine[e] {
		return len(r.bands.fine) - 1
	}
	return len(r.bands.rough) - 1
}

// analyze splits the samples of the core into subbands, of which those from kx on are not used.
func (c *replica) analyze(core []float32, kx int, w *sbrWork) {
	slots := len(core) / 32
	copy(w.core[:], c.recent[:])
	copy(w.core[288:], core)
	copy(c.recent[:], w.core[32*slots:])
	copy(c.low[:history], c.low[slots:slots+history])
	window := &sbrBooks.window
	plan, t := bankPlans()[0], &twiddles[0]
	a, b := w.a[:32], w.b[:32]
	for l := range slots {
		x := w.core[32*l:][:320] // the latest one last
		var u [64]float32
		for j := range 5 {
			for n := range 64 {
				u[n] += float32(x[319-n-64*j] * window[2*(n+64*j)])
			}
		}
		for n := range 32 {
			a[n] = u[n] - u[63-n]
			b[31-n] = u[n] + u[63-n]
		}
		plan.Transform(w.c[:32], a, w.tmp[:])
		plan.Transform(w.s[:32], b, w.tmp[:])
		dst := &c.low[history+l]
		for k := range 32 {
			if k >= kx {
				dst[0][k], dst[1][k] = 0, 0
				continue
			}
			re, im := w.c[k], w.s[k]
			if k&1 != 0 {
				im = -im
			}
			dst[0][k] = float32(re*t[0][k]) - float32(im*t[1][k])
			dst[1][k] = float32(re*t[1][k]) + float32(im*t[0][k])
		}
	}
}

var twiddles = bankTwiddles()

// synthesize turns subbands into samples, 64 or 32 for each slot.
func (c *replica) synthesize(out []float32, x []slot, w *sbrWork) {
	n := len(out) / len(x)
	plan, window, t := bankPlans()[n/32-1], &sbrBooks.window, &twiddles[1]
	step := 64 / n
	keep := 18 * n
	copy(w.voice[2*n*len(x):], c.voices[:keep])
	scale := float32(1) / 64
	for l := range x {
		re, im := x[l][0][:n], x[l][1][:n]
		if n == 32 {
			for k := range 32 {
				w.a[k] = float32(re[k]*t[0][k]) - float32(im[k]*t[1][k])
				w.b[31-k] = float32(re[k]*t[1][k]) + float32(im[k]*t[0][k])
			}
			re = w.a[:n]
		} else {
			for k := range im {
				w.b[n-1-k] = im[k]
			}
		}
		plan.Transform(w.c[:n], re, w.tmp[:])
		plan.Transform(w.s[:n], w.b[:n], w.tmp[:])
		v := w.voice[2*n*(len(x)-1-l):][:20*n]
		for k := range n {
			a, b := w.c[k]*scale, w.s[k]*scale
			if k&1 != 0 {
				b = -b
			}
			v[k], v[2*n-1-k] = b-a, a+b
		}
		dst := out[l*n:][:n]
		clear(dst)
		for j := range 5 {
			for k := range dst {
				dst[k] += float32(v[4*n*j+k]*window[step*(2*n*j+k)]) + float32(v[4*n*j+3*n+k]*window[step*(2*n*j+n+k)])
			}
		}
	}
	copy(c.voices[:keep], w.voice[:keep])
}

// chirps chooses how much the tones of each band of the noise floor are flattened.
func (c *replica) chirps(n int) {
	for i := range n {
		now, before := c.filter[i], c.lastFilter[i]
		v := [4]float32{0, 0.75, 0.9, 0.98}[now]
		if now+before == 1 {
			v = 0.6
		}
		if old := c.chirp[i]; v < old {
			v = float32(0.75*v) + float32(0.25*old)
		} else {
			v = float32(0.90625*v) + float32(0.09375*old)
		}
		if v < 0.015625 {
			v = 0
		}
		c.chirp[i] = v
	}
}

// generate copies low subbands to high ones.
func (c *replica) generate(b *sbrBands, slots int, w *sbrWork) {
	// A predictor of the second order for each low subband.
	var alpha [2][2][32]float32
	var used [32]bool
	for k := b.first; k < b.first+b.count; k++ {
		if p := b.from[k]; p >= 0 {
			used[p] = true
		}
	}
	for p := range used {
		if !used[p] {
			continue
		}
		var r01, i01, r02, i02, r12, i12, r11, r22 float32
		for l := 2; l < slots+ahead+2; l++ {
			x0, y0 := c.low[l][0][p], c.low[l][1][p]
			x1, y1 := c.low[l-1][0][p], c.low[l-1][1][p]
			x2, y2 := c.low[l-2][0][p], c.low[l-2][1][p]
			r01 += float32(x0*x1) + float32(y0*y1)
			i01 += float32(y0*x1) - float32(x0*y1)
			r02 += float32(x0*x2) + float32(y0*y2)
			i02 += float32(y0*x2) - float32(x0*y2)
			r12 += float32(x1*x2) + float32(y1*y2)
			i12 += float32(y1*x2) - float32(x1*y2)
			r11 += float32(x1*x1) + float32(y1*y1)
			r22 += float32(x2*x2) + float32(y2*y2)
		}
		var ar, ai, br, bi float32
		if d := float32(r22*r11) - float32((float32(r12*r12)+float32(i12*i12))/(1+1e-6)); d != 0 {
			br = (float32(r01*r12) - float32(i01*i12) - float32(r02*r11)) / d
			bi = (float32(r01*i12) + float32(i01*r12) - float32(i02*r11)) / d
		}
		if r11 != 0 {
			ar = -(r01 + float32(br*r12) + float32(bi*i12)) / r11
			ai = -(i01 + float32(bi*r12) - float32(br*i12)) / r11
		}
		if !(float32(ar*ar)+float32(ai*ai) < 16 && float32(br*br)+float32(bi*bi) < 16) {
			ar, ai, br, bi = 0, 0, 0, 0
		}
		alpha[0][0][p], alpha[0][1][p], alpha[1][0][p], alpha[1][1][p] = ar, ai, br, bi
	}

	for k := b.first; k < b.first+b.count; k++ {
		p := b.from[k]
		if p < 0 {
			for l := 2 * c.borders[0]; l < 2*c.borders[c.envelopes]; l++ {
				w.high[l][0][k], w.high[l][1][k] = 0, 0
			}
			continue
		}
		bw := c.chirp[b.noiseOf[k]]
		ar, ai := alpha[0][0][p]*bw, alpha[0][1][p]*bw
		br, bi := alpha[1][0][p]*bw*bw, alpha[1][1][p]*bw*bw
		for l := 2 * c.borders[0]; l < 2*c.borders[c.envelopes]; l++ {
			x1, y1 := c.low[l+1][0][p], c.low[l+1][1][p]
			x2, y2 := c.low[l][0][p], c.low[l][1][p]
			w.high[l][0][k] = c.low[l+2][0][p] + float32(ar*x1) - float32(ai*y1) + float32(br*x2) - float32(bi*y2)
			w.high[l][1][k] = c.low[l+2][1][p] + float32(ar*y1) + float32(ai*x1) + float32(br*y2) + float32(bi*x2)
		}
	}
}

// adjust gives the high subbands the energies of the envelopes and adds noise and sines.
func (c *replica) adjust(h *sbrHeader, b *sbrBands, reset bool, w *sbrWork) {
	const tiny = 1. / (1 << 30)
	n, kx := b.count, b.first
	sudden, sudden0 := c.sudden(), -1
	if c.sudden0 {
		sudden0 = 0
	}
	if reset {
		c.noiseAt = 0
	}
	smooth := h.smooth
	limit := [4]float32{0.50119, 1, 1.99526, 1e10}[h.limiterGains]
	var tone [64]bool
	for e := range c.envelopes {
		from, to := 2*c.borders[e], 2*c.borders[e+1]
		borders, bandOf := b.rough, &b.roughOf
		if c.fine[e] {
			borders, bandOf = b.fine, &b.fineOf
		}
		floor := &c.floors[0]
		if e >= c.middle {
			floor = &c.floors[1]
		}

		// Sines are in the middle of a fine band.
		tone = [64]bool{}
		for i, on := range c.sines[:len(b.fine)-1] {
			if on {
				k := (b.fine[i] + b.fine[i+1]) / 2
				tone[k] = e >= sudden || c.tone[k]
			}
		}

		var energy, now, noise [maxReplica]float32
		var toned [maxReplica]bool
		for i := range len(borders) - 1 {
			any := false
			for k := borders[i]; k < borders[i+1]; k++ {
				any = any || tone[k]
			}
			for k := borders[i]; k < borders[i+1]; k++ {
				toned[k-kx] = any
			}
		}
		for m := range n {
			energy[m] = c.energy[e][bandOf[kx+m]]
			noise[m] = floor[b.noiseOf[kx+m]]
		}
		for l := from; l < to; l++ {
			re, im := w.high[l][0][kx:kx+n], w.high[l][1][kx:kx+n]
			for m := range re {
				now[m] += float32(re[m]*re[m]) + float32(im[m]*im[m])
			}
		}
		for m := range n {
			now[m] /= float32(to - from)
		}
		if !h.interpolate {
			for i := range len(borders) - 1 {
				band := now[borders[i]-kx : borders[i+1]-kx]
				var sum float32
				for _, v := range band {
					sum += v
				}
				for m := range band {
					band[m] = sum / float32(len(band))
				}
			}
		}

		quiet := e == sudden || e == sudden0        // no noise
		var gain, floorOf, sine [maxReplica]float32 // powers
		for m := range n {
			q := noise[m]
			part := energy[m] / (1 + q)
			floorOf[m] = part * q
			if tone[kx+m] {
				sine[m] = part
			}
			switch {
			case toned[m]:
				gain[m] = part * q / (tiny + now[m])
			case quiet:
				gain[m] = energy[m] / (tiny + now[m])
			default:
				gain[m] = part / (tiny + now[m])
			}
		}
		for i := range len(b.limits) - 1 {
			lo, hi := b.limits[i]-kx, b.limits[i+1]-kx
			var want, have float32
			for m := lo; m < hi; m++ {
				want += energy[m]
				have += now[m]
			}
			most := min(limit*(want+1e-21)/(have+1e-21), 1e10)
			var sum float32
			for m := lo; m < hi; m++ {
				if gain[m] > most {
					floorOf[m] *= most / gain[m]
					gain[m] = most
				}
				sum += float32(now[m] * gain[m])
				if sine[m] != 0 {
					sum += sine[m]
				} else if !quiet {
					sum += floorOf[m]
				}
			}
			boost := min((want+1e-21)/(sum+1e-21), 2.51188643)
			for m := lo; m < hi; m++ {
				gain[m] = sqrt32(gain[m] * boost)
				floorOf[m] = sqrt32(floorOf[m] * boost)
				sine[m] = sqrt32(sine[m] * boost)
			}
		}

		if e == 0 && reset {
			for i := range c.pastGain {
				c.pastGain[i], c.pastNoise[i] = gain, floorOf
			}
		}
		for l := from; l < to; l++ {
			g, q := gain, floorOf
			if smooth && !quiet {
				taps := [5]float32{0.33333333333333, 0.30150283239582, 0.21816949906249, 0.11516383427084, 0.03183050093751}
				for m := range n {
					g[m], q[m] = g[m]*taps[0], q[m]*taps[0]
				}
				for i := range c.pastGain {
					for m := range n {
						g[m] += float32(c.pastGain[i][m] * taps[i+1])
						q[m] += float32(c.pastNoise[i][m] * taps[i+1])
					}
				}
			}
			if smooth {
				copy(c.pastGain[1:], c.pastGain[:3])
				copy(c.pastNoise[1:], c.pastNoise[:3])
				c.pastGain[0], c.pastNoise[0] = gain, floorOf
			}
			re, im := w.high[l][0][kx:kx+n], w.high[l][1][kx:kx+n]
			for m := range re {
				re[m] *= g[m]
				im[m] *= g[m]
			}
			sineRe, sineIm := [4]float32{1, 0, -1, 0}[c.phase], [4]float32{0, 1, 0, -1}[c.phase]
			if kx&1 != 0 {
				sineIm = -sineIm
			}
			for m := range re {
				if s := sine[m]; s != 0 {
					re[m] += float32(s * sineRe)
					im[m] += float32(s * sineIm)
				} else if !quiet {
					v := &noiseValues[(c.noiseAt+m+1)&511]
					re[m] += float32(q[m] * v[0])
					im[m] += float32(q[m] * v[1])
				}
				sineIm = -sineIm
			}
			c.noiseAt = (c.noiseAt + n) & 511
			c.phase = (c.phase + 1) & 3
		}
	}
	c.tone = tone
	c.sudden0 = sudden == c.envelopes
}

func sqrt32(v float32) float32 { return float32(math.Sqrt(float64(v))) }

// process gives the subbands of a channel for a packet and some slots after it.
func (r *replicator) process(ch int, core []float32, w *sbrWork) []slot {
	c := &r.ch[ch]
	slots := len(core) / 32
	kx, n := 32, 0
	if r.present {
		kx, n = r.bands.first, r.bands.count
	}
	c.analyze(core, kx, w)
	x := w.x[ch][:slots+ahead]
	reach := 0
	if r.present {
		c.chirps(len(r.bands.noise) - 1)
		c.generate(r.bands, slots, w)
		c.adjust(&r.header, r.bands, r.reset, w)
		reach = max(2*c.borders[c.envelopes]-slots, 0)
	}
	for l := range x {
		low := &c.low[l+2]
		x[l] = slot{}
		if l < c.reach {
			copy(x[l][0][:c.first], low[0][:])
			copy(x[l][1][:c.first], low[1][:])
			copy(x[l][0][c.first:c.first+c.count], c.overlap[l][0][c.first:])
			copy(x[l][1][c.first:c.first+c.count], c.overlap[l][1][c.first:])
			continue
		}
		copy(x[l][0][:kx], low[0][:])
		copy(x[l][1][:kx], low[1][:])
		if n > 0 && l >= 2*c.borders[0] && l < 2*c.borders[c.envelopes] {
			copy(x[l][0][kx:kx+n], w.high[l][0][kx:])
			copy(x[l][1][kx:kx+n], w.high[l][1][kx:])
		}
	}
	for l := range reach {
		c.overlap[l] = w.high[slots+l]
	}
	c.reach, c.first, c.count = reach, kx, n
	if r.present {
		c.keep()
	}
	return x
}
