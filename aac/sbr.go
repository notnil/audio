package aac

import (
	"math"
	"sync"
	"unsafe"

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
	limits  []int     // the bands that the limiter handles together
	reset   bool
	present bool // this packet has data
	coupled bool
	ch      [2]replica
}

// replica is the state of a channel.
type replica struct {
	course

	recent [288]float32 // of the core
	voices [1152]float32

	low     [lowSlots]lowSlot
	overlap [ahead]slot // what envelopes gave for this packet in the last one
	reach   int         // how many of them
	first   int         // the subband where the high frequencies started in the last packet

	pastGain  [4][maxReplica]float32 // of the last slots
	pastNoise [4][maxReplica]float32

	energy [maxEnvelopes][maxReplica]float32
	floors [2][maxNoise]float32
}

// course is the part of the state that depends on all packets before, and not only on the last two.
// It does not depend on the sound of the core.
type course struct {
	sbrChannel

	chirp   [maxNoise]float32
	tone    [64]bool // subbands with a sine at the end of the last packet
	sudden0 bool     // the last packet ended with a sudden sound
	noiseAt int
	phase   int
}

// sbrWork is memory for one channel.
type sbrWork struct {
	core  [288 + 1024]float32
	voice [1152 + 128*maxSlots]float32

	sums        [8][32]float32
	coefs       [4][64]float32
	gain, noise [maxReplica]float32

	x [2][highSlots]slot

	// A little more than 512 and 1024, so that values do not come at the same places of memory pages,
	// which would slow processors down.
	a, b, c, d, rows [8*64 + 24]float32
	rows2, tmp       [8*128 + 24]float32
}

var bankPlans = sync.OnceValue(func() [2]*dct.Eight { return [2]*dct.Eight{dct.NewEight(32), dct.NewEight(64)} })

// wideTwiddles are those of the analysis, eight copies of each.
var wideTwiddles = func() (t [2][256]float32) {
	for i := range t {
		for k := range t[i] {
			t[i][k] = twiddles[0][i][k/8]
		}
	}
	return
}()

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
		r.limits = r.bands.limits(h.limiterBands)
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
		r.ch[i].readSines(b, r.bands)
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
	r, x, y := w.a[:512], w.b[:256], w.c[:256]
	for l := 0; l < slots; l += 8 {
		n := min(slots-l, 8)
		clear(w.rows[64*n:])
		for i := range n {
			windowIn((*[64]float32)(w.rows[64*i:]), (*[320]float32)(w.core[32*(l+i):]), &sbrBooks.windowIn)
		}
		dct.Columns(r, w.rows[:512], 64)
		foldIn(x, y, r)
		bankPlans()[0].Transform(w.d[:256], x, w.tmp[:])
		bankPlans()[0].Transform(x, y, w.tmp[:])
		turnIn(w.a[:256], w.a[256:512], w.d[:256], x, &wideTwiddles)
		// With less than eight slots, this fills some behind the last one that nothing reads.
		low := c.low[history+l:][:8]
		dct.Rows(unsafe.Slice(&low[0][0][0], 8*64), w.a[:512], 64)
		if kx < 32 {
			for i := range low {
				clear(low[i][0][kx:])
				clear(low[i][1][kx:])
			}
		}
	}
}

var twiddles = bankTwiddles()

// synthesize turns subbands into samples, 64 or 32 for each slot.
func (c *replica) synthesize(out []float32, x []slot, w *sbrWork) {
	n := len(out) / len(x)
	plan, window := bankPlans()[n/32-1], sbrBooks.window[:]
	keep := 18 * n
	copy(w.voice[:keep], c.voices[:])
	if n == 32 {
		window = sbrBooks.windowOut[:]
		// Turn the subbands to where the other filterbank has them.
		t := &twiddles[1]
		for l := range x {
			re, im := x[l][0][:n], x[l][1][:n]
			for k := range re {
				re[k], im[k] = float32(re[k]*t[0][k])-float32(im[k]*t[1][k]), float32(re[k]*t[1][k])+float32(im[k]*t[0][k])
			}
		}
	}
	for l := 0; l < len(x); l += 8 {
		m := min(len(x)-l, 8)
		from := x[l:]
		if m < 8 {
			from = make([]slot, 8)
			copy(from, x[l:])
		}
		flat := unsafe.Slice(&from[0][0][0], 8*128)
		dct.Columns(w.a[:8*n], flat, 128)
		dct.Columns(w.b[:8*n], flat[64:], 128)
		plan.Transform(w.c[:8*n], w.a[:8*n], w.tmp[:])
		plan.TransformSine(w.d[:8*n], w.b[:8*n], w.tmp[:])
		foldOut(w.rows2[:16*n], w.c[:8*n], w.d[:8*n])
		dct.Rows(w.voice[keep+2*n*l:], w.rows2[:16*n], 2*n)
		for i := range m {
			windowOut(out[(l+i)*n:][:n], w.voice[2*n*(l+i):][:20*n], window)
		}
	}
	copy(c.voices[:keep], w.voice[2*n*len(x):])
}

func windowInGo(u *[64]float32, x, w *[320]float32) {
	for m := range u {
		u[m] = float32(x[m]*w[m]) + float32(x[64+m]*w[64+m]) + float32(x[128+m]*w[128+m]) + float32(x[192+m]*w[192+m]) + float32(x[256+m]*w[256+m])
	}
}

// foldIn makes the inputs of two transforms: x is for cosines, and y backward for sines.
func foldInGo(x, y, r []float32) {
	for n := range 32 {
		for j := range 8 {
			a, b := r[8*(63-n)+j], r[8*n+j]
			x[8*n+j] = a - b
			y[8*(31-n)+j] = a + b
		}
	}
}

// turnIn multiplies c + i·s by constants, where every second one of s has the wrong sign.
func turnInGo(re, im, c, s []float32, t *[2][256]float32) {
	for k := range 32 {
		t0, t1 := t[0][8*k], t[1][8*k]
		if k&1 != 0 {
			for j := 8 * k; j < 8*k+8; j++ {
				re[j] = float32(c[j]*t0) + float32(s[j]*t1)
				im[j] = float32(c[j]*t1) - float32(s[j]*t0)
			}
		} else {
			for j := 8 * k; j < 8*k+8; j++ {
				re[j] = float32(c[j]*t0) - float32(s[j]*t1)
				im[j] = float32(c[j]*t1) + float32(s[j]*t0)
			}
		}
	}
}

func foldOutGo(v, c, s []float32) {
	n := len(c)
	for i := 0; i < n; i += 16 {
		for j := i; j < i+8; j++ {
			back := 2*n - 8 - i + j - i
			v[j], v[back] = s[j]-c[j], c[j]+s[j]
			// The sign of these is turned.
			v[j+8], v[back-8] = -s[j+8]-c[j+8], c[j+8]-s[j+8]
		}
	}
}

// windowOut adds up ten parts of the last voices.
func windowOutGo(dst, v, w []float32) {
	n := len(dst)
	for k, x := range v[18*n:][:n] {
		dst[k] = x * w[k]
	}
	for t := 1; t < 10; t++ {
		x, w := v[2*n*(9-t)+t&1*n:][:n], w[t*n:][:n]
		for k := range dst {
			dst[k] += float32(x[k] * w[k])
		}
	}
}

// chirps chooses how much the tones of each band of the noise floor are flattened.
func (c *course) chirps(n int) {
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
func (c *replica) generate(high []slot, b *sbrBands, slots int, w *sbrWork) {
	// A predictor of the second order for each low subband.
	var alpha [2][2][32]float32
	var used [32]bool
	for k := b.first; k < b.first+b.count; k++ {
		if p := b.from[k]; p >= 0 {
			used[p] = true
		}
	}
	sums := &w.sums
	correlate(sums, c.low[:slots+ahead+2])
	for p := range used {
		if !used[p] {
			continue
		}
		r01, i01, r02, i02, r12, i12, r11, r22 := sums[0][p], sums[1][p], sums[2][p], sums[3][p], sums[4][p], sums[5][p], sums[6][p], sums[7][p]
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

	from, to := 2*c.borders[0], 2*c.borders[c.envelopes]
	coefs := &w.coefs
	k := b.first
	for _, p := range b.patches {
		for i := range p.count {
			bw := c.chirp[b.noiseOf[k+i]]
			coefs[0][k+i], coefs[1][k+i] = alpha[0][0][p.from+i]*bw, alpha[0][1][p.from+i]*bw
			coefs[2][k+i], coefs[3][k+i] = alpha[1][0][p.from+i]*bw*bw, alpha[1][1][p.from+i]*bw*bw
		}
		k += p.count
	}
	for l := from; l < to; l++ {
		low := (*[3]lowSlot)(c.low[l:])
		at := b.first
		for _, p := range b.patches {
			predict(&high[l], low, coefs, at, p.from, p.count)
			at += p.count
		}
		clear(high[l][0][at:])
		clear(high[l][1][at:])
	}
}

// correlate adds up the products of subbands with themselves up to two slots before.
func correlateGo(sums *[8][32]float32, low []lowSlot) {
	*sums = [8][32]float32{}
	for l := 2; l < len(low); l++ {
		for p := range 32 {
			x0, y0 := low[l][0][p], low[l][1][p]
			x1, y1 := low[l-1][0][p], low[l-1][1][p]
			x2, y2 := low[l-2][0][p], low[l-2][1][p]
			sums[0][p] += float32(x0*x1) + float32(y0*y1)
			sums[1][p] += float32(y0*x1) - float32(x0*y1)
			sums[2][p] += float32(x0*x2) + float32(y0*y2)
			sums[3][p] += float32(y0*x2) - float32(x0*y2)
			sums[4][p] += float32(x1*x2) + float32(y1*y2)
			sums[5][p] += float32(y1*x2) - float32(x1*y2)
			sums[6][p] += float32(x1*x1) + float32(y1*y1)
			sums[7][p] += float32(x2*x2) + float32(y2*y2)
		}
	}
}

// predict takes from the last one of three slots what the others tell of it, for n subbands from
// k on that are made of those after p. It may change some more behind them.
func predictGo(dst *slot, x *[3]lowSlot, c *[4][64]float32, k, p, n int) {
	for ; n > 0; k, p, n = k+1, p+1, n-1 {
		ar, ai, br, bi := c[0][k], c[1][k], c[2][k], c[3][k]
		x0, y0, x1, y1, x2, y2 := x[2][0][p], x[2][1][p], x[1][0][p], x[1][1][p], x[0][0][p], x[0][1][p]
		dst[0][k] = x0 + float32(ar*x1) - float32(ai*y1) + float32(br*x2) - float32(bi*y2)
		dst[1][k] = y0 + float32(ar*y1) + float32(ai*x1) + float32(br*y2) + float32(bi*x2)
	}
}

// addPowersGo adds the powers of subbands to sums.
func addPowersGo(sums *[maxReplica]float32, re, im []float32, from int) {
	im = im[:len(re)]
	for m := from; m < len(re); m++ {
		sums[m] += float32(re[m]*re[m]) + float32(im[m]*im[m])
	}
}

// shape multiplies subbands by g and adds q times noise.
func shapeGo(re, im []float32, g, q *[maxReplica]float32, noise *[2][512 + maxReplica]float32, at, from int) {
	im = im[:len(re)]
	x, y := noise[0][at:][:len(re)], noise[1][at:][:len(re)]
	for m := from; m < len(re); m++ {
		re[m] = float32(re[m]*g[m]) + float32(q[m]*x[m])
		im[m] = float32(im[m]*g[m]) + float32(q[m]*y[m])
	}
}

// adjust gives the high subbands the energies of the envelopes and adds noise and sines.
func (c *replica) adjust(high []slot, h *sbrHeader, b *sbrBands, limits []int, reset bool, w *sbrWork) {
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

		tone = c.tones(b, e)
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
			re, im := high[l][0][kx:kx+n], high[l][1][kx:kx+n]
			addPowers(&now, re, im)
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
		for i := range len(limits) - 1 {
			lo, hi := limits[i]-kx, limits[i+1]-kx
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
		// There is no noise where there are sines.
		var clean [maxReplica]float32
		if !quiet {
			for m, v := range floorOf {
				if sine[m] == 0 {
					clean[m] = v
				}
			}
		}
		for l := from; l < to; l++ {
			g, q := &gain, &clean
			if smooth && !quiet {
				g, q = &w.gain, &w.noise
				taps := [5]float32{0.33333333333333, 0.30150283239582, 0.21816949906249, 0.11516383427084, 0.03183050093751}
				for m := range n {
					g[m], q[m] = gain[m]*taps[0], floorOf[m]*taps[0]
				}
				for i := range c.pastGain {
					for m := range n {
						g[m] += float32(c.pastGain[i][m] * taps[i+1])
						q[m] += float32(c.pastNoise[i][m] * taps[i+1])
					}
				}
				for m := range n {
					if sine[m] != 0 {
						q[m] = 0
					}
				}
			}
			if smooth {
				copy(c.pastGain[1:], c.pastGain[:3])
				copy(c.pastNoise[1:], c.pastNoise[:3])
				c.pastGain[0], c.pastNoise[0] = gain, floorOf
			}
			re, im := high[l][0][kx:kx+n], high[l][1][kx:kx+n]
			shape(re, im, g, q, &sbrBooks.noiseWave, (c.noiseAt+1)&511)
			for i, on := range c.sines[:len(b.fine)-1] {
				if !on {
					continue
				}
				m := (b.fine[i]+b.fine[i+1])/2 - kx
				if sine[m] == 0 {
					continue
				}
				switch s := sine[m]; c.phase {
				case 0:
					re[m] += s
				case 2:
					re[m] -= s
				default:
					if (kx+m)&1 != c.phase>>1 {
						s = -s
					}
					im[m] += s
				}
			}
			c.noiseAt = (c.noiseAt + n) & 511
			c.phase = (c.phase + 1) & 3
		}
	}
	c.tone = tone
	c.sudden0 = sudden == c.envelopes
}

// pass goes on to the next packet without making any sound.
func (c *course) pass(b *sbrBands, reset bool) {
	c.chirps(len(b.noise) - 1)
	if reset {
		c.noiseAt = 0
	}
	slots := 2 * (c.borders[c.envelopes] - c.borders[0])
	c.noiseAt = (c.noiseAt + slots*b.count) & 511
	c.phase = (c.phase + slots) & 3
	c.sudden0 = c.sudden() == c.envelopes
	c.tone = c.tones(b, c.envelopes-1)
	c.keep()
}

// tones returns where the sines of an envelope are: in the middle of fine bands.
func (c *course) tones(b *sbrBands, e int) (tone [64]bool) {
	sudden := c.sudden()
	for i, on := range c.sines[:len(b.fine)-1] {
		if on {
			k := (b.fine[i] + b.fine[i+1]) / 2
			tone[k] = e >= sudden || c.tone[k]
		}
	}
	return tone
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
	x := w.x[0][:slots+ahead]
	reach := 0
	if r.present {
		c.chirps(len(r.bands.noise) - 1)
		c.generate(x, r.bands, slots, w)
		c.adjust(x, &r.header, r.bands, r.limits, r.reset, w)
		reach = max(2*c.borders[c.envelopes]-slots, 0)
	}
	var overlap [ahead]slot
	copy(overlap[:reach], x[slots:])
	for l := range x {
		low := &c.low[l+2]
		first := kx
		if l < c.reach { // these belong to the last packet
			x[l] = c.overlap[l]
			first = c.first
		} else if n == 0 || l < 2*c.borders[0] || l >= 2*c.borders[c.envelopes] {
			clear(x[l][0][kx:])
			clear(x[l][1][kx:])
		}
		copy(x[l][0][:first], low[0][:])
		copy(x[l][1][:first], low[1][:])
	}
	copy(c.overlap[:reach], overlap[:])
	c.reach, c.first = reach, kx
	if r.present {
		c.keep()
	}
	return x
}
