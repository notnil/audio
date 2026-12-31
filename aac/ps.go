package aac

import (
	"math"
	"sync"
)

const (
	maxParts  = 96 // subbands, after the lowest ones were split: 91, and room for vectors
	maxBands  = 34 // with parameters of their own
	psDelay   = 14
	psHistory = 6 // the filters that split subbands need as many slots on both sides
)

// parametric makes two channels from one (parametric stereo).
type parametric struct {
	on      bool
	present bool // this packet has data

	levelMode, likenessMode int
	levels, likenesses, ext bool // in use
	phases                  bool

	// Envelopes have the parameters at their end, in slots. The first ones here are those before.
	envelopes  int
	ends       [6]int
	level      [6][maxBands]int8
	likeness   [6][maxBands]int8
	phase      [6][maxBands]int8 // between the channels
	totalPhase [6][maxBands]int8

	fine34 bool // 34 bands instead of 20

	recent  [psHistory][2][5]float32 // low subbands of slots before
	delay   [psDelay][2][maxParts]float32
	passes  [3][5][2][maxParts]float32
	peak    [maxBands]float32
	power   [maxBands]float32
	excess  [maxBands]float32
	mix     [8][maxBands]float32 // the matrix at the end of the last packet, real and imaginary parts
	phased  [2][2][maxBands]int8 // phases of the last two envelopes
	turned  int                  // slots since the start, modulo 60
	turning bool                 // the matrix had phases at the end of the last envelope

	parts [2][maxSlots]part // subbands of both channels
}

// nearZero is added where silence would lead to numbers so small that processors are slow.
const nearZero = 1e-20

type part [2][maxParts]float32

// psLayout is for 20 or 34 bands.
type psLayout struct {
	parts, split int // subbands, and those of them that come from splitting
	bands        int
	passed       int // subbands that go through allpass filters
	delayed      int // those below this one and not passed have the long delay
	bandOf       [maxParts]uint8
	negative     [maxParts]bool // frequencies
	turn         [2][maxParts]float32
	turns        [3][2][maxParts]float32
	decays       [3][maxParts]float32
	low0, low1   [12][13][2]float32 // filters for the lowest two subbands
	low2         [4][13][2]float32
}

var psLayouts = sync.OnceValue(func() *[2]psLayout {
	t := new([2]psLayout)
	fill := func(l *psLayout, centers []float64, unit float64, split []uint8, borders []int, cutoff int) {
		l.split = len(split)
		skipped := 3
		if l.split == 32 {
			skipped = 5
		}
		l.parts = l.split + 64 - skipped
		copy(l.bandOf[:], split)
		at := l.split
		first := [2]int{8, 16}[skipped/5]
		for i := range len(borders) - 1 {
			for range borders[i+1] - borders[i] {
				l.bandOf[at] = uint8(first + i)
				at++
			}
		}
		l.bands = first + len(borders) - 1
		for k := range l.parts {
			center := float64(k-l.split+skipped) + 0.5
			if k < l.split {
				center = centers[k] / unit
			}
			l.negative[k] = center < 0
			im, re := math.Sincos(-math.Pi * 0.39 * center)
			l.turn[0][k], l.turn[1][k] = float32(re), float32(im)
			decay := min(max(1-0.05*float64(k-cutoff), 0), 1)
			for m, q := range [3]float64{0.43, 0.75, 0.347} {
				im, re := math.Sincos(-math.Pi * q * center)
				l.turns[m][0][k], l.turns[m][1][k] = float32(re), float32(im)
				l.decays[m][k] = float32(decay * [3]float64{0.65143905753106, 0.56471812200776, 0.48954165955695}[m])
			}
		}
	}
	t[0].passed, t[0].delayed = 30, 42
	fill(&t[0], []float64{-3, -1, 1, 3, 5, 7, 10, 14, 18, 22}, 8,
		[]uint8{1, 0, 0, 1, 2, 3, 4, 5, 6, 7},
		[]int{3, 4, 5, 6, 7, 8, 9, 11, 14, 18, 23, 35, 64}, 10)
	t[1].passed, t[1].delayed = 50, 62
	fill(&t[1], []float64{2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21, 27, 33, 39, 45, 54, 66, 78, 42, 102, 66, 78, 90, 102, 114, 126, 90}, 24,
		[]uint8{0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11, 12, 13, 14, 15, 16, 13},
		[]int{5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 21, 24, 27, 30, 33, 37, 41, 64}, 32)
	// The filters are symmetric.
	modulate := func(dst [][13][2]float32, half [7]float64) {
		for q := range dst {
			for n := range 13 {
				im, re := math.Sincos(2 * math.Pi / float64(len(dst)) * (float64(q) + 0.5) * float64(n-6))
				g := half[6-max(n-6, 6-n)]
				dst[q][n] = [2]float32{float32(g * re), float32(g * im)}
			}
		}
	}
	modulate(t[0].low0[:8], [7]float64{0.00746082949812, 0.02270420949825, 0.04546865930473, 0.07266113929591, 0.09885108575264, 0.11793710567217, 0.125})
	modulate(t[1].low0[:12], [7]float64{0.04081179924692, 0.03812810994926, 0.05144908135699, 0.06399831151592, 0.07428313801106, 0.08100347892914, 0.08333333333333})
	modulate(t[1].low1[:8], [7]float64{0.01565675600122, 0.03752716391991, 0.05417891378782, 0.08417044116767, 0.10307344158036, 0.12222452249753, 0.125})
	modulate(t[1].low2[:4], [7]float64{-0.05908211155639, -0.04871498374946, 0, 0.07778723915851, 0.16486303567403, 0.23279856662996, 0.25})
	return t
})

var levelSteps = [2][]float64{
	{0, 2, 4, 7, 10, 14, 18, 25},
	{0, 2, 4, 6, 8, 10, 13, 16, 19, 22, 25, 30, 35, 40, 45, 50},
}

var likenessSteps = [8]float64{1, 0.937, 0.84118, 0.60092, 0.36764, 0, -0.589, -1}

// psMatrices has the four factors for all levels and degrees of likeness, for both ways of mixing.
var psMatrices = sync.OnceValue(func() *[2][2][31][8][4]float32 {
	t := new([2][2][31][8][4]float32)
	for fine, steps := range levelSteps {
		n := len(steps) - 1
		for i := -n; i <= n; i++ {
			db := steps[max(i, -i)]
			if i < 0 {
				db = -db
			}
			c := math.Pow(10, db/20)
			c1 := math.Sqrt2 / math.Sqrt(1+c*c)
			c2 := c * c1
			for j, rho := range likenessSteps {
				alpha := 0.5 * math.Acos(rho)
				beta := alpha * (c1 - c2) / math.Sqrt2
				t[0][fine][i+15][j] = [4]float32{
					float32(c2 * math.Cos(beta+alpha)), float32(c1 * math.Cos(beta-alpha)),
					float32(c2 * math.Sin(beta+alpha)), float32(c1 * math.Sin(beta-alpha)),
				}
				rho = max(rho, 0.05)
				alpha = 0.5 * math.Atan2(2*c*rho, c*c-1)
				mu := c + 1/c
				mu = math.Sqrt(1 + (4*rho*rho-4)/(mu*mu))
				gamma := math.Atan(math.Sqrt((1 - mu) / (1 + mu)))
				if alpha < 0 {
					alpha += math.Pi / 2
				}
				t[1][fine][i+15][j] = [4]float32{
					float32(math.Sqrt2 * math.Cos(alpha) * math.Cos(gamma)), float32(math.Sqrt2 * math.Sin(alpha) * math.Cos(gamma)),
					float32(-math.Sqrt2 * math.Sin(alpha) * math.Sin(gamma)), float32(math.Sqrt2 * math.Cos(alpha) * math.Sin(gamma)),
				}
			}
		}
	}
	return t
})

// psTurns has the unit vectors for phases; the last two envelopes count a quarter and a half.
var psTurns = sync.OnceValue(func() *[512][2]float32 {
	t := new([512][2]float32)
	for i := range t {
		var re, im float64
		for j, weight := range [3]float64{0.25, 0.5, 1} {
			y, x := math.Sincos(float64(i>>(6-3*j)&7) * math.Pi / 4)
			re += weight * x
			im += weight * y
		}
		n := math.Hypot(re, im)
		t[i] = [2]float32{float32(re / n), float32(im / n)}
	}
	return t
})

// read reads the parameters of a packet. After an error there is no stereo until the next header.
func (p *parametric) read(b *bits, end, slots int) {
	if !p.data(b, end, slots) || b.pos > end {
		*p = parametric{}
	}
}

func (p *parametric) data(b *bits, end, slots int) bool {
	if b.flag() {
		p.on = true
		if p.levels = b.flag(); p.levels {
			p.levelMode = int(b.read(3))
		}
		if p.likenesses = b.flag(); p.likenesses {
			p.likenessMode = int(b.read(3))
		}
		if p.levelMode > 5 || p.likenessMode > 5 {
			return false
		}
		p.ext = b.flag()
	}
	if !p.on {
		return true
	}
	variable := b.flag()
	n := int(b.read(2))
	if variable {
		p.envelopes = n + 1
		for e := range p.envelopes {
			p.ends[e+1] = int(b.read(5)) + 1
			if p.ends[e+1] <= p.ends[e] || p.ends[e+1] > slots {
				return false
			}
		}
	} else {
		p.envelopes = [4]int{0, 1, 2, 4}[n]
		for e := range p.envelopes {
			p.ends[e+1] = slots * (e + 1) / p.envelopes
		}
	}
	p.present = true

	// list reads some parameters.
	list := func(all *[6][maxBands]int8, bands int, books *[2]lookup, low, high int) bool {
		for e := range p.envelopes {
			overTime := 0
			if b.flag() {
				overTime = 1
			}
			t := books[overTime]
			v := 0
			for i := range bands {
				if overTime == 1 {
					v = int(all[e][i])
				}
				v += b.signed(t)
				if v < low || v > high {
					return false
				}
				all[e+1][i] = int8(v)
			}
		}
		return true
	}
	if p.levels {
		books, most := &sbrBooks.level, 7
		if p.levelMode >= 3 {
			books, most = &sbrBooks.levelFine, 15
		}
		if !list(&p.level, psBands(p.levelMode), books, -most, most) {
			return false
		}
	} else {
		p.level = [6][maxBands]int8{}
	}
	if p.likenesses {
		if !list(&p.likeness, psBands(p.likenessMode), &sbrBooks.likeness, 0, 7) {
			return false
		}
	} else {
		p.likeness = [6][maxBands]int8{}
	}
	p.phases = false
	if p.ext {
		size := int(b.read(4))
		if size == 15 {
			size += int(b.read(8))
		}
		stop := b.pos + 8*size
		if stop > end {
			return false
		}
		if size > 0 && b.read(2) == 0 {
			if p.phases = b.flag(); p.phases {
				bands := [3]int{5, 11, 17}[p.levelMode%3]
				p.readPhases(b, bands)
			}
		}
		b.pos = stop
	}
	if !p.phases {
		p.phase, p.totalPhase = [6][maxBands]int8{}, [6][maxBands]int8{}
	}
	return true
}

func (p *parametric) readPhases(b *bits, bands int) {
	for e := range p.envelopes {
		for i, all := range [2]*[6][maxBands]int8{&p.phase, &p.totalPhase} {
			books := &sbrBooks.phase
			if i == 1 {
				books = &sbrBooks.totalPhase
			}
			overTime := b.flag()
			v := 0
			for k := range bands {
				if overTime {
					v = int(all[e][k]) + b.signed(books[1])
				} else {
					v += b.signed(books[0])
				}
				v &= 7
				all[e+1][k] = int8(v)
			}
		}
	}
}

func psBands(mode int) int { return [3]int{10, 20, 34}[mode%3] }

// finish adds an envelope where the last one does not reach the end of the packet.
func (p *parametric) finish(slots int) {
	if !p.present {
		p.envelopes = 0
	}
	if p.envelopes == 0 || p.ends[p.envelopes] < slots {
		e := p.envelopes
		p.level[e+1], p.likeness[e+1] = p.level[e], p.likeness[e]
		p.phase[e+1], p.totalPhase[e+1] = p.phase[e], p.totalPhase[e]
		p.envelopes++
	}
	p.ends[p.envelopes] = slots
	p.ends[0] = 0
}

// keep saves what the next packet needs.
func (p *parametric) keep() {
	n := p.envelopes
	p.level[0], p.likeness[0], p.phase[0], p.totalPhase[0] = p.level[n], p.likeness[n], p.phase[n], p.totalPhase[n]
}

// from20 has the bands of 20 that those of 34 are like. Two are between two of them.
var from20 = [maxBands]uint8{0, 0, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18, 18, 18, 19, 19}

// spread returns values of 10, 20 or 34 bands for all 20 or 34.
func (l *psLayout) spread(v *[maxBands]int8, n int) (to [maxBands]int8) {
	if n == 34 || n == l.bands {
		return *v
	}
	twenty := *v
	if n == 10 {
		for i := range 20 {
			twenty[i] = v[i/2]
		}
	}
	if l.bands == 20 {
		return twenty
	}
	for i, j := range from20 {
		to[i] = twenty[j]
	}
	to[1] = (twenty[0] + twenty[1]) / 2
	to[4] = (twenty[2] + twenty[3]) / 2
	return to
}

// apply turns the subbands of one channel into those of two. X has some more slots than there are
// in a packet.
func (p *parametric) apply(x, y []slot) {
	slots := len(x) - ahead
	p.finish(slots)
	defer p.keep()
	fine := p.levels && psBands(p.levelMode) == 34 || p.likenesses && psBands(p.likenessMode) == 34
	if !p.levels && !p.likenesses {
		fine = p.fine34
	}
	l := &psLayouts()[0]
	if fine {
		l = &psLayouts()[1]
	}
	if fine != p.fine34 {
		p.switchTo(fine)
	}

	s, d := &p.parts[0], &p.parts[1]
	p.divide(l, x, s)
	p.decorrelate(l, s, d, slots)
	p.stereo(l, s, d)
	l.join(s, x[:slots])
	l.join(d, y[:slots])
}

// switchTo changes the number of bands. Only the matrix is kept.
func (p *parametric) switchTo(fine bool) {
	for i := range p.mix {
		m := p.mix[i]
		if fine {
			for k, j := range from20 {
				p.mix[i][k] = m[j]
			}
			p.mix[i][1] = (m[0] + m[1]) / 2
			p.mix[i][4] = (m[2] + m[3]) / 2
		} else {
			p.mix[i] = [maxBands]float32{
				(2*m[0] + m[1]) / 3, (m[1] + 2*m[2]) / 3, (2*m[3] + m[4]) / 3, (m[4] + 2*m[5]) / 3,
				(m[6] + m[7]) / 2, (m[8] + m[9]) / 2, m[10], m[11], (m[12] + m[13]) / 2, (m[14] + m[15]) / 2,
				m[16], m[17], m[18], m[19], (m[20] + m[21]) / 2, (m[22] + m[23]) / 2, (m[24] + m[25]) / 2,
				(m[26] + m[27]) / 2, (m[28] + m[29] + m[30] + m[31]) / 4, (m[32] + m[33]) / 2,
			}
		}
	}
	p.delay, p.passes = [psDelay][2][maxParts]float32{}, [3][5][2][maxParts]float32{}
	p.peak, p.power, p.excess = [maxBands]float32{}, [maxBands]float32{}, [maxBands]float32{}
	p.phased = [2][2][maxBands]int8{}
	p.fine34 = fine
}

// divide splits the lowest subbands.
func (p *parametric) divide(l *psLayout, x []slot, s *[maxSlots]part) {
	slots := len(x) - ahead
	var in [2][5][maxSlots + 2*psHistory]float32
	for k := range 5 {
		for i := range 2 {
			for n := range p.recent {
				in[i][k][n] = p.recent[n][i][k]
			}
			for n := range x {
				in[i][k][n+psHistory] = x[n][i][k]
			}
			for n := range p.recent {
				p.recent[n][i][k] = in[i][k][slots+n]
			}
		}
	}
	filter := func(k, n int, f *[13][2]float32) (re, im float32) {
		a, b := in[0][k][n:][:13], in[1][k][n:][:13]
		for j, g := range f {
			// The filter is turned around, which its symmetry makes a change of sign.
			re += float32(a[j]*g[0]) + float32(b[j]*g[1])
			im += float32(b[j]*g[0]) - float32(a[j]*g[1])
		}
		return
	}
	for n := range slots {
		dst := &s[n]
		rest := 3
		if l.split == 32 {
			rest = 5
			put := func(at, k int, filters [][13][2]float32) {
				for q := range filters {
					dst[0][at+q], dst[1][at+q] = filter(k, n, &filters[q])
				}
			}
			put(0, 0, l.low0[:12])
			put(12, 1, l.low1[:8])
			for i := range 3 {
				put(20+4*i, 2+i, l.low2[:4])
			}
		} else {
			var re, im [8]float32
			for q := range 8 {
				re[q], im[q] = filter(0, n, &l.low0[q])
			}
			copy(dst[0][:], []float32{re[6], re[7], re[0], re[1], re[2] + re[5], re[3] + re[4]})
			copy(dst[1][:], []float32{im[6], im[7], im[0], im[1], im[2] + im[5], im[3] + im[4]})
			for i := range 2 {
				for k := 1; k < 3; k++ {
					a := in[i][k][n:][:13]
					middle := a[6] * 0.5
					sides := float32((a[1]+a[11])*0.01899487526049) - float32((a[3]+a[9])*0.07293139167538) + float32((a[5]+a[7])*0.30596630545168)
					if k == 1 {
						sides = -sides
					}
					dst[i][4+2*k], dst[i][5+2*k] = middle+sides, middle-sides
				}
			}
		}
		copy(dst[0][l.split:], x[n][0][rest:])
		copy(dst[1][l.split:], x[n][1][rest:])
	}
}

// join undoes divide.
func (l *psLayout) join(s *[maxSlots]part, x []slot) {
	for n := range x {
		for i := range 2 {
			src, dst := &s[n][i], &x[n][i]
			sum := func(from, count int) (v float32) {
				for _, a := range src[from : from+count] {
					v += a
				}
				return
			}
			if l.split == 32 {
				dst[0], dst[1], dst[2], dst[3], dst[4] = sum(0, 12), sum(12, 8), sum(20, 4), sum(24, 4), sum(28, 4)
				copy(dst[5:], src[32:])
			} else {
				dst[0], dst[1], dst[2] = sum(0, 6), sum(6, 2), sum(8, 2)
				copy(dst[3:], src[10:])
			}
		}
	}
}

// decorrelate makes a signal that sounds alike but has other phases.
func (p *parametric) decorrelate(l *psLayout, s, d *[maxSlots]part, slots int) {
	for n := range slots {
		in, out := &s[n], &d[n]
		// Sudden sounds are made weaker.
		var power [maxBands]float32
		for i := range power {
			power[i] = nearZero
		}
		re, im := in[0][:l.parts], in[1][:l.parts]
		for k, x := range re {
			power[l.bandOf[k]] += float32(x*x) + float32(im[k]*im[k])
		}
		var gain [maxBands]float32
		for i := range l.bands {
			p.peak[i] = max(float32(0.76592833836465*p.peak[i]), power[i])
			p.power[i] += float32(0.25 * (power[i] - p.power[i]))
			p.excess[i] += float32(0.25 * (p.peak[i] - power[i] - p.excess[i] + nearZero))
			gain[i] = 1
			if e := 1.5 * p.excess[i]; e > p.power[i] {
				gain[i] = p.power[i] / e
			}
		}

		two, long, one := &p.delay[psDelay-2], &p.delay[min(n, psDelay-1)], &p.delay[psDelay-1]
		if n >= 2 {
			two = (*[2][maxParts]float32)(&s[n-2])
		}
		if n >= psDelay {
			long = (*[2][maxParts]float32)(&s[n-psDelay])
		}
		if n >= 1 {
			one = (*[2][maxParts]float32)(&s[n-1])
			if n < 2 {
				two = &p.delay[psDelay-1]
			}
		}
		var gains [maxParts]float32
		for k := range l.parts {
			gains[k] = gain[l.bandOf[k]]
		}
		at := p.turned + n
		// These are a few more, which come after it anew.
		scatter(out, two, &[3]*[2][maxParts]float32{&p.passes[0][at%3], &p.passes[1][at%4], &p.passes[2][at%5]}, l, &gains)
		from, end := long, l.delayed
		for k := l.passed; k < l.parts; k = end {
			if k == l.delayed {
				from, end = one, l.parts
			}
			for i := range 2 {
				x, g := from[i][k:end], gains[k:end]
				y := out[i][k:end]
				for j, v := range x {
					y[j] = v * g[j]
				}
			}
		}
	}
	for i := range p.delay {
		p.delay[i] = s[slots-psDelay+i]
	}
	p.turned = (p.turned + slots) % 60
}

// stereo mixes both signals.
func (p *parametric) stereo(l *psLayout, s, d *[maxSlots]part) {
	matrices, turns := psMatrices(), psTurns()
	kind, fine := p.likenessMode/3, p.levelMode/3
	for e := range p.envelopes {
		level := l.spread(&p.level[e+1], psBands(p.levelMode))
		likeness := l.spread(&p.likeness[e+1], psBands(p.likenessMode))
		n := 0
		var phase, total [maxBands]int8
		if p.phases {
			n = [2]int{11, 17}[l.bands/34]
			phase = l.spread(&p.phase[e+1], psBands(p.levelMode))
			total = l.spread(&p.totalPhase[e+1], psBands(p.levelMode))
		}
		var to [8][maxBands]float32
		for i := range l.bands {
			h := &matrices[kind][fine][level[i]+15][likeness[i]]
			if i >= n {
				to[0][i], to[1][i], to[2][i], to[3][i] = h[0], h[1], h[2], h[3]
				continue
			}
			a := turns[int(p.phased[0][1][i])<<6|int(p.phased[1][1][i])<<3|int(total[i])]
			b := turns[int(p.phased[0][0][i])<<6|int(p.phased[1][0][i])<<3|int(phase[i])]
			c := [2]float32{float32(a[0]*b[0]) + float32(a[1]*b[1]), float32(a[1]*b[0]) - float32(a[0]*b[1])}
			to[0][i], to[4][i] = h[0]*a[0], h[0]*a[1]
			to[1][i], to[5][i] = h[1]*c[0], h[1]*c[1]
			to[2][i], to[6][i] = h[2]*a[0], h[2]*a[1]
			to[3][i], to[7][i] = h[3]*c[0], h[3]*c[1]
		}
		p.phased[0], p.phased[1] = p.phased[1], [2][maxBands]int8{phase, total}

		from, end := p.ends[e], p.ends[e+1]
		if from >= end {
			p.mix, p.turning = to, p.phases
			continue
		}
		var h, step [8][maxParts]float32
		part := 1 / float32(end-from)
		for j := range h {
			for k := range l.parts {
				i := l.bandOf[k]
				h[j][k], step[j][k] = p.mix[j][i], (to[j][i]-p.mix[j][i])*part
				if j >= 4 && l.negative[k] {
					h[j][k], step[j][k] = -h[j][k], -step[j][k]
				}
			}
		}
		complex := p.phases || p.turning
		for n := from; n < end; n++ {
			if complex {
				blend(&s[n], &d[n], &h, &step, l.parts)
			} else {
				blendReal(&s[n], &d[n], (*[4][maxParts]float32)(h[:4]), (*[4][maxParts]float32)(step[:4]), l.parts)
			}
		}
		p.turning = p.phases
		p.mix = to
	}
}

// scatter sends the signal of two slots before through three allpass filters.
func scatterGo(out *part, in *[2][maxParts]float32, lines *[3]*[2][maxParts]float32, l *psLayout, gain *[maxParts]float32) {
	for k := range l.passed {
		re := float32(in[0][k]*l.turn[0][k]) - float32(in[1][k]*l.turn[1][k]) + nearZero
		im := float32(in[0][k]*l.turn[1][k]) + float32(in[1][k]*l.turn[0][k])
		for m, line := range lines {
			a := l.decays[m][k]
			t0, t1 := l.turns[m][0][k], l.turns[m][1][k]
			r := float32(line[0][k]*t0) - float32(line[1][k]*t1) - float32(a*re)
			i := float32(line[0][k]*t1) + float32(line[1][k]*t0) - float32(a*im)
			line[0][k], line[1][k] = re+float32(a*r), im+float32(a*i)
			re, im = r, i
		}
		out[0][k], out[1][k] = re*gain[k], im*gain[k]
	}
}

// blend multiplies two signals by a matrix that changes.
func blendGo(a, b *part, h, step *[8][maxParts]float32, n int) {
	for j := range h {
		for k := range n {
			h[j][k] += step[j][k]
		}
	}
	for k := range n {
		ar, ai, br, bi := a[0][k], a[1][k], b[0][k], b[1][k]
		a[0][k] = float32(h[0][k]*ar) + float32(h[2][k]*br) - float32(h[4][k]*ai) - float32(h[6][k]*bi)
		a[1][k] = float32(h[0][k]*ai) + float32(h[2][k]*bi) + float32(h[4][k]*ar) + float32(h[6][k]*br)
		b[0][k] = float32(h[1][k]*ar) + float32(h[3][k]*br) - float32(h[5][k]*ai) - float32(h[7][k]*bi)
		b[1][k] = float32(h[1][k]*ai) + float32(h[3][k]*bi) + float32(h[5][k]*ar) + float32(h[7][k]*br)
	}
}

func blendRealGo(a, b *part, h, step *[4][maxParts]float32, n int) {
	for j := range h {
		for k := range n {
			h[j][k] += step[j][k]
		}
	}
	for k := range n {
		ar, ai, br, bi := a[0][k], a[1][k], b[0][k], b[1][k]
		a[0][k] = float32(h[0][k]*ar) + float32(h[2][k]*br)
		a[1][k] = float32(h[0][k]*ai) + float32(h[2][k]*bi)
		b[0][k] = float32(h[1][k]*ar) + float32(h[3][k]*br)
		b[1][k] = float32(h[1][k]*ai) + float32(h[3][k]*bi)
	}
}
