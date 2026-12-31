package mp3

import (
	"math"

	"github.com/notnil/audio/internal/quant"
	"github.com/notnil/audio/internal/rate"
)

// Steps are numbered by the gain that a decoder has for them: the one of the granule, less what
// the scale factors and the windows of short blocks take away. 210 is a step of 1.
var gainSteps = func() (t [256]quant.Step) {
	for i := range t {
		t[i] = quant.NewStep(i - 210)
	}
	return t
}()

// spectrum has the lines of a granule for one channel, in the order of the bit stream.
type lineup struct {
	layout *layout
	block  int
	bands  int // that are used
	x      [lines]float32
	power  [lines]float32
	root   [lines]float32
	en     [39]float32
	thr    [39]float32
}

func (l *lineup) energies() {
	for b := range l.bands {
		var e float32
		for _, v := range l.x[l.layout.starts[b]:l.layout.starts[b+1]] {
			e += float32(v * v)
		}
		l.en[b] = e
	}
}

// candidates is how many steps are tried for each band.
const candidates = 16

// choices has what each step would cost, for all bands of a granule.
type choices struct {
	low   [39]int16 // the first candidate, or -1 if the band is empty
	bits  [39][candidates]float32
	noise [39][candidates]float32 // relative to the threshold
	zero  [39]float32             // the noise without the band
	slope [39]float32             // bits that a step below the first candidate adds
}

// Leaving out a band sounds worse than noise of the same power.
const hole = 12

// typical has how many bits a line needs if the mean of the values is 2^(i/2-3).
var typical = [16]float32{0, 0.1, 0.3, 0.7, 1.24, 1.72, 2.2, 2.7, 3.28, 3.9, 4.5, 5.07, 5.65, 6.18, 6.65, 7.2}

// guess adds up about how many bits the bands need for each weight of the rate control.
func (l *lineup) guess(curve *rate.Curve) {
	n := l.layout.starts[l.bands]
	quant.Prepare(l.power[:n], l.root[:n], l.x[:n])
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		var sum, form float32
		for i, v := range l.power[lo:hi] {
			sum += v
			form += float32(l.root[lo:hi][i] * l.root[lo:hi][i])
		}
		if sum < 1e-6 {
			continue
		}
		// As in prepare, for a weight of 1. A larger one makes the step smaller by a power
		// of 2/3, and the values larger by a power of 1/2.
		width := float32(hi - lo)
		noise := float64(l.thr[b]*width) / 1.39
		mean := math.Log2(float64(sum/width)) - 0.5*math.Log2(noise*6.75/float64(form))
		for k := range curve {
			at := float32(2*(mean+logWeights[k]/2) + 6)
			if at <= 0 {
				continue
			}
			i := min(int(at), len(typical)-2)
			bits := width * (typical[i] + (at-float32(i))*(typical[i+1]-typical[i]))
			if w := rate.Weight(k); w*l.en[b]/l.thr[b]*hole > bits+width/1.39 {
				curve[k] += bits
			}
		}
	}
}

var logWeights = func() (t [rate.Points]float64) {
	for i := range t {
		t[i] = math.Log2(float64(rate.Weight(i)))
	}
	return t
}()

// prepare tries steps around those that search is likely to choose for a weight. It is to be
// called after guess.
func (c *choices) prepare(l *lineup, weight float32) {
	t := encodeCodes()
	var q [lines]int32
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		x, p, r := l.x[lo:hi], l.power[lo:hi], l.root[lo:hi]
		thr := l.thr[b]
		c.zero[b] = l.en[b] / thr * hole
		var peak, form float32
		for i, v := range p {
			peak = max(peak, v)
			form += float32(r[i] * r[i])
		}
		if peak < 1e-7 {
			c.low[b] = -1
			continue
		}
		// The noise of a step s is about s²/12 at small values, more at larger ones:
		// E = (4/3)²·step^(3/2)·|x|^(1/2)/12 for each line, with step = 2^((g-210)/4).
		// A bit less for each of n lines makes noise 4 times as loud, so at the best
		// place it is near n/(2·ln 2·weight).
		want := min(float64(thr)*float64(hi-lo)/1.39/float64(weight), float64(l.en[b]))
		step := math.Pow(want*6.75/float64(form), 2./3)
		g := 210 + int(math.Round(4*math.Log2(step))) - candidates/2
		// All lines become zero above this one.
		top := 210 + int(math.Ceil(16./3*math.Log2(float64(peak)/0.5946)))
		g = min(g, top-candidates)
		// Values have a limit.
		bottom := 210 + int(math.Ceil(16./3*math.Log2(float64(peak)/8190)))
		g = min(max(g, bottom, 0), 255-candidates)
		c.low[b] = int16(g)
		c.slope[b] = float32(hi-lo) * 3 / 16
		for i := range candidates {
			most, noise := quant.Band(q[lo:hi], x, p, r, &gainSteps[(g+i)&255])
			c.noise[b][i] = noise / thr
			if most == 0 {
				c.bits[b][i] = 0
				c.noise[b][i] = c.zero[b]
				continue
			}
			c.bits[b][i] = float32(t.countBand(q[lo:hi], most))
		}
	}
}

// cost returns what a gain costs for a band, and if the band is better left out.
func (c *choices) cost(b, gain int, weight float32) (bits, noise float32, skip bool) {
	low := int(c.low[b])
	if low < 0 {
		return 0, c.zero[b], true
	}
	i := gain - low
	if i >= candidates {
		return 0, c.zero[b], true
	}
	if i < 0 {
		bits = c.bits[b][0] - float32(i)*c.slope[b]
		noise = c.noise[b][0]
		if low+i < 0 {
			return never, noise, false
		}
	} else {
		bits, noise = c.bits[b][i], c.noise[b][i]
	}
	if weight*c.zero[b] <= bits+weight*noise {
		return 0, c.zero[b], true
	}
	return bits, noise, false
}

const never = 1e30

const (
	spanGains = 40                    // how many gains of a granule are looked at
	deepLower = 8 * 7                 // the most that a window takes away from one
	deepest   = deepLower + 4*(15+3)  // and that together with a scale factor
	allGains  = deepest + spanGains   // that a band can have
	windowed  = deepLower + spanGains // that a window can have
	sizes     = 5                     // of scale factors
)

// plan is how a granule is encoded, before its numbers.
type plan struct {
	gain   int
	coarse bool
	boost  bool
	lower  [3]int
	size   [4]int // bits of the scale factors
	factor [39]uint8
	bits   float32
	cost   float32
}

// partitions says which bands have scale factors of the same size. In MPEG 1 there are 16
// pairs of sizes. In MPEG 2 each size is free, but there are several ways to divide the bands.
type partition struct {
	from, to int // bands of each window
	most     int // the largest size
}

type searcher struct {
	costs [allGains]float32 // of a band, from the smallest gain on

	// For each gain of a window, from the smallest on, the costs of the partitions for each
	// size, and those of the bands without scale factors. Only short blocks need the first ones,
	// up to deepLower.
	sum  [3][4][sizes][windowed]float32
	flat [3][windowed]float32
	best [windowed]float32
}

// partsOf returns the partitions, for the scale factors as they are and for those with boosts.
func partsOf(version int, short, boost bool) []partition {
	switch {
	case version == 0 && short:
		return []partition{{0, 6, 4}, {6, 12, 3}}
	case version == 0:
		return []partition{{0, 11, 4}, {11, 21, 3}}
	case short:
		return []partition{{0, 3, 4}, {3, 6, 4}, {6, 9, 3}, {9, 12, 3}}
	case boost:
		return []partition{{0, 11, 2}, {11, 21, 1}}
	}
	return []partition{{0, 6, 4}, {6, 11, 4}, {11, 16, 3}, {16, 21, 3}}
}

// search finds the gains with the lowest sum of bits and weighted noise.
func (c *choices) search(m *searcher, l *lineup, version int, weight float32) (p plan) {
	short := l.block == blockShort
	windows := 1
	if short {
		windows = 3
	}
	high := -1
	for b := range l.bands {
		high = max(high, int(c.low[b])+candidates-1)
	}
	p.cost = never
	if high < candidates-1 {
		// Nothing is there.
		p.gain, p.cost = 210, 0
		return p
	}
	first := max(0, min(high, 255)-spanGains+1) // the smallest gain of the granule
	base := first - deepest                     // the gain of index 0
	for _, step := range [2]int{2, 4} {
		for boost := range 2 {
			if boost == 1 && short {
				break
			}
			parts := partsOf(version, short, boost == 1)
			m.collect(c, l, parts, windows, step, boost == 1, base, weight)
			from, to := 0, spanGains
			if version == 0 && !short {
				// Only the best gain needs a closer look.
				var totals [spanGains]float32
				for i := range totals {
					totals[i] = never
				}
				for _, s := range &factorSizes1 {
					lowest(totals[:], m.sum[0][0][s[0]][deepLower:], m.sum[0][1][s[1]][deepLower:], float32(11*int(s[0])+10*int(s[1])))
				}
				least := float32(2 * never)
				for i, v := range totals {
					if v += m.flat[0][deepLower+i]; v < least && first+i <= 255 {
						least, from = v, i
					}
				}
				to = from + 1
			}
			for i := from; i < to; i++ {
				at := deepLower + i
				if first+i > 255 {
					break
				}
				total, lower, size := m.combine(parts, windows, at, version)
				if total < p.cost {
					p.cost, p.gain, p.coarse, p.boost, p.lower, p.size = total, first+i, step == 4, boost == 1, lower, size
				}
			}
		}
	}
	p.finish(c, l, partsOf(version, short, p.boost), windows, weight)
	return p
}

// collect fills in the costs of all partitions for each size and gain.
func (m *searcher) collect(c *choices, l *lineup, parts []partition, windows, step int, boost bool, base int, weight float32) {
	factorless, from := 21, deepLower
	if windows == 3 {
		factorless, from = 12, 0
	}
	for w := range windows {
		for i, p := range parts {
			for s := range p.most + 1 {
				clear(m.sum[w][i][s][from:])
			}
		}
		clear(m.flat[w][from:])
		for b := w; b < l.bands; b += windows {
			c.costs(&m.costs, b, base, weight)
			band := b / windows
			if band >= factorless {
				deepen(m.flat[w][from:], m.best[from:], m.costs[:], deepest-deepLower+from, step, 0, 0)
				continue
			}
			k := 0
			for band >= parts[k].to {
				k++
			}
			at := deepest - deepLower + from
			if boost {
				at -= step * int(boosts[band])
			}
			// The best for up to a number of steps down.
			sum := &m.sum[w][k]
			deepen(sum[0][from:], m.best[from:], m.costs[:], at, step, 0, 0)
			for s := 1; s <= parts[k].most; s++ {
				deepen(sum[s][from:], m.best[from:], m.costs[:], at, step, 1<<(s-1), 1<<s-1)
			}
		}
	}
}

// costs sets dst to what the gains from base on cost for a band.
func (c *choices) costs(dst *[allGains]float32, b, base int, weight float32) {
	zero := weight * c.zero[b]
	low := int(c.low[b])
	if low < 0 {
		ramp(dst[:], zero, 0, zero)
		return
	}
	// Below the first candidate only the bits change.
	below := low - base
	n := min(max(below, 0), allGains)
	slope := c.slope[b]
	ramp(dst[:n], c.bits[b][0]+float32(float32(below)*slope)+float32(weight*c.noise[b][0]), -slope, zero)
	for i := n; i < allGains; i++ {
		k := i - below
		if k >= candidates {
			ramp(dst[i:], zero, 0, zero)
			break
		}
		dst[i] = min(c.bits[b][k]+float32(weight*c.noise[b][k]), zero)
	}
}

// rampGo sets dst to values from first on that change by slope, but not to more than most.
func rampGo(dst []float32, first, slope, most float32, from int) {
	for i := from; i < len(dst); i++ {
		dst[i] = min(first+float32(float32(i)*slope), most)
	}
}

// lowestGo lowers dst to the sums of a, b and add.
func lowestGo(dst, a, b []float32, add float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = min(dst[i], a[i]+b[i]+add)
	}
}

// deepenGo lowers best to the costs of gains that are lower by from to to steps, and adds it to
// sum. The first one of them is at an index of costs for no steps. With no steps at all, best
// becomes these costs.
func deepenGo(sum, best, costs []float32, at, step, from, to int) {
	best = best[:len(sum)]
	for i := range sum {
		v := best[i]
		if to == 0 {
			v = costs[at+i]
		}
		for f := from; f <= to; f++ {
			v = min(v, costs[at+i-f*step])
		}
		best[i] = v
		sum[i] += v
	}
}

// combine finds the best sizes and gains of windows for a gain.
func (m *searcher) combine(parts []partition, windows, at, version int) (total float32, lower [3]int, size [4]int) {
	total = never
	if windows == 1 {
		if version == 0 {
			for _, s := range &factorSizes1 {
				a, b := int(s[0]), int(s[1])
				v := m.sum[0][0][a][at] + m.sum[0][1][b][at] + float32(11*a+10*b)
				if v < total {
					total, size = v, [4]int{a, b}
				}
			}
			return total + m.flat[0][at], lower, size
		}
		total = m.flat[0][at]
		for i, p := range parts {
			least := float32(never)
			for s := 0; s <= p.most; s++ {
				if v := m.sum[0][i][s][at] + float32(s*(p.to-p.from)); v < least {
					least, size[i] = v, s
				}
			}
			total += least
		}
		return total, lower, size
	}
	if version == 0 {
		for _, s := range &factorSizes1 {
			a, b := int(s[0]), int(s[1])
			v := float32(18*a + 18*b)
			var low [3]int
			for w := range 3 {
				least := float32(never)
				for g := range 8 {
					if x := m.sum[w][0][a][at-8*g] + m.sum[w][1][b][at-8*g] + m.flat[w][at-8*g]; x < least {
						least, low[w] = x, g
					}
				}
				v += least
			}
			if v < total {
				total, size, lower = v, [4]int{a, b}, low
			}
		}
		return total, lower, size
	}
	// The windows first with a guess of the sizes, then the sizes.
	total = 0
	for w := range 3 {
		least := float32(never)
		for g := range 8 {
			x := m.flat[w][at-8*g]
			for i := range parts {
				x += m.sum[w][i][2][at-8*g]
			}
			if x < least {
				least, lower[w] = x, g
			}
		}
		total += m.flat[w][at-8*lower[w]]
	}
	for i, p := range parts {
		least := float32(never)
		for s := 0; s <= p.most; s++ {
			v := float32(3 * s * (p.to - p.from))
			for w := range 3 {
				v += m.sum[w][i][s][at-8*lower[w]]
			}
			if v < least {
				least, size[i] = v, s
			}
		}
		total += least
	}
	return total, lower, size
}

// finish chooses the scale factors.
func (p *plan) finish(c *choices, l *lineup, parts []partition, windows int, weight float32) {
	step := 2
	if p.coarse {
		step = 4
	}
	for i, x := range parts {
		p.bits += float32(windows * p.size[i] * (x.to - x.from))
	}
	for b := range l.bands {
		band := b / windows
		gain := p.gain - 8*p.lower[b%windows]
		if p.boost {
			gain -= step * int(boosts[band])
		}
		most := 1
		for i, x := range parts {
			if band >= x.from && band < x.to {
				most = 1 << p.size[i]
			}
		}
		least := float32(never) * 2
		for f := range most {
			bits, noise, _ := c.cost(b, gain-f*step, weight)
			if v := bits + float32(weight*noise); v < least {
				least = v
				p.factor[b] = uint8(f)
			}
		}
		bits, _, _ := c.cost(b, gain-int(p.factor[b])*step, weight)
		p.bits += bits
	}
}

// result is a granule that is ready for the bit stream.
type result struct {
	granule granule
	factor  [39]uint8
	q       [lines]int32 // without signs
	bits    int          // of the numbers
}

// quantize makes the numbers for a plan.
func (r *result) quantize(p *plan, c *choices, l *lineup, version int, weight float32) {
	t := encodeCodes()
	g := &r.granule
	*g = granule{gain: p.gain, block: l.block, boost: p.boost, coarse: p.coarse, lower: p.lower, size: p.size, layout: l.layout}
	r.factor = p.factor
	step := 2
	if p.coarse {
		step = 4
	}
	windows := 1
	if l.block == blockShort {
		windows = 3
	}
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		gain := p.gain - 8*p.lower[b%windows] - step*int(p.factor[b])
		if p.boost {
			gain -= step * int(boosts[b])
		}
		if _, _, skip := c.cost(b, gain, weight); skip {
			clear(r.q[lo:hi])
			r.factor[b] = 0
			continue
		}
		quant.Band(r.q[lo:hi], l.x[lo:hi], l.power[lo:hi], l.root[lo:hi], &gainSteps[max(0, gain)&255])
	}
	clear(r.q[l.layout.starts[l.bands]:])
	r.bits = g.arrange(t, &r.q)
}
