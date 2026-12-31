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
	peak   [39]float32 // of power
	form   [39]float32 // the sum of the square roots
}

func (l *lineup) energies() {
	for b := range l.bands {
		l.en[b] = energy(l.x[l.layout.starts[b]:l.layout.starts[b+1]])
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

// guess adds up about how many bits the bands need for each weight of the rate control.
func (l *lineup) guess(curve *rate.Curve) {
	var sizes [16]float32
	n := l.layout.starts[l.bands]
	quant.Prepare(l.power[:n], l.root[:n], l.x[:n])
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		sum, peak, form := measure(l.power[lo:hi], l.root[lo:hi])
		l.peak[b], l.form[b] = peak, form
		if sum < 1e-6 {
			continue
		}
		// As in prepare, for a weight of 1. A larger one makes the step smaller by a power
		// of 2/3, and the values larger by a power of 1/2.
		width := float32(hi - lo)
		noise := float32(l.thr[b]*width) / 1.39
		mean := log2(sum/width) - float32(0.5*log2(float32(noise*6.75)/form))
		addSizes(&sizes, float32(2*mean)+6, width, l.en[b]/l.thr[b]*hole, width/1.39)
	}
	for k := range curve {
		curve[k] += sizes[k]
	}
}

// weights are those of the curves, and logWeights their logarithms. Zeros fill two vectors.
var weights, logWeights = func() (t, l [16]float32) {
	for i := range rate.Points {
		t[i] = rate.Weight(i)
		l[i] = float32(math.Log2(float64(t[i])))
	}
	return t, l
}()

// addSizesGo adds the bits of a band to curve, for all weights: about 0.54 for each line and
// doubling, and less for small values. Bands stay empty unless their value times the weight is
// more than the bits and least.
func addSizesGo(curve *[16]float32, at, width, value, least float32) {
	for i := range curve {
		x := logWeights[i] + at
		low := min(max(x, 0), 4)
		bits := float32((float32(float32(low*low)*0.0775) + float32(max(x-4, 0)*0.542)) * width)
		if float32(weights[i]*value) > bits+least {
			curve[i] += bits
		}
	}
}

// prepare tries steps around those that search is likely to choose for a weight. It is to be
// called after guess.
func (c *choices) prepare(l *lineup, weight float32) {
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		thr := l.thr[b]
		c.zero[b] = l.en[b] / thr * hole
		peak, form, width := l.peak[b], l.form[b], float32(hi-lo)
		if peak < 1e-7 {
			c.low[b] = -1
			continue
		}
		// The noise of a step s is about s²/12 at small values, more at larger ones:
		// E = (4/3)²·step^(3/2)·|x|^(1/2)/12 for each line, with step = 2^((g-210)/4).
		// A bit less for each of n lines makes noise 4 times as loud, so at the best
		// place it is near n/(2·ln 2·weight).
		want := min(float32(float32(thr*width)/float32(1.39*weight)), l.en[b])
		g := 210 + int(math.Round(float64(8./3*log2(float32(want*6.75)/form)))) - candidates/2
		// All lines become zero above this one.
		high := float32(16. / 3 * log2(peak))
		g = min(g, 210+int(math.Ceil(float64(high+4)))-candidates)
		// Values have a limit.
		bottom := 210 + int(math.Ceil(float64(high-69.33)))
		g = min(max(g, bottom, 0), 255-candidates)
		c.low[b] = int16(g)
		c.slope[b] = float32(hi-lo) * 3 / 16
		var ones, sums [candidates]int32
		tries(&l.x, &l.power, &l.root, int(lo), int(hi), g, peak, &c.noise[b], &ones, &sums)
		for i := range candidates {
			c.noise[b][i] /= thr
			if ones[i] == 0 {
				c.bits[b][i] = 0
				c.noise[b][i] = c.zero[b]
				continue
			}
			k := &pairCosts[min(int32(peak*stepParts.up[(g+i)&255]+0.4054), int32(len(pairCosts)-1))]
			c.bits[b][i] = float32(width*k[0]) + float32(float32(ones[i])*k[1]) + float32(float32(sums[i])*k[2])
		}
	}
}

// measureGo returns the sum and the peak of power, and the sum of the squares of root. The
// parts of the results from vectors come first.
func measureGo(power, root []float32, s *[3][8]float32) (sum, peak, form float32) {
	root = root[:len(power)]
	for i, v := range power {
		s[0][i&7] += v
		s[1][i&7] = max(s[1][i&7], v)
		s[2][i&7] += float32(root[i] * root[i])
	}
	m := &s[1]
	return addUp(&s[0]), max(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]), addUp(&s[2])
}

// energyGo returns the sum of squares.
func energyGo(x []float32, s *[8]float32) float32 {
	for i, v := range x {
		s[i&7] += float32(v * v)
	}
	return addUp(s)
}

// stepParts has the parts of gainSteps, each beside those of the next gains.
var stepParts = func() (t struct{ up, down, slope [256 + candidates]float32 }) {
	for i := range t.up {
		t.up[i], t.down[i], t.slope[i] = quant.NewStep(i - 210).Parts()
	}
	return t
}()

// triesGo quantizes a band with all candidates from gain g on. It sets noise to the energies of the
// errors, ones to how many values are not zero, and sums to the sums of the values, each of
// which counts for 15 at most. The errors are those of quant.Band.
func triesGo(x, power, root []float32, g int, noise *[candidates]float32, ones, sums *[candidates]int32) {
	power, root = power[:len(x)], root[:len(x)]
	*noise = [candidates]float32{}
	*ones, *sums = [candidates]int32{}, [candidates]int32{}
	up, down, slope := stepParts.up[g:][:candidates], stepParts.down[g:][:candidates], stepParts.slope[g:][:candidates]
	for i := range x {
		a := float32(math.Abs(float64(x[i])))
		for j := range candidates {
			u := float32(power[i] * up[j])
			v := int32(u + 0.4054)
			var d float32
			if v < 8 {
				d = a - float32(quant.Small[v&7]*down[j])
			} else {
				d = float32((u - float32(v)) * float32(root[i]*slope[j]))
			}
			noise[j] += float32(d * d)
			ones[j] += min(v, 1)
			sums[j] += min(v, 15)
		}
	}
}

// pairCosts tells about how many bits the numbers of a band need, by the largest one: some for each
// number, more for each that is not zero, and more for the sum of those up to 15. They were fitted
// to real sound, and are off by 3 to 5% for a band.
var pairCosts = func() (t [512][3]float32) {
	for i, from := 0, 0; i < len(t); i++ {
		fits := [...]struct {
			from int
			cost [3]float32
		}{
			{0, [3]float32{0.378, 2.377, 0}}, {2, [3]float32{0.784, -0.433, 2.072}}, {3, [3]float32{1.096, 0.159, 1.187}},
			{4, [3]float32{1.207, 0.55, 0.909}}, {6, [3]float32{1.448, 0.858, 0.637}}, {8, [3]float32{1.517, 1.708, 0.372}},
			{16, [3]float32{2.15, 1.715, 0.255}}, {19, [3]float32{2.26, 1.724, 0.237}}, {23, [3]float32{2.451, 1.638, 0.22}},
			{31, [3]float32{3.729, 0.065, 0.285}}, {47, [3]float32{3.986, -0.626, 0.373}}, {79, [3]float32{4.166, -1.397, 0.479}},
			{143, [3]float32{4.8, -1.397, 0.479}}, {271, [3]float32{5.6, -1.397, 0.479}},
		}
		for from+1 < len(fits) && i >= fits[from+1].from {
			from++
		}
		t[i] = fits[from].cost
	}
	return t
}()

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
	spanGains = 32                    // how many gains of a granule are looked at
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
	costs  [39][allGains]float32 // of the bands, from the smallest gain on
	depths [5][allGains]float32

	totals [2]totals // without and with boosts
}

// totals has, for each gain of a window, from the smallest on, the costs of the partitions for each
// size, and those of the bands without scale factors. Only short blocks need the first ones, up to
// deepLower.
type totals struct {
	sum  [3][4][sizes][windowed]float32
	flat [3][windowed]float32
}

// divisions are the ways to divide bands into partitions, for each kind of version, long and
// short blocks, and the scale factors as they are and with boosts.
var divisions = [2][2][2][]partition{
	{
		{{{0, 11, 4}, {11, 21, 3}}, {{0, 11, 4}, {11, 21, 3}}},
		{{{0, 6, 4}, {6, 12, 3}}},
	},
	{
		{{{0, 6, 4}, {6, 11, 4}, {11, 16, 3}, {16, 21, 3}}, {{0, 11, 2}, {11, 21, 1}}},
		{{{0, 3, 4}, {3, 6, 4}, {6, 9, 3}, {9, 12, 3}}},
	},
}

// partsOf returns the partitions, for the scale factors as they are and for those with boosts.
func partsOf(version int, short, boost bool) []partition {
	i, j := 0, 0
	if short {
		i = 1
	} else if boost {
		j = 1
	}
	return divisions[min(version, 1)][i][j]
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
	from := deepLower                           // the gains of windows are not for long blocks
	if short {
		from = 0
	}
	for b := range l.bands {
		c.costs(&m.costs[b], from, b, base, weight)
	}
	boosted := 2
	if short {
		boosted = 1
	}
	for _, step := range [2]int{2, 4} {
		m.collect(l, windows, step, version, boosted)
		for boost := range boosted {
			parts, m := partsOf(version, short, boost == 1), &m.totals[boost]
			from, to := 0, spanGains
			if version == 0 && !short {
				// Only the best gain needs a closer look.
				var totals [spanGains]float32
				for i := range totals {
					totals[i] = never
				}
				for _, s := range &factorSizes1 {
					lowestSums(totals[:], m.sum[0][0][s[0]][deepLower:], m.sum[0][1][s[1]][deepLower:], float32(11*int(s[0])+10*int(s[1])))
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
	p.finish(c, m, l, partsOf(version, short, p.boost), windows, base, weight)
	return p
}

// collect fills in the costs of all partitions for each size and gain.
func (m *searcher) collect(l *lineup, windows, step, version, boosted int) {
	factorless, from := 21, deepLower
	if windows == 3 {
		factorless, from = 12, 0
	}
	zero := deepest - deepLower + from // without scale factors
	for boost := range boosted {
		t := &m.totals[boost]
		parts := partsOf(version, windows == 3, boost == 1)
		for w := range windows {
			for i, p := range parts {
				for s := range p.most + 1 {
					clear(t.sum[w][i][s][from:])
				}
			}
			clear(t.flat[w][from:])
		}
	}
	for b := range l.bands {
		w, band := b%windows, b/windows
		costs := &m.costs[b]
		if band >= factorless {
			for boost := range boosted {
				addTo(m.totals[boost].flat[w][from:], costs[zero:])
			}
			continue
		}
		// The best for up to a number of steps down.
		most, highest := 0, 0
		var at, part, count [2]int
		for boost := range boosted {
			if boost == 1 {
				highest = step * int(boosts[band])
			}
			at[boost] = zero - highest
			for i, p := range partsOf(version, windows == 3, boost == 1) {
				if band >= p.from && band < p.to {
					part[boost], count[boost] = i, p.most
				}
			}
			most = max(most, count[boost])
		}
		deepen(&m.depths, costs, zero-highest, step, most)
		for boost := range boosted {
			at, sum := at[boost], &m.totals[boost].sum[w][part[boost]]
			addTo(sum[0][from:], costs[at:])
			for s := 1; s <= count[boost]; s++ {
				addTo(sum[s][from:], m.depths[s][at:])
			}
		}
	}
}

// costs sets dst to what the gains from base on cost for a band. Those before an index are not
// needed.
func (c *choices) costs(dst *[allGains]float32, from, b, base int, weight float32) {
	zero := weight * c.zero[b]
	low := int(c.low[b])
	if low < 0 {
		ramp(dst[from:], zero, 0, zero)
		return
	}
	// Below the first candidate only the bits change.
	below := low - base
	n := min(max(below, from), allGains)
	slope := c.slope[b]
	ramp(dst[from:n], c.bits[b][0]+float32(float32(below-from)*slope)+float32(weight*c.noise[b][0]), -slope, zero)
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

// lowestSumsGo lowers dst to the sums of a, b and add.
func lowestSumsGo(dst, a, b []float32, add float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = min(dst[i], a[i]+b[i]+add)
	}
}

// deepenGo sets depths[s] to the lowest costs of gains that are up to 1<<s - 1 steps lower, for s
// from 1 to most and the gains from an index on.
func deepenGo(depths *[5][allGains]float32, costs *[allGains]float32, from, step, most int) {
	for i := from; i < allGains; i++ {
		v := costs[i]
		for s := 1; s <= most; s++ {
			for f := 1 << (s - 1); f < 1<<s; f++ {
				v = min(v, costs[i-f*step])
			}
			depths[s][i] = v
		}
	}
}

func addToGo(dst, x []float32) {
	x = x[:len(dst)]
	for i := range dst {
		dst[i] += x[i]
	}
}

// combine finds the best sizes and gains of windows for a gain.
func (m *totals) combine(parts []partition, windows, at, version int) (total float32, lower [3]int, size [4]int) {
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
				if v >= total {
					break
				}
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
func (p *plan) finish(c *choices, m *searcher, l *lineup, parts []partition, windows, base int, weight float32) {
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
		costs := &m.costs[b]
		for f := range most {
			if v := costs[gain-base-f*step]; v < least {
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
	var most [40]int32 // of each band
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
		most[b], _ = quant.Band(r.q[lo:hi], l.x[lo:hi], l.power[lo:hi], l.root[lo:hi], &gainSteps[max(0, gain)&255])
	}
	clear(r.q[l.layout.starts[l.bands]:])
	r.bits = g.arrange(t, &r.q, &most)
}
