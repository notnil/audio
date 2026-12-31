package aac

import (
	"math"
	"sync"
)

// lengths has the bits of codewords with their signs, for the two books of each
// class. Pairs of books are packed into one number so that a sum is one addition.
var lengths struct {
	sync.Once
	quads [2][81]uint32      // books 1 and 2, then 3 and 4, by absolute values
	pairs [4][17 * 17]uint32 // books 5 and 6, 7 and 8, 9 and 10, 11 twice
	steps [256]steps         // for each scale factor
	scale [121]uint8
	near  [2*near + 1]float32 // the same for coming from i-near
}

func initLengths() {
	size := func(book int, v ...int) uint32 {
		b := &books[book]
		i, signs := 0, uint32(0)
		for _, x := range v {
			if b.signed {
				i = i*(2*b.max+1) + x + b.max
			} else {
				i = i*(b.max+1) + x
				if x != 0 {
					signs++
				}
			}
		}
		return b.codes[i]&31 + signs
	}
	for i := range 81 {
		a, b, c, d := i/27, i/9%3, i/3%3, i%3
		if a|b|c|d < 2 {
			lengths.quads[0][i] = size(1, a, b, c, d)<<16 | size(2, a, b, c, d)
		}
		lengths.quads[1][i] = size(3, a, b, c, d)<<16 | size(4, a, b, c, d)
	}
	for a := range 17 {
		for b := range 17 {
			for c, book := range []int{5, 7, 9, 11} {
				if m := books[book].max; a <= m && b <= m {
					lengths.pairs[c][a*17+b] = size(book, a, b)<<16 | size(min(book+1, 11), a, b)
				}
			}
		}
	}
	for i, c := range codesScale {
		lengths.scale[i] = uint8(c & 31)
	}
	for i := range lengths.steps {
		lengths.steps[i] = steps{
			up:    float32(math.Exp2(float64(100-i) * 3 / 16)),
			down:  tables.gain[156+i],
			slope: float32(math.Exp2(float64(i-100)*3/16) * 4 / 3),
		}
	}
	for i := range lengths.near {
		lengths.near[i] = float32(lengths.scale[60+near-i])
	}
}

// bitsFor returns the bits for a band and the book that needs the fewest, of those
// for its largest value.
func bitsFor(q []int32, most int) (n, book int) {
	var sum uint32
	c := 0
	switch {
	case most == 0:
		return 0, 0
	case most <= 2:
		book = 2*most - 1
		t := &lengths.quads[most-1]
		for ; len(q) >= 4; q = q[4:] {
			i := uint(q[0])*27 + uint(q[1])*9 + uint(q[2])*3 + uint(q[3])
			sum += t[min(i, 80)]
		}
	default:
		if most <= 4 {
			book = 5
		} else if most <= 7 {
			c, book = 1, 7
		} else if most <= 12 {
			c, book = 2, 9
		} else {
			c, book = 3, 11
		}
		t := &lengths.pairs[c]
		if most < 16 {
			for ; len(q) >= 2; q = q[2:] {
				sum += t[min(uint(q[0])*17+uint(q[1]), 288)]
			}
		} else {
			extra := 0
			for ; len(q) >= 2; q = q[2:] {
				a, b := uint(q[0]), uint(q[1])
				if a > 15 {
					extra += escapeBits(a)
					a = 16
				}
				if b > 15 {
					extra += escapeBits(b)
					b = 16
				}
				sum += t[min(a*17+b, 288)]
			}
			return int(sum>>16) + extra, book
		}
	}
	a, b := int(sum>>16), int(sum&0xffff)
	if b < a {
		return b, min(book+1, 11)
	}
	return a, book
}

func escapeBits(v uint) int {
	n := 0
	for v >= 32<<n {
		n++
	}
	return 2*n + 5
}

// quantize sets q to the values of a band for a scale factor, and returns the
// largest one and the energy of the error. Root has the fourth roots of the lines.
func quantize(q []int32, x, power, root []float32, scale int) (most int32, noise float32) {
	return quantizeBand(q, x, power, root, &lengths.steps[scale&255])
}

// steps has the factors that quantize a band.
type steps struct{ up, down, slope float32 }

// quantizeGo handles eight lines at a time, as the vector code does, so that both add
// up the noise in the same order. For values from 8 up it takes the error for that of
// the straight line through the value, which is close.
func quantizeGo(q []int32, x, power, root []float32, k *steps, most int32, sums *[8]float32) (int32, float32) {
	x, power, root = x[:len(q)], power[:len(q)], root[:len(q)]
	for i := range q {
		u := float32(power[i] * k.up)
		v := min(int32(u+0.4054), 8191)
		q[i] = v
		most = max(most, v)
		var d float32
		if v < 8 {
			d = float32(math.Abs(float64(x[i]))) - float32(tables.large[v&7]*k.down)
		} else {
			d = float32((u - float32(v)) * float32(root[i]*k.slope))
		}
		sums[i&7] += float32(d * d)
	}
	s := sums
	return most, ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}

// candidates is how many scale factors are tried for each band.
const candidates = 16

// choices has what each scale factor would cost, for all bands of a channel.
type choices struct {
	low   [120]int16 // the scale factor of the first candidate
	bits  [120][candidates]float32
	noise [120][candidates]float32 // relative to the threshold
	zero  [120]float32             // the noise without the band
	hiss  [120]bool                // the band can be replaced by noise
}

// prepare tries scale factors around those that search is likely to choose for a
// weight.
func (c *choices) prepare(l *lines, weight float32) {
	var q [1024]int32
	for i, v := range l.spec[:l.start[l.count]] {
		a := math.Abs(float64(v))
		r := math.Sqrt(a)
		l.power[i], l.root[i] = float32(math.Sqrt(a*r)), float32(math.Sqrt(r))
	}
	for b := range l.count {
		lo, hi := l.start[b], l.start[b+1]
		x, p, r := l.spec[lo:hi], l.power[lo:hi], l.root[lo:hi]
		thr := l.thr[b]
		c.zero[b] = l.en[b] / thr * hole
		c.hiss[b] = l.hiss[b]
		var peak float32
		for _, v := range p {
			peak = max(peak, v)
		}
		if peak < 0.5 {
			c.low[b] = -1
			continue
		}
		// The noise of a step s is about s²/12 at small values, more at larger ones.
		var form float32
		for i := range p {
			form += float32(r[i] * r[i])
		}
		// E = (4/3)²·step^(3/2)·|x|^(1/2)/12 for each line, with step = 2^((sf-100)/4)
		// A bit less for each of n lines makes noise 4 times as loud, so at the best
		// place it is near n/(2·ln 2·weight).
		want := min(float64(thr)*float64(hi-lo)/1.39/float64(weight), float64(l.en[b]))
		step := math.Pow(want*6.75/float64(form), 2./3)
		sf := 100 + int(math.Round(4*math.Log2(step))) - candidates/2
		// All lines become zero above this one.
		top := 100 + int(math.Ceil(16./3*math.Log2(float64(peak)/0.5946)))
		sf = min(sf, top-candidates)
		// Values have a limit.
		bottom := 100 + int(math.Ceil(16./3*math.Log2(float64(peak)/8190)))
		sf = min(max(sf, bottom, 0), 255-candidates)
		c.low[b] = int16(sf)
		for i := range candidates {
			most, noise := quantize(q[lo:hi], x, p, r, sf+i)
			n, _ := bitsFor(q[lo:hi], int(most))
			c.bits[b][i], c.noise[b][i] = float32(n), noise/thr
			if most == 0 {
				c.bits[b][i] = 1e9
			}
		}
	}
}

// Instead of a scale factor.
const (
	unused   = 1 << 14
	replaced = 1<<14 + 1 // by noise
)

// near is the largest difference of scale factors whose exact size counts.
const near = 10

// Leaving out a band sounds worse than noise of the same power. Noise in place of
// the band is not as bad.
const (
	hole     = 7
	hissCost = 0.25
)

// never stands for the cost of what is not possible.
const never = 1e30

// searcher has memory for search.
type searcher struct {
	costs [121][256 + 2*near]float32 // before each band, by the last scale factor
	start [121]float32               // before each band, if no scale factor was used
	far   [120]float32               // the most that reaching a scale factor costs
}

// farBits is about the size of a large difference.
const farBits = 15

// search finds the scale factors with the lowest sum of bits and weighted noise.
// Bands without one are left out. It returns the bits.
func (c *choices) search(m *searcher, out *[120]int16, count int, weight float32) float32 {
	lo, hi := 255, 0
	for b := range count {
		out[b] = unused
		if c.hiss[b] && c.skip(b, weight) < weight*c.zero[b] {
			out[b] = replaced
		}
		if c.low[b] >= 0 {
			lo, hi = min(lo, int(c.low[b])), max(hi, int(c.low[b])+candidates-1)
		}
	}
	if lo > hi {
		return 0
	}
	// The state is the last scale factor. A band that is left out keeps it.
	size := hi + 1 - lo
	whole := size + 2*near
	for i := range m.costs[0][:whole] {
		m.costs[0][i] = never
	}
	m.start[0] = 0
	for b := range count {
		cost, next := m.costs[b][:whole], m.costs[b+1][:whole]
		skip := c.skip(b, weight)
		start := m.start[b]
		m.start[b+1] = start + skip
		addTo(next, cost, skip)
		if c.low[b] < 0 {
			continue
		}
		// The best for each candidate: from near ones, or from the start or any.
		at := int(c.low[b]) - lo
		far := start
		if v := lowest(cost) + farBits; v < far {
			far = v
		}
		m.far[b] = far
		relax((*[candidates]float32)(next[near+at:]), (*[candidates + 2*near]float32)(cost[at:]), &c.bits[b], &c.noise[b], weight, far)
	}
	// Go back along the best way, looking for where it came from.
	best, state := m.start[count], -1
	for i, v := range m.costs[count][near : near+size] {
		if v < best {
			best, state = v, i
		}
	}
	bits := float32(0)
	last := -1
	for b := count - 1; b >= 0 && state >= 0; b-- {
		cost := m.costs[b][near : near+size]
		i := state + lo - int(c.low[b])
		if c.low[b] < 0 || i < 0 || i >= candidates || cost[state]+c.skip(b, weight) <= m.costs[b+1][near+state] {
			continue
		}
		out[b] = int16(state + lo)
		bits += c.bits[b][i]
		if last >= 0 {
			bits += float32(lengths.scale[last-state+60])
		}
		last = state
		best, from := m.start[b], -1
		try := func(lo, hi int) {
			for p := lo; p < hi; p++ {
				if v := cost[p] + float32(lengths.scale[state-p+60]); v < best {
					best, from = v, p
				}
			}
		}
		try(max(0, state-near), min(size, state+near+1))
		if best > m.far[b]-farBits {
			try(max(0, state-60), max(0, state-near))
			try(min(size, state+near+1), min(size, state+61))
		}
		state = from
	}
	return bits
}

// skip returns the cost of a band without a scale factor.
func (c *choices) skip(b int, weight float32) float32 {
	v := weight * c.zero[b]
	if c.hiss[b] {
		v = min(v, 4+v*hissCost)
	}
	return v
}

func addToGo(dst, src []float32, v float32) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = src[i] + v
	}
}

// relaxGo lowers the costs of the candidates to those of coming from the cheapest
// scale factor before them.
func relaxGo(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	for i := range next {
		best := far
		for d, n := range &lengths.near {
			if v := cost[i+d] + n; v < best {
				best = v
			}
		}
		best += bits[i] + float32(weight*noise[i])
		if best < next[i] {
			next[i] = best
		}
	}
}

func lowestGo(x []float32, least float32) float32 {
	for _, v := range x {
		if v < least {
			least = v
		}
	}
	return least
}
