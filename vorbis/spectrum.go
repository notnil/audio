package vorbis

import (
	"math"
	mathbits "math/bits"

	"github.com/notnil/audio/internal/dct"
	"github.com/notnil/audio/internal/rate"
)

// block is a part of the sound that becomes a packet.
type block struct {
	size     int   // 0 for short, 1 for long
	before   int   // size of the block before
	after    int   // and of the next one
	at       int64 // its middle
	channels []*channel
	kinds    []parts // for the pairs and then the singles
	weight   float32 // of noise against bits
	curve    rate.Curve
	data     bitWriter
}

// channel is the spectrum of a channel.
type channel struct {
	x      [2048]float32
	en     [maxPosts]float32
	thr    [maxPosts]float32
	silent bool
	codes  [maxPosts]int32 // of the floor
	step   [2048]float32   // from line to line
	cost   [2048]float32   // of noise with a power of 1
}

// parts is the residue of a pair or a single channel.
type parts struct {
	silent bool
	class  []uint8
	values []int32
}

// analyze fills the spectra. X has the samples of each channel, from the start of the block on.
func (b *block) analyze(t *tables, x [][]float32, tmp *[3][4096]float32) {
	l := &t.layouts[b.size]
	left, right := t.layouts[min(b.size, b.before)].window, t.layouts[min(b.size, b.after)].window
	y := tmp[0][:l.n]
	b.curve = rate.Curve{}
	for i, c := range b.channels {
		dct.Fold(y, x[i][:2*l.n], left, right, 2/float32(l.n))
		bank(l.n).plan.Transform(c.x[:l.n], y, tmp[1][:])
		c.silent = true
		for j := range len(l.edges) - 1 {
			var e float32
			for _, v := range c.x[l.edges[j]:l.edges[j+1]] {
				e += float32(v * v)
			}
			c.en[j] = e
			if e > 1e-13 {
				c.silent = false
			}
		}
		bands := len(l.edges) - 1
		l.ears.thresholds(c.thr[:bands], c.en[:bands])
		c.guess(l, &b.curve, float32(l.n)/float32(t.layouts[1].n))
	}
}

// guess adds up about how many bits a channel needs for each weight of the rate control.
func (c *channel) guess(l *layout, curve *rate.Curve, scale float32) {
	if c.silent {
		return
	}
	for j := range len(l.edges) - 1 {
		width := float32(l.edges[j+1] - l.edges[j])
		// Relative to the square of a step, for a weight of 1.
		energy := c.en[j] / float32(float32(width*8.63)*c.thr[j]) * scale
		for k := range curve {
			if e := energy * rate.Weight(k); e > 0.03 {
				e = max(e, 1./3) // as fit does
				curve[k] += float32(float32(width*0.5) * float32(math.Log2(float64(1+float32(6*e)))))
			}
		}
	}
}

// fit chooses the floor, which is the distance of the steps for each line, for a weight of
// noise against bits.
func (c *channel) fit(l *layout, weight float32) {
	f := l.floor
	bands := len(l.edges) - 1
	var want [maxPosts]float64
	var care [maxPosts]bool
	// The last class cannot store more steps than this for the loudest line.
	var peaks [maxPosts + 2]float32
	for j := range bands {
		for _, v := range c.x[l.edges[j]:l.edges[j+1]] {
			peaks[j+1] = max(peaks[j+1], v, -v)
		}
	}
	for j := range bands {
		i := l.order[j]
		least := float64(max(peaks[j], peaks[j+1], peaks[j+2])) / (mostValue / 2 * 0.8)
		square := max(8.63*float64(c.thr[j])/float64(weight), least*least)
		// Noise that is weaker than the steps would vanish. Smaller steps keep some of it.
		if mean := float64(c.en[j]) / float64(l.edges[j+1]-l.edges[j]); mean > 0.03*square {
			square = min(square, mean*3)
		}
		want[i] = (10*math.Log10(square)/0.546878 + 255) / multiplier
		width := float64(l.edges[j+1] - l.edges[j])
		care[i] = float64(c.en[j]) > 0.03*square*width
		g := weight / c.thr[j]
		for k := l.edges[j]; k < l.edges[j+1]; k++ {
			c.cost[k] = g
		}
	}
	want[1] = want[l.order[bands-1]]
	most := ranges[f.multiplier]
	var y [maxPosts]int
	clamp := func(v float64) int { return min(max(int(math.Round(v)), 0), most-1) }
	y[0], y[1] = clamp(want[0]), clamp(want[1])
	c.codes[0], c.codes[1] = int32(y[0]), int32(y[1])
	for i := 2; i < len(f.x); i++ {
		lo, hi := f.near[i][0], f.near[i][1]
		guess := between(f.x[lo], f.x[hi], y[lo], y[hi], f.x[i])
		c.codes[i], y[i] = 0, guess
		if !care[i] || math.Abs(want[i]-float64(guess)) <= 0.5 {
			continue
		}
		v := clamp(want[i])
		c.codes[i], y[i] = int32(difference(v, guess, most)), v
	}
	var s shape
	s.y = c.codes
	f.resolve(&s)
	step := c.step[:l.limit]
	for i := range step {
		step[i] = 1
	}
	f.apply(step, &s, l.limit)
}

// difference returns the code for a height that a line would put elsewhere. It is the opposite of
// what resolve does.
func difference(v, guess, most int) int {
	up, down := most-guess, guess
	d := v - guess
	near := min(up, down)
	switch {
	case d >= 0 && d < near:
		return 2 * d
	case d >= 0:
		return d + down
	case -d <= near:
		return -2*d - 1
	}
	return -d + up - 1
}

// bitsOf returns how many bits a class needs for a part.
func (b *lineBooks) bitsOf(c int, v *[partial]int32) int {
	n := 0
	x := *v
	for _, k := range b.stages[c] {
		m := int32(2*k.most + 1)
		for i := 0; i < partial; i += k.size {
			at, unit := int32(0), int32(1)
			for j := i; j < i+k.size; j++ {
				d := x[j]
				if k.step > 1 {
					d = nearest(d, int32(k.step), int32(k.most))
					x[j] -= d * int32(k.step)
				}
				at += (d + int32(k.most)) * unit
				unit *= m
			}
			n += int(k.lengths[at])
			if k.lengths[at] == 0 {
				n += 40
			}
		}
	}
	return n
}

// nearest divides by a step and rounds.
func nearest(v, step, most int32) int32 {
	d := (v + step/2 + step*4096) / step
	return min(max(d-4096, -most), most)
}

var reaches = func() (t [16]int32) {
	for c := range classSpecs {
		t[c] = int32(reach(c))
	}
	return t
}()

// choose finds the cheapest class.
func (b *lineBooks) choose(v *[partial]int32) (class int, bits float32) {
	most := int32(0)
	for _, x := range v {
		most = max(most, x, -x)
	}
	if most == 0 {
		return 0, b.class[0]
	}
	bits = 1e9
	seen := 0
	for c := 1; c < len(classSpecs) && seen < 4; c++ {
		if reaches[c] < most {
			continue
		}
		seen++
		if n := float32(b.bitsOf(c, v)) + b.class[c]; n < bits {
			class, bits = c, n
		}
	}
	return class, bits
}

// couple turns two values into magnitude and angle.
func couple(l, r int32) (m, a int32) {
	if max(l, -l) > max(r, -r) {
		if l > 0 {
			return l, l - r
		}
		return l, r - l
	}
	if r > 0 {
		return r, l - r
	}
	return r, r - l
}

const mostValue = 900 // half of what the last class can store, as angles are twice as large

// quantize fills the parts of a pair, whose lines come in turns, or of one channel.
func (p *parts) quantize(l *layout, books *lineBooks, list []*channel, care float32) {
	n := len(list)
	p.class, p.values = p.class[:0], p.values[:0]
	p.silent = true
	for _, c := range list {
		if !c.silent {
			p.silent = false
		}
	}
	if p.silent {
		return
	}
	lines := partial / n
	first, second := list[0], list[n-1]
	if first.silent {
		first = second
	} else if second.silent {
		second = first // so that the angles are zero
	}
	for at := 0; at < l.limit; at += lines {
		var t trial
		if n == 1 {
			for i := range partial {
				t.x[i], t.step[i], t.cost[i] = first.x[at+i], first.step[at+i], first.cost[at+i]
			}
		} else {
			for i := range lines {
				t.x[2*i], t.step[2*i], t.cost[2*i] = first.x[at+i], first.step[at+i], first.cost[at+i]
				t.x[2*i+1], t.step[2*i+1], t.cost[2*i+1] = second.x[at+i], second.step[at+i], second.cost[at+i]
			}
		}
		t.start(books)
		t.round(books, n == 2)
		if phase := l.phase[at/lines] * care; n == 2 && phase < 1 && first != second {
			t.join(books, phase)
		}
		p.class = append(p.class, uint8(t.class))
		p.values = append(p.values, t.best[:]...)
	}
}

// trial looks for the best way to store a part.
type trial struct {
	x, step, cost [partial]float32
	scaled        [partial]float32 // x in steps
	class         int
	least         float32 // bits and noise of the best way so far
	best          [partial]int32
}

const (
	hole     = 14   // leaving out sound is worse than noise of the same power
	rounding = 0.42 // large values cost more bits than small ones
)

// start considers zeros.
func (t *trial) start(books *lineBooks) {
	power := float32(0)
	for i, x := range t.x {
		t.scaled[i] = x / t.step[i]
		power += float32(float32(x*x) * t.cost[i])
	}
	t.least = float32(power*hole) + books.class[0]
}

// round considers the nearest values.
func (t *trial) round(books *lineBooks, pairs bool) {
	var q [partial]int32
	noise := float32(0)
	any := int32(0)
	for i, u := range t.scaled {
		v := steps(u)
		d := float32((u - float32(v)) * t.step[i])
		noise += float32(float32(d*d) * t.cost[i])
		q[i] = v
		any |= v
	}
	if any == 0 {
		return
	}
	if pairs {
		for i := 0; i < partial; i += 2 {
			q[i], q[i+1] = couple(q[i], q[i+1])
		}
	}
	t.offer(books, &q, noise)
}

// steps rounds a value.
func steps(u float32) int32 {
	v := min(int32(float32(math.Abs(float64(u)))+rounding), mostValue/2)
	if u < 0 {
		return -v
	}
	return v
}

// join considers the same values for both channels, although their phases differ, which
// matters little at high frequencies. The floors still make them as loud as they are.
func (t *trial) join(books *lineBooks, phase float32) {
	var mid, both float32
	for i := 0; i < partial; i += 2 {
		a, b := t.scaled[i], t.scaled[i+1]
		mid += float32((a+b)*(a+b)) / 2
		both += float32(a*a) + float32(b*b)
	}
	// The sum of the channels is weaker than they are. This is a compromise between the
	// power of the channels and that of their sum.
	gain := float32(math.Sqrt(math.Sqrt(float64(both/max(mid, both/2))))) / 2
	var q [partial]int32
	noise := float32(0)
	any := int32(0)
	for i := 0; i < partial; i += 2 {
		u := float32((t.scaled[i] + t.scaled[i+1]) * gain)
		v := steps(u)
		for j := i; j < i+2; j++ {
			d, e := float32((u-float32(v))*t.step[j]), t.x[j]-float32(u*t.step[j])
			noise += float32((float32(d*d) + float32(phase*float32(e*e))) * t.cost[j])
		}
		q[i] = v
		any |= v
	}
	if any != 0 {
		t.offer(books, &q, noise)
	}
}

// offer takes values if they are better than the best so far.
func (t *trial) offer(books *lineBooks, q *[partial]int32, noise float32) {
	if class, bits := books.choose(q); bits+noise < t.least {
		t.class, t.least, t.best = class, bits+noise, *q
	}
}

// encode makes the packet.
func (b *block) encode(t *tables) {
	l := &t.layouts[b.size]
	w := &b.data
	w.reset()
	w.write(0, 1)
	w.write(uint32(b.size), 1)
	if b.size == 1 {
		w.write(uint32(b.before), 1)
		w.write(uint32(b.after), 1)
	}
	for _, c := range b.channels {
		if !c.silent {
			c.fit(l, b.weight*float32(l.n)/float32(t.layouts[1].n))
		}
		c.write(w, l)
	}
	care := max(1, b.weight/1500) // about phases, more at high bitrates
	for i, p := range t.pairs {
		k := &b.kinds[i]
		k.quantize(l, t.lines[0], []*channel{b.channels[p[0]], b.channels[p[1]]}, care)
		writeResidue(w, t.lines[0], []*parts{k})
	}
	if len(t.singles) > 0 {
		var list []*parts
		for i, c := range t.singles {
			k := &b.kinds[len(t.pairs)+i]
			k.quantize(l, t.lines[1], []*channel{b.channels[c]}, 1)
			list = append(list, k)
		}
		writeResidue(w, t.lines[1], list)
	}
}

// write writes the floor.
func (c *channel) write(w *bitWriter, l *layout) {
	w.flag(!c.silent)
	if c.silent {
		return
	}
	f := l.floor
	width := mathbits.Len(uint(ranges[f.multiplier] - 1))
	w.write(uint32(c.codes[0]), width)
	w.write(uint32(c.codes[1]), width)
	for i := 2; i < len(f.x); i += 3 {
		kinds := 0
		for j, v := range c.codes[i : i+3] {
			kinds |= kindOf(int(v)) << (2 * j)
		}
		l.master.put(w, kinds)
		for _, v := range c.codes[i : i+3] {
			if k := kindOf(int(v)); k > 0 {
				l.height[k].put(w, int(v))
			}
		}
	}
}

// kindOf returns which codebook a difference of heights needs.
func kindOf(v int) int {
	for k := range heightLimits {
		if v <= heightLimits[k] {
			return k
		}
	}
	panic("too high")
}

func writeResidue(w *bitWriter, b *lineBooks, list []*parts) {
	var loud []*parts
	passes := 1
	for _, p := range list {
		if !p.silent {
			loud = append(loud, p)
			for _, c := range p.class {
				passes = max(passes, len(classSpecs[c]))
			}
		}
	}
	if len(loud) == 0 {
		return
	}
	n := len(loud[0].class)
	for pass := range passes {
		for at := range n {
			if pass == 0 && at%group == 0 {
				for _, p := range loud {
					v := 0
					for i := range group {
						v *= len(classSpecs)
						if at+i < n {
							v += int(p.class[at+i])
						}
					}
					b.classes.put(w, v)
				}
			}
			for _, p := range loud {
				stages := b.stages[p.class[at]]
				if pass >= len(stages) {
					continue
				}
				stages[pass].putAll(w, p.values[at*partial:][:partial])
			}
		}
	}
}

// putAll writes values, and leaves in them what the next stage has to add.
func (b *book) putAll(w *bitWriter, v []int32) {
	m := int32(2*b.most + 1)
	for i := 0; i < len(v); i += b.size {
		at, unit := int32(0), int32(1)
		for j := i; j < i+b.size; j++ {
			d := v[j]
			if b.step > 1 {
				d = nearest(d, int32(b.step), int32(b.most))
				v[j] -= d * int32(b.step)
			}
			at += (d + int32(b.most)) * unit
			unit *= m
		}
		b.put(w, int(at))
	}
}
