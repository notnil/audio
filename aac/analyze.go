package aac

import (
	"math"
)

// spectrumOf makes the spectrum of a block of 2048 samples. Its values are those
// that decoders calculate, before their scale factors: full scale is 32768.
func (f *filterbank) spectrumOf(spec, x []float32, sequence byte, before, shape byte, w *work) {
	n := f.long.Size()
	half := n / 2
	spec, x = spec[:n], x[:2*n]
	if sequence != eightShort {
		left, right := f.longWindow[before], f.longWindow[shape]
		switch sequence {
		case longStart:
			right = f.shortWindow[shape]
		case longStop:
			left = f.shortWindow[before]
		}
		y := w.spec[:n]
		fold(y, x, left, right)
		f.long.Transform(spec, y, w.tmp[:])
		return
	}
	s := n / 8
	for i := range 8 {
		left := f.shortWindow[shape]
		if i == 0 {
			left = f.shortWindow[before]
		}
		y := w.spec[:s]
		fold(y, x[half-s/2+i*s:][:2*s], left, f.shortWindow[shape])
		f.short.Transform(spec[i*s:][:s], y, w.tmp[:])
	}
}

// fold applies the window to a block and lays its outer quarters over the inner
// ones. The slopes can be shorter than half of the block.
func fold(y, x, left, right []float32) {
	n := len(y)
	half := n / 2
	x = x[:2*n]
	const scale = 2 * 32768
	flat := (n - len(left)) / 2
	for i := range half {
		j := n - 1 - i
		var v float32
		if i < flat {
			v = -x[j]
		} else {
			v = float32(x[i]*left[i-flat]) - float32(x[j]*left[len(left)-1-(i-flat)])
		}
		y[half+i] = v * scale
	}
	x = x[n:]
	flat = (n - len(right)) / 2
	for i := range half {
		j := n - 1 - i
		var v float32
		if i < flat {
			v = -x[i]
		} else {
			v = -float32(x[i]*right[len(right)-1-(i-flat)]) - float32(x[j]*right[i-flat])
		}
		y[half-1-i] = v * scale
	}
}

// psychoacoustics has what the model of hearing needs, for one kind of block.
type psychoacoustics struct {
	offsets []uint16
	up      []float32 // how much of the masking of a band reaches the next higher one
	down    []float32 // and the next lower one
	hiss    float32   // the first line where noise may replace sound
	quiet   []float32 // energy of a band that cannot be heard in silence
}

func bark(f float64) float64 {
	return 13*math.Atan(0.00076*f) + 3.5*math.Atan(f*f/7500/7500)
}

func newPsychoacoustics(offsets []uint16, rate, lines int) psychoacoustics {
	p := psychoacoustics{offsets: offsets}
	p.hiss = float32(4000 * 2 * lines / rate)
	n := len(offsets) - 1
	hz := func(line float64) float64 { return line * float64(rate) / 2 / float64(lines) }
	middle := make([]float64, n)
	for i := range n {
		lo, hi := float64(offsets[i]), float64(offsets[i+1])
		middle[i] = bark(hz((lo + hi) / 2))
		// Terhardt's threshold in quiet, where the peak of a full scale sine is 96
		// dB loud.
		f := max(20, hz((lo+hi)/2)) / 1000
		db := 3.64*math.Pow(f, -0.8) - 6.5*math.Exp(-0.6*(f-3.3)*(f-3.3)) + 0.001*math.Pow(f, 4)
		db = min(db, 70)
		sine := 32768. * float64(lines) // the amplitude of a sine in the spectrum
		p.quiet = append(p.quiet, float32(sine*sine/2*math.Pow(10, (db-115)/10)*max(1, (hi-lo)/4)))
	}
	for i := range n {
		up, down := 0., 0.
		if i+1 < n {
			d := middle[i+1] - middle[i]
			up, down = math.Pow(10, -1.5*d), math.Pow(10, -3*d)
		}
		p.up, p.down = append(p.up, float32(up)), append(p.down, float32(down))
	}
	return p
}

// attackDetector finds sudden sounds, which need short blocks.
type attackDetector struct {
	x1, y1  float32 // state of the high-pass filter
	average float32
}

// find looks at the next 1024 samples. It returns the energy of each eighth.
func (a *attackDetector) find(x []float32) (attack bool) {
	x1, y1 := a.x1, a.y1
	for i := range 8 {
		var e float32
		for _, v := range x[i*128:][:128] {
			y := float32(0.7548*(v-x1)) + float32(0.5095*y1)
			x1, y1 = v, y
			e += float32(y * y)
		}
		if e > 10*a.average && e > 128*1e-7 {
			attack = true
		}
		a.average = max(float32(0.7*a.average)+float32(0.3*e), 0)
	}
	a.x1, a.y1 = x1, y1
	return attack
}

// lines is the spectrum of a channel with its bands. Those of short blocks are in
// the order of the bitstream: by group, band and window.
type lines struct {
	info
	spec  [1024]float32
	power [1024]float32 // the absolute value to the power of 3/4
	root  [1024]float32 // the fourth root of it
	start [121]int16    // the lines of each band, for all groups
	count int           // number of bands in all groups
	en    [120]float32
	thr   [120]float32
	hiss  [120]bool // the band sounds like noise
	tns   tnsChoice
}

type tnsChoice struct {
	used   bool
	order  int
	codes  [12]int8
	coefs  [12]float32
	bottom int // first band
}

// arrange puts the lines of short blocks in order and finds where bands start.
func (l *lines) arrange(spec []float32) {
	l.count = 0
	at := 0
	window := 0
	for g := range l.groups {
		for b := range l.bands {
			l.start[l.count] = int16(at)
			l.count++
			lo, hi := int(l.offsets[b]), int(l.offsets[b+1])
			for w := range l.size[g] {
				at += copy(l.spec[at:], spec[(window+w)*128+lo:(window+w)*128+hi])
			}
		}
		window += l.size[g]
	}
	l.start[l.count] = int16(at)
	clear(l.spec[at:])
}

func (l *lines) energies() {
	for b := range l.count {
		var e float32
		for _, v := range l.spec[l.start[b]:l.start[b+1]] {
			e += float32(v * v)
		}
		l.en[b] = e
	}
}

// tonality returns 1 for bands with a single tone and 0 for noise, from how uneven
// the lines are.
func tonality(x []float32, e float32) float32 {
	if len(x) < 4 || e <= 0 {
		return 0.5
	}
	// The mean of the roots of the energies against the root of the mean.
	var sum float32
	for _, v := range x {
		sum += float32(math.Sqrt(math.Abs(float64(v))))
	}
	n := float32(len(x))
	mean := sum / n
	mean *= mean
	flat := float32(mean*mean) * n / e
	// Noise has 0.46 on average and a tone nearly 1/n.
	return min(max((0.45-flat)/0.35, 0), 1)
}

// thresholds finds how much noise the bands can hide, relative to each other. The
// rate control finds the right level. Louder bands hide noise in those next to
// them.
func (l *lines) thresholds(p *psychoacoustics) {
	for g := range l.groups {
		en, thr := l.en[g*l.bands:][:l.bands], l.thr[g*l.bands:][:l.bands]
		for b, e := range en {
			i := g*l.bands + b
			t := tonality(l.spec[l.start[i]:l.start[i+1]], e)
			l.hiss[i] = t < 0.25 && float32(p.offsets[b]) >= p.hiss
			thr[b] = e
		}
		for b := 1; b < len(thr); b++ {
			thr[b] = max(thr[b], thr[b-1]*p.up[b-1])
		}
		for b := len(thr) - 2; b >= 0; b-- {
			thr[b] = max(thr[b], thr[b+1]*p.down[b])
		}
		for b := range thr {
			thr[b] = max(thr[b], p.quiet[b]*float32(l.size[g]))
		}
	}
}

// predict looks for a filter that shapes the noise in time like the sound.
func (t *tnsChoice) choose(a, b *lines, limits *bands, rate int) {
	*t = tnsChoice{}
	n := min(limits.tnsLong, a.bands)
	bottom := 0
	for bottom < n && int(a.offsets[bottom])*rate/2048 < 1300 {
		bottom++
	}
	if n-bottom < 4 {
		return
	}
	const order = 8
	var r [order + 1]float64
	var y [1024]float32
	for _, l := range []*lines{a, b} {
		if l == nil {
			continue
		}
		// Make the bands equally loud, so that all of them count.
		x := y[:0]
		var last float32
		for i := bottom; i < n; i++ {
			lo, hi := int(l.offsets[i]), int(l.offsets[i+1])
			g := float32(1 / math.Sqrt(float64(l.en[i])/float64(hi-lo)+1))
			if last == 0 {
				last = g
			}
			for j, v := range l.spec[lo:hi] {
				f := float32(j) / float32(hi-lo)
				x = append(x, v*(last+(g-last)*f))
			}
			last = g
		}
		for k := range r {
			var s float32
			for i := k; i < len(x); i++ {
				s += float32(x[i] * x[i-k])
			}
			r[k] += float64(s)
		}
	}
	if r[0] <= 0 {
		return
	}
	// Levinson's recursion.
	var c [order + 1]float64
	e := r[0] * 1.0001
	var k [order]float64
	for i := 1; i <= order; i++ {
		s := r[i]
		for j := 1; j < i; j++ {
			s += c[j] * r[i-j]
		}
		q := -s / e
		k[i-1] = q
		p := c
		for j := 1; j < i; j++ {
			c[j] = p[j] + q*p[i-j]
		}
		c[i] = q
		e *= 1 - q*q
	}
	if r[0]/e < 1.5 {
		return
	}
	t.used, t.bottom = true, bottom
	var f [order + 1]float32
	for i, v := range k {
		half := 7.5
		if v < 0 {
			half = 8.5
		}
		q := int(math.Round(math.Asin(min(max(v, -1), 1)) * half * 2 / math.Pi))
		q = min(max(q, -8), 7)
		t.codes[i] = int8(q)
		if q != 0 {
			t.order = i + 1
		}
		w := tnsCoefs[1][q+8]
		p := f
		for j := 1; j <= i; j++ {
			f[j] = p[j] + float32(w*p[i+1-j])
		}
		f[i+1] = w
	}
	copy(t.coefs[:], f[1:])
	t.used = t.order > 0
}

// apply filters the spectrum.
func (l *lines) predict(t *tnsChoice, limits *bands) {
	l.tns = *t
	if !t.used {
		return
	}
	x := l.spec[l.offsets[t.bottom]:l.offsets[min(limits.tnsLong, l.bands)]]
	for i := len(x) - 1; i >= 0; i-- {
		v := x[i]
		for j := range min(t.order, i) {
			v += float32(t.coefs[j] * x[i-1-j])
		}
		x[i] = v
	}
}
