package aac

import (
	"math"
	"sync"

	"github.com/notnil/audio/internal/dct"
)

// filterbank has what is needed to turn spectra into samples, for one length of
// frames.
type filterbank struct {
	long, short *dct.Plan
	// The rising halves of the windows: the sine, and that of Kaiser and Bessel.
	longWindow, shortWindow [2][]float32
}

var filterbanks = [2]func() *filterbank{
	sync.OnceValue(func() *filterbank { return newFilterbank(1024) }),
	sync.OnceValue(func() *filterbank { return newFilterbank(960) }),
}

func newFilterbank(n int) *filterbank {
	return &filterbank{
		long: dct.New(n), short: dct.New(n / 8),
		longWindow:  [2][]float32{sine(n), kaiser(n, 4)},
		shortWindow: [2][]float32{sine(n / 8), kaiser(n/8, 6)},
	}
}

func sine(n int) []float32 {
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(math.Sin(math.Pi * (float64(i) + 0.5) / float64(2*n)))
	}
	return w
}

func kaiser(n int, alpha float64) []float32 {
	bessel := func(x float64) float64 {
		sum, t := 1.0, 1.0
		for k := 1.0; t > sum*1e-18; k++ {
			t *= (x / 2 / k) * (x / 2 / k)
			sum += t
		}
		return sum
	}
	sums := make([]float64, n+1)
	total := 0.0
	for i := range sums {
		r := 4*float64(i)/float64(n)/2 - 1
		total += bessel(math.Pi * alpha * math.Sqrt(max(0, 1-r*r)))
		sums[i] = total
	}
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(math.Sqrt(sums[i] / total))
	}
	return w
}

// Window sequences.
const (
	onlyLong = iota
	longStart
	eightShort
	longStop
)

// tail is what a channel keeps between frames: the second half of the last block
// before its window, of which the rest is a mirror image. Behind short blocks its
// start is finished samples.
type tail struct {
	samples [512]float32
	shape   byte // of the last window
}

// work is memory for synthesize.
type work struct {
	spec, tmp [2048]float32
}

// synthesize turns the spectrum of a frame into samples.
func (f *filterbank) synthesize(out, spec []float32, sequence, shape byte, t *tail, w *work) {
	n := f.long.Size()
	half := n / 2
	out, spec = out[:n], spec[:n]
	samples := t.samples[:half]
	before := t.shape
	t.shape = shape
	if sequence != eightShort {
		y := w.spec[:n]
		f.long.Transform(y, spec, w.tmp[:])
		slope := f.longWindow[before]
		if sequence == longStop {
			slope = f.shortWindow[before]
		}
		flat := (n - len(slope)) / 2
		copy(out, samples[:flat])
		overlap(out[flat:n-flat], samples[flat:], y[half+flat:], slope)
		for i := range flat {
			out[n-1-i] = -y[half+i]
		}
		mirror(samples, y[:half])
		return
	}
	s := n / 8
	flat := half - s/2
	var long [512 + 1024]float32
	copy(long[:], samples[:flat])
	last := samples[flat:]
	y := w.spec[:n]
	for i := range 8 {
		b := y[i*s:][:s]
		f.short.Transform(b, spec[i*s:][:s], w.tmp[:])
		slope := f.shortWindow[shape]
		if i == 0 {
			slope = f.shortWindow[before]
		}
		overlap(long[flat+i*s:][:s], last, b[s/2:], slope)
		mirror(last, b[:s/2])
	}
	copy(out, long[:n])
	copy(samples[:flat], long[n:])
}

// overlapGo joins the mirrored halves of two blocks where one fades into the other.
// Out and w have twice the length of the others.
func overlapGo(out, a, b, w []float32, from int) {
	n := len(w) / 2
	a, b = a[:n], b[:n]
	out, w = out[:2*n], w[:2*n]
	for i := from; i < n; i++ {
		j := 2*n - 1 - i
		out[i] = float32(a[i]*w[j]) + float32(b[i]*w[i])
		out[j] = float32(a[i]*w[i]) - float32(b[i]*w[j])
	}
}

// mirrorGo sets dst to src backward with the opposite sign.
func mirrorGo(dst, src []float32, from int) {
	n := len(dst)
	src = src[:n]
	for i := from; i < n; i++ {
		dst[i] = -src[n-1-i]
	}
}
