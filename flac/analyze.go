package flac

import (
	"math"
	"math/bits"
)

// maxOrder is the largest order of a predictor that the encoder uses.
const maxOrder = 32

// window returns a window that is flat in the middle, with slopes that take a
// share of its length. The rest of the n values is zero.
func window(n, from, to int, slope float64) []float64 {
	w := make([]float64, n)
	size := to - from
	half := int(slope * float64(size) / 2)
	for i := from; i < to; i++ {
		w[i] = 1
	}
	for i := range half {
		v := 0.5 - 0.5*math.Cos(math.Pi*(float64(i)+0.5)/float64(half))
		w[from+i] = v
		w[to-1-i] = v
	}
	return w
}

// hollow returns a window that leaves out a part in the middle.
func hollow(n, from, to int, slope float64) []float64 {
	w := window(n, 0, n, slope)
	for i, v := range window(n, from, to, slope) {
		w[i] -= v
	}
	return w
}

func applyWindowGo(dst []float64, x []int32, w []float64) {
	x, w = x[:len(dst)], w[:len(dst)]
	for i := range dst {
		dst[i] = float64(x[i]) * w[i]
	}
}

// levinson finds the predictors of all orders up to len(r)-1 from the
// correlation. The one of order n is in coefs[n-1], and errs[n] is what remains
// of the energy r[0]. It returns the largest order that makes sense.
func levinson(r []float64, coefs *[maxOrder][maxOrder]float64, errs *[maxOrder + 1]float64) int {
	errs[0] = r[0]
	e := r[0]
	var c [maxOrder]float64
	for n := 1; n < len(r); n++ {
		k := r[n]
		for j := range n - 1 {
			k -= float64(c[j] * r[n-1-j])
		}
		if e <= 0 {
			return n - 1
		}
		k /= e
		for i, j := 0, n-2; i <= j; i, j = i+1, j-1 {
			a, b := c[i], c[j]
			c[i] = a - float64(k*b)
			c[j] = b - float64(k*a)
		}
		c[n-1] = k
		e *= 1 - float64(k*k)
		if !(e >= 0) || math.Abs(k) >= 1 {
			return n - 1
		}
		copy(coefs[n-1][:], c[:n])
		errs[n] = e
	}
	return len(r) - 1
}

// expectedBits estimates the size of a residual from its energy, for samples
// whose distribution is that of Laplace. What every sample takes anyway is left out, so it can be
// negative.
func expectedBits(energy float64, n int) float64 {
	v := energy * (0.5 * math.Ln2 * math.Ln2) / float64(n)
	return 0.5 * log2(max(v, 1./16)) * float64(n)
}

// log2 is a fast logarithm that has the same result on all processors.
func log2(v float64) float64 {
	frac, exp := math.Frexp(v)
	// A quotient of polynomials in the distance from the middle of the range.
	const root = math.Sqrt2 / 2
	z := (frac - root) / (frac + root)
	z2 := float64(z * z)
	p := float64(2.885390081777927 + float64(z2*float64(0.961796693925976+float64(z2*float64(0.577078016355585+float64(z2*0.412198583111132))))))
	return float64(exp) - 0.5 + float64(z*p)
}

// quantize rounds a predictor to integers of a number of bits.
func quantize(dst []int32, c []float64, precision uint) (shift uint, ok bool) {
	largest := 0.0
	for _, v := range c {
		largest = max(largest, math.Abs(v))
	}
	if !(largest > 0) || math.IsInf(largest, 0) {
		return 0, false
	}
	_, exp := math.Frexp(largest)
	n := int(precision) - 1 - exp
	if n < 0 {
		return 0, false // the format has no shift in the other direction
	}
	n = min(n, 15)
	scale := float64(uint32(1) << n)
	limit := float64(uint32(1)<<(precision-1)) - 1
	rest := 0.0
	for i, v := range c {
		rest += float64(v * scale)
		q := math.RoundToEven(min(max(rest, -limit-1), limit))
		dst[i] = int32(q)
		rest -= q
	}
	return uint(n), true
}

// coefBits returns the precision for the coefficients of predictors.
func coefBits(size uint, n int) uint {
	switch {
	case size < 16:
		return max(5, 2+size/2)
	case size <= 17:
		return uint(min(max(bits.Len(uint((n-1)/192))+7, 7), 13))
	case n <= 384:
		return 13
	case n <= 1152:
		return 14
	}
	return 15
}

// raise returns a higher precision for a predictor if that should save more bits than it takes. The
// samples have an energy, of which the exact predictor leaves some.
func raise(c []float64, precision uint, energy, left float64, n int) uint {
	largest := 0.0
	for _, v := range c {
		largest = max(largest, math.Abs(v))
	}
	_, exp := math.Frexp(largest)
	best, least := precision, math.Inf(1)
	for p := precision; p <= 15; p++ {
		// Rounding a coefficient adds an error with the energy of the samples times its square.
		shift := min(int(p)-1-exp, 15)
		noise := float64(energy*float64(len(c))) * math.Ldexp(1./12, -2*shift)
		if bits := 0.5*float64(n)*log2(1+noise/left) + float64(len(c)*int(p)); bits < least {
			best, least = p, bits
		}
	}
	return best
}

// predictGo writes the differences between the samples from order on and their
// prediction to dst.
func predictGo(dst, x, coefs []int32, shift uint) {
	order := len(coefs)
	for i := order; i < len(x); i++ {
		past := x[i-order : i]
		var sum int64
		for j, c := range coefs {
			sum += int64(c) * int64(past[order-1-j])
		}
		dst[i] = x[i] - int32(sum>>(shift&63))
	}
}

// predictChecked is predict for samples whose differences may not fit. It
// reports if they do.
func predictChecked(dst, x, coefs []int32, shift uint) bool {
	order := len(coefs)
	for i := order; i < len(x); i++ {
		var sum int64
		for j, c := range coefs {
			sum += int64(c) * int64(x[i-1-j])
		}
		d := int64(x[i]) - sum>>(shift&63)
		if d <= math.MinInt32 || d > math.MaxInt32 {
			return false
		}
		dst[i] = int32(d)
	}
	return true
}

// fits reports if the differences from a prediction of samples with a number of
// bits always fit 32 bits, and if so do all sums.
func fits(coefs []int32, shift, size uint) (differences, sums bool) {
	total := int64(0)
	for _, c := range coefs {
		total += max(int64(c), -int64(c))
	}
	peak := int64(1) << (size - 1)
	return total*peak>>shift+peak < 1<<31, total*peak < 1<<31
}

// fixedSumsGo returns the sums of the absolute differences from the fixed
// predictors, from the fifth sample on.
func fixedSumsGo(x []int32) (s [5]uint64) {
	for i := 4; i < len(x); i++ {
		a, b, c, d, e := int64(x[i]), int64(x[i-1]), int64(x[i-2]), int64(x[i-3]), int64(x[i-4])
		s[0] += uint64(max(a, -a))
		v := a - b
		s[1] += uint64(max(v, -v))
		v = a - 2*b + c
		s[2] += uint64(max(v, -v))
		v = a - 3*b + 3*c - d
		s[3] += uint64(max(v, -v))
		v = a - 4*b + 6*c - 4*d + e
		s[4] += uint64(max(v, -v))
	}
	return s
}

func fold(v int32) uint32 { return uint32(v<<1) ^ uint32(v>>31) }

// foldSums adds up the values of partitions in the form that Rice codes have.
// The first one is shorter, as the residual starts behind the order.
func foldSums(dst []uint64, res []int32, size, order int) {
	foldShiftSums(dst, res, size, order, 0)
}

// foldShiftSumsGo adds up only the parts of the values that codes with the
// parameter k store as zeros.
func foldShiftSumsGo(dst []uint64, res []int32, size, order int, k uint) {
	lo := order
	for p := range dst {
		hi := (p + 1) * size
		var s uint64
		for _, v := range res[lo:hi] {
			s += uint64(fold(v) >> (k & 31))
		}
		dst[p] = s
		lo = hi
	}
}
