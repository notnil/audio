// Package quant quantizes spectra the way that MP3 and AAC share: values are to the power of
// 4/3, times a step.
package quant

import "math"

// Most is the largest value.
const Most = 8191

// small has the numbers up to 7 to the power of 4/3.
var small = func() (t [8]float32) {
	for i := range t {
		t[i] = float32(math.Pow(float64(i), 4./3))
	}
	return t
}()

// Step has the factors that quantize a band.
type Step struct{ up, down, slope float32 }

// NewStep returns the factors for a step of 2^(quarters/4).
func NewStep(quarters int) Step {
	return Step{
		up:    float32(math.Exp2(float64(-quarters) * 3 / 16)),
		down:  float32(math.Exp2(float64(quarters) / 4)),
		slope: float32(math.Exp2(float64(quarters)*3/16) * 4 / 3),
	}
}

// Prepare sets power to the absolute values of x to the power of 3/4, and root to their fourth
// roots.
func Prepare(power, root, x []float32) {
	power, root = power[:len(x)], root[:len(x)]
	for i, v := range x {
		a := math.Abs(float64(v))
		r := math.Sqrt(a)
		power[i], root[i] = float32(math.Sqrt(a*r)), float32(math.Sqrt(r))
	}
}

// bandGo handles eight lines at a time, as the vector code does, so that both add
// up the noise in the same order. For values from 8 up it takes the error for that of
// the straight line through the value, which is close.
func bandGo(q []int32, x, power, root []float32, k *Step, most int32, sums *[8]float32) (int32, float32) {
	x, power, root = x[:len(q)], power[:len(q)], root[:len(q)]
	for i := range q {
		u := float32(power[i] * k.up)
		v := min(int32(u+0.4054), Most)
		q[i] = v
		most = max(most, v)
		var d float32
		if v < 8 {
			d = float32(math.Abs(float64(x[i]))) - float32(small[v&7]*k.down)
		} else {
			d = float32((u - float32(v)) * float32(root[i]*k.slope))
		}
		sums[i&7] += float32(d * d)
	}
	s := sums
	return most, ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}
