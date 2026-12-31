// Package quant quantizes spectra the way that MP3 and AAC share: values are to the power of
// 4/3, times a step.
package quant

import "math"

// Most is the largest value.
const Most = 8191

// Small has the numbers up to 7 to the power of 4/3.
var Small = func() (t [8]float32) {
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

// Parts returns what values to the power of 3/4 are multiplied with to quantize them, what those to the power of
// 4/3 are multiplied with, and the slope of the result, which counts times the fourth root.
func (s Step) Parts() (up, down, slope float32) { return s.up, s.down, s.slope }

// prepareGo takes tiny numbers for a larger one, as those with few digits are slow.
func prepareGo(power, root, x []float32) {
	power, root = power[:len(x)], root[:len(x)]
	for i, v := range x {
		a := max(float32(math.Abs(float64(v))), tiny)
		r := float32(math.Sqrt(float64(a)))
		power[i], root[i] = float32(math.Sqrt(float64(float32(a*r)))), float32(math.Sqrt(float64(r)))
	}
}

const tiny = 1e-20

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
			d = float32(math.Abs(float64(x[i]))) - float32(Small[v&7]*k.down)
		} else {
			d = float32((u - float32(v)) * float32(root[i]*k.slope))
		}
		sums[i&7] += float32(d * d)
	}
	return most, addUp(sums)
}

// highPass is a filter that leaves high frequencies: a difference from the sample before, with
// what is left of earlier ones fading.
var highPass = func() (t [9]float32) {
	for i, v := 0, 0.7548; i < 8; i, v = i+1, v*0.5095 {
		t[i] += float32(v)
		t[i+1] -= float32(v)
	}
	return t
}()

// loudnessGo returns the energy of the high frequencies in x. Its first 8 samples only count for
// those after them, and the number of the others is a multiple of 8.
func loudnessGo(x []float32) float32 {
	var sums [8]float32
	for i := 8; i < len(x); i++ {
		var y float32
		for k, w := range &highPass {
			y += float32(x[i-k] * w)
		}
		sums[i&7] += float32(y * y)
	}
	return addUp(&sums)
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

func addUp(s *[8]float32) float32 {
	return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}
