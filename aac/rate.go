package aac

import "math"

// curvePoints is the number of weights of noise for which the size of a frame is
// estimated.
const curvePoints = 7

func curveWeight(i int) float32 { return [curvePoints]float32{3, 12, 50, 200, 800, 5000, 40000}[i] }

// rateControl chooses how much the noise counts against the size of frames. This
// stays nearly the same from one frame to the next, so that quality does, and the
// average size is right.
type rateControl struct {
	target  float32 // bits for each frame
	most    float32
	average [curvePoints]float32 // of the curves
	seen    float32
	factor  float32 // of real sizes to estimated ones

	// The last frames, by number.
	estimates [2 * lag]float32
	weights   [2 * lag]float32
	sizes     [2 * lag]float32
	level     float32 // bits left over by frames that count with their real size
	known     float32 // sums of real and estimated sizes, fading
	guessed   float32
}

func newRateControl(target float32, channels int) rateControl {
	return rateControl{target: target, most: float32(6000 * channels), factor: 1}
}

// firstWeight is a guess for frames that nothing is known about.
const firstWeight = 70

// expected returns the likely weight of a frame before it is known, or zero.
func (r *rateControl) expected(n int64) float32 {
	if n < lag {
		return 0
	}
	return r.weights[(n-lag)%(2*lag)]
}

// weight returns the weight for frame n, whose size has this curve. Frames must
// come in order.
func (r *rateControl) weight(n int64, curve *[curvePoints]float32) float32 {
	if n >= lag {
		i := (n - lag) % (2 * lag)
		r.level += r.target - r.sizes[i]
		r.level = min(r.level, 40*r.target)
		r.known = r.known*0.98 + r.sizes[i]
		r.guessed = r.guessed*0.98 + r.estimates[i]
		if r.guessed > 0 {
			r.factor = min(max(r.known/r.guessed, 0.7), 1.4)
		}
	}
	// The frames on their way count with their estimates.
	level := r.level
	for i := max(0, n-lag+1); i < n; i++ {
		level += r.target - r.estimates[i%(2*lag)]*r.factor
	}
	if curve[curvePoints-1] > r.target/2 { // silence says nothing about the rest
		r.seen++
		a := 1 / min(r.seen, 100)
		for i, v := range curve {
			r.average[i] += a * (v - r.average[i])
		}
	}
	want := r.target + min(max(level/60, -r.target/2), r.target/2)
	w := solve(&r.average, want/r.factor)
	// One frame must not take too much.
	if most := min(r.most, max(4*r.target+level/4, 1.5*r.target)); sizeAt(curve, w)*r.factor > most {
		w = solve(curve, most/r.factor)
	}
	r.weights[n%(2*lag)] = w
	r.estimates[n%(2*lag)] = sizeAt(curve, w)
	return w
}

// done tells the real size of a frame.
func (r *rateControl) done(n int64, bits int) { r.sizes[n%(2*lag)] = float32(bits) }

// solve finds the weight that gives a size.
func solve(curve *[curvePoints]float32, size float32) float32 {
	for i := 1; i < curvePoints; i++ {
		if a, b := curve[i-1], curve[i]; size < b || i == curvePoints-1 {
			f := float32(0)
			if b > a {
				f = (size - a) / (b - a)
			}
			f = min(max(f, -2), 1)
			lo, hi := float64(curveWeight(i-1)), float64(curveWeight(i))
			return float32(lo * math.Pow(hi/lo, float64(f)))
		}
	}
	return 1
}

func sizeAt(curve *[curvePoints]float32, w float32) float32 {
	for i := 1; i < curvePoints; i++ {
		if lo, hi := curveWeight(i-1), curveWeight(i); w < hi || i == curvePoints-1 {
			f := float32(math.Log(float64(w/lo)) / math.Log(float64(hi/lo)))
			return max(0, curve[i-1]+min(f, 1)*(curve[i]-curve[i-1]))
		}
	}
	return 0
}
