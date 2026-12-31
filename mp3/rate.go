package mp3

import "math"

// lag is how many frames later the size of a frame has an effect on others. Up to
// this many frames can be encoded at once.
const lag = 32

// known returns how many frames have an effect on frame n. There are few at the start, so that
// the size is soon right.
func known(n int64) int64 { return max(n/2, n-lag+1) }

// together returns how many frames from n on can be encoded at once.
func together(n int64) int { return int(min(n+2, lag)) }

// curvePoints is the number of weights of noise for which the size of a frame is
// estimated.
const curvePoints = 7

func curveWeight(i int) float32 { return [curvePoints]float32{1, 8, 40, 150, 600, 2500, heaviest}[i] }

// heaviest is the largest weight. More bits are of no use.
const heaviest = 10000

// rateControl chooses how much the noise counts against the size of frames. This
// stays nearly the same from one frame to the next, so that quality does, and the
// average size is right.
type rateControl struct {
	target  float32              // bits for each frame
	most    float32              // that a frame can have
	saved   float32              // the most that a frame can leave to the next ones, or 0 if there is no limit
	average [curvePoints]float32 // of the curves
	seen    float32
	factor  float32 // of real sizes to estimated ones

	// The last frames, by number.
	estimates [2 * lag]float32
	raw       [2 * lag]float32 // before the factor
	sizes     [2 * lag]float32
	counted   int64   // frames that count with their real size
	level     float32 // bits that they left over
	real      float32 // sums of real and estimated sizes, fading
	guessed   float32
}

// plan returns the weight for frame n, whose size has this curve, and about the bits that it
// should have. Frames must come in order.
func (r *rateControl) plan(n int64, curve *[curvePoints]float32) (weight, size float32) {
	limit := 40 * r.target
	if r.saved > 0 {
		limit = r.saved
	}
	for ; r.counted < known(n); r.counted++ {
		i := r.counted % (2 * lag)
		r.level = min(r.level+r.target-r.sizes[i], limit)
		r.real = r.real*0.98 + r.sizes[i]
		r.guessed = r.guessed*0.98 + r.raw[i]
		r.factor = min(max((r.real+r.target)/(r.guessed+r.target), 0.5), 2)
	}
	// The frames on their way count with their estimates.
	level := r.level
	for i := r.counted; i < n; i++ {
		level = min(level+r.target-r.estimates[i%(2*lag)], limit)
	}
	if curve[curvePoints-1] > r.target/2 { // silence says nothing about the rest
		r.seen++
		a := 1 / min(r.seen, 100)
		for i, v := range curve {
			r.average[i] += a * (v - r.average[i])
		}
	}
	if r.saved > 0 {
		want := r.target + min(max((level-r.saved/2)/20, -r.target/4), r.target/4)
		weight = solve(&r.average, want/r.factor)
		size = sizeAt(curve, weight) * r.factor
		// Some of the bits stay for mistakes.
		if most := max(level+r.target-r.saved/8, r.target/2); size > most {
			size = most
			weight = solve(curve, size/r.factor)
		} else if least := level + r.target - r.saved; size < least {
			size = least
			weight = solve(curve, size/r.factor)
		}
	} else {
		want := r.target + min(max(level/60, -r.target/2), r.target/2)
		weight = solve(&r.average, want/r.factor)
		size = sizeAt(curve, weight) * r.factor
		// One frame must not take too much.
		if most := min(r.most, max(4*r.target+level/4, 1.5*r.target)); size > most {
			size = most
			weight = solve(curve, size/r.factor)
		}
	}
	r.raw[n%(2*lag)] = sizeAt(curve, weight)
	r.estimates[n%(2*lag)] = size
	return weight, size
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
			f = min(max(f, -1), 1)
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
