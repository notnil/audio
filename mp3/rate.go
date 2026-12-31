package mp3

import "github.com/notnil/audio/internal/rate"

// rateControl chooses how much the noise counts against the size of frames. This
// stays nearly the same from one frame to the next, so that quality does, and the
// average size is right.
type rateControl struct {
	target  float32    // bits for each frame
	most    float32    // that a frame can have
	saved   float32    // the most that a frame can leave to the next ones, or 0 if there is no limit
	average rate.Curve // of the curves
	seen    float32
	factor  float32 // of real sizes to estimated ones

	// The last frames, by number.
	estimates [2 * rate.Lag]float32
	raw       [2 * rate.Lag]float32 // before the factor
	sizes     [2 * rate.Lag]float32
	counted   int64   // frames that count with their real size
	level     float32 // bits that they left over
	real      float32 // sums of real and estimated sizes, fading
	guessed   float32
}

// plan returns the weight for frame n, whose size has this curve, and about the bits that it
// should have. Frames must come in order.
func (r *rateControl) plan(n int64, curve *rate.Curve) (weight, size float32) {
	limit := 40 * r.target
	if r.saved > 0 {
		limit = r.saved
	}
	for ; r.counted < rate.Known(n); r.counted++ {
		i := r.counted % (2 * rate.Lag)
		r.level = min(r.level+r.target-r.sizes[i], limit)
		r.real = r.real*0.98 + r.sizes[i]
		r.guessed = r.guessed*0.98 + r.raw[i]
		r.factor = min(max((r.real+r.target)/(r.guessed+r.target), 0.5), 2)
	}
	// The frames on their way count with their estimates.
	level := r.level
	for i := r.counted; i < n; i++ {
		level = min(level+r.target-r.estimates[i%(2*rate.Lag)], limit)
	}
	if curve[rate.Points-1] > r.target/2 { // silence says nothing about the rest
		r.seen++
		a := 1 / min(r.seen, 100)
		for i, v := range curve {
			r.average[i] += a * (v - r.average[i])
		}
	}
	if r.saved > 0 {
		want := r.target + min(max((level-r.saved/2)/20, -r.target/4), r.target/4)
		weight = r.average.Solve(want / r.factor)
		size = curve.At(weight) * r.factor
		// Some of the bits stay for mistakes.
		if most := max(level+r.target-r.saved/8, r.target/2); size > most {
			size = most
			weight = curve.Solve(size / r.factor)
		} else if least := level + r.target - r.saved; size < least {
			size = least
			weight = curve.Solve(size / r.factor)
		}
	} else {
		want := r.target + min(max(level/60, -r.target/2), r.target/2)
		weight = r.average.Solve(want / r.factor)
		size = curve.At(weight) * r.factor
		// One frame must not take too much.
		if most := min(r.most, max(4*r.target+level/4, 1.5*r.target)); size > most {
			size = most
			weight = curve.Solve(size / r.factor)
		}
	}
	r.raw[n%(2*rate.Lag)] = curve.At(weight)
	r.estimates[n%(2*rate.Lag)] = size
	return weight, size
}

// done tells the real size of a frame.
func (r *rateControl) done(n int64, bits int) { r.sizes[n%(2*rate.Lag)] = float32(bits) }
