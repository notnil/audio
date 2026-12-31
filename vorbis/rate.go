package vorbis

import "github.com/notnil/audio/internal/rate"

// rateControl chooses how much the noise counts against the size of blocks. This stays nearly the
// same from one block to the next, so that quality does, and the average size is right.
type rateControl struct {
	target  float32    // bits for each line of a long block
	long    float32    // its lines
	average rate.Curve // of the curves, for long blocks
	seen    float32
	factor  float32 // of real sizes to estimated ones

	// The last blocks, by number.
	lines     [2 * rate.Lag]float32
	estimates [2 * rate.Lag]float32
	raw       [2 * rate.Lag]float32 // before the factor
	sizes     [2 * rate.Lag]float32
	counted   int64   // blocks that count with their real size
	level     float32 // bits that they left over
	real      float32 // sums of real and estimated sizes, fading
	guessed   float32
}

// plan returns the weight for block n, whose size has this curve. Blocks must come in order.
func (r *rateControl) plan(n int64, lines int, curve *rate.Curve) (weight float32) {
	normal := r.target * r.long
	limit := 40 * normal
	for ; r.counted < rate.Known(n); r.counted++ {
		i := r.counted % (2 * rate.Lag)
		r.level = min(r.level+r.target*r.lines[i]-r.sizes[i], limit)
		fade := 1 - 0.02*r.lines[i]/r.long
		r.real = r.real*fade + r.sizes[i]
		r.guessed = r.guessed*fade + r.raw[i]
		r.factor = min(max((r.real+normal)/(r.guessed+normal), 0.25), 16)
	}
	// The blocks on their way count with their estimates.
	level := r.level
	for i := r.counted; i < n; i++ {
		k := i % (2 * rate.Lag)
		level = min(level+r.target*r.lines[k]-r.estimates[k], limit)
	}
	size := float32(lines)
	share := size / r.long
	if curve[rate.Points-1] > r.target*size/2 { // silence says nothing about the rest
		r.seen += share
		a := share / min(r.seen, 100)
		for i, v := range curve {
			r.average[i] += a * (v/share - r.average[i])
		}
	}
	want := normal + min(max(level/60, -normal/2), normal/2)
	weight = r.average.Solve(want / r.factor)
	i := n % (2 * rate.Lag)
	r.lines[i] = size
	r.raw[i] = curve.At(weight)
	r.estimates[i] = r.raw[i] * r.factor
	return weight
}

// done tells the real size of a block.
func (r *rateControl) done(n int64, bits int) { r.sizes[n%(2*rate.Lag)] = float32(bits) }
