// Package rate has what the encoders for an average bitrate share. They count the noise of a
// frame against its size with a weight, which should be nearly the same for all frames, so that
// their quality is.
package rate

import "math"

// Lag is how many frames later the size of a frame has an effect on others. Up to
// this many frames can be encoded at once.
const Lag = 32

// Known returns how many frames have an effect on frame n. There are few at the start, so that
// the size is soon right.
func Known(n int64) int64 { return max(n/2, n-Lag+1) }

// Together returns how many frames from n on can be encoded at once.
func Together(n int64) int { return int(min(n+2, Lag)) }

// Points is the number of weights of noise for which the size of a frame is
// estimated.
const Points = 9

// Heaviest is the largest weight. More bits are of no use.
const Heaviest = 300000

// Weight returns the weight of a point.
func Weight(i int) float32 {
	return [Points]float32{1, 8, 40, 150, 600, 2500, 10000, 50000, Heaviest}[i]
}

// Curve is the size of a frame for some weights.
type Curve [Points]float32

// Solve finds the weight that gives a size.
func (c *Curve) Solve(size float32) float32 {
	for i := 1; i < Points; i++ {
		if a, b := c[i-1], c[i]; size < b || i == Points-1 {
			f := float32(0)
			if b > a {
				f = (size - a) / (b - a)
			}
			f = min(max(f, -1), 1)
			lo, hi := float64(Weight(i-1)), float64(Weight(i))
			return float32(lo * math.Pow(hi/lo, float64(f)))
		}
	}
	return 1
}

// At returns the size for a weight.
func (c *Curve) At(w float32) float32 {
	for i := 1; i < Points; i++ {
		if lo, hi := Weight(i-1), Weight(i); w < hi || i == Points-1 {
			f := float32(math.Log(float64(w/lo)) / math.Log(float64(hi/lo)))
			return max(0, c[i-1]+min(f, 1)*(c[i]-c[i-1]))
		}
	}
	return 0
}
