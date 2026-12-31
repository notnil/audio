package vorbis

import "math"

// psychoacoustics has what the model of hearing needs, for one size of blocks.
type psychoacoustics struct {
	up    []float32 // how much of the masking of a band reaches the next higher one
	down  []float32 // and the next lower one
	quiet []float32 // energy of a band that cannot be heard in silence
	share []float32 // of the noise that a line gets, more for narrow bands
}

// newPsychoacoustics takes the borders of the bands.
func newPsychoacoustics(edges []int, rate, n int) psychoacoustics {
	var p psychoacoustics
	bands := len(edges) - 1
	hz := func(line float64) float64 { return line * float64(rate) / 2 / float64(n) }
	middle := make([]float64, bands)
	for i := range bands {
		lo, hi := float64(edges[i]), float64(edges[i+1])
		middle[i] = bark(hz((lo + hi) / 2))
		// Terhardt's threshold in quiet, where the peak of a full scale sine is loud,
		// 116 dB.
		f := max(20, hz((lo+hi)/2)) / 1000
		db := 3.64*math.Pow(f, -0.8) - 6.5*math.Exp(-0.6*(f-3.3)*(f-3.3)) + 0.001*math.Pow(f, 4)
		db = min(db, 70)
		p.share = append(p.share, float32(math.Pow((hi-lo)/16, -0.8)))
		p.quiet = append(p.quiet, float32(math.Pow(10, (db-135)/10)*max(1, (hi-lo)/4)))
	}
	for i := range bands {
		up, down := 0., 0.
		if i+1 < bands {
			d := middle[i+1] - middle[i]
			up, down = math.Pow(10, -1.5*d), math.Pow(10, -3*d)
		}
		p.up, p.down = append(p.up, float32(up)), append(p.down, float32(down))
	}
	return p
}

// thresholds finds how much noise the bands can hide, relative to each other. The rate
// control finds the right level. Louder bands hide noise in those next to them.
func (p *psychoacoustics) thresholds(thr, en []float32) {
	copy(thr, en)
	for b := 1; b < len(thr); b++ {
		thr[b] = max(thr[b], thr[b-1]*p.up[b-1])
	}
	for b := len(thr) - 2; b >= 0; b-- {
		thr[b] = max(thr[b], thr[b+1]*p.down[b])
	}
	for b := range thr {
		v := max(thr[b], p.quiet[b])
		thr[b] = p.share[b] * v
	}
}
