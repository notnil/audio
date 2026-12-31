package mp3

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestFilters checks that the filters of the decoder undo those of the encoder.
func TestFilters(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	const granules = 24
	x := make([]float32, lines*(granules+2)+1024)
	for i := range x {
		x[i] = float32(r.Float64()*2 - 1)
	}
	rows := make([][32]float32, 18*(granules+1))
	for i := 0; i+8 <= len(rows); i += 2 {
		split(x[32*i:], (*[8][32]float32)(rows[i:]))
	}
	for i := 0; i < len(rows); i += 18 {
		turn(rows[i : i+18])
	}
	blocks := [granules]int{0, 0, 0, 0, 1, 2, 3, 0, 0, 1, 2, 2, 2, 3, 0, 1, 2, 3, 1, 2, 3}
	var c channel
	var sub samples
	worst := 0.
	var out [lines]float32
	for g, block := range blocks {
		var y [lines]float32
		frequencies(&y, (*[36][32]float32)(rows[18*g:]), block)
		if block != blockShort {
			smooth(&y, 31)
		}
		c.transform(&y, &granule{block: block}, lines, 0, &sub)
		c.synthesize(&sub, 18, out[:])
		if g < 2 {
			continue
		}
		for i, v := range out {
			worst = max(worst, math.Abs(float64(v-x[lines*g+i])))
		}
	}
	// The filter bank is only nearly perfect.
	if worst > 1e-4 {
		t.Errorf("the samples are up to %g away", worst)
	}
}
