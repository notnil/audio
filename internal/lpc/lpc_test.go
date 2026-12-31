package lpc

import (
	"math/rand/v2"
	"slices"
	"testing"
)

func TestCorrelate(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 300 {
		before := 5 + r.IntN(40)
		x := make([]float64, before+r.IntN(200))
		for i := range x {
			x[i] = r.NormFloat64()
		}
		a, b := make([]float64, 1+r.IntN(before-4)), make([]float64, 40)
		b = b[:len(a)]
		Correlate(a, x, before)
		correlateGo(b, x, before)
		if !slices.Equal(a, b) {
			t.Fatal(a, b)
		}
	}
}
