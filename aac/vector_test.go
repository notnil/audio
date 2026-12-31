//go:build goexperiment.simd && amd64 && !nosimd

package aac

import (
	"math/rand/v2"
	"testing"
)

// TestSearchVectors checks that the vector code of the encoder has the same results as the plain one.
func TestSearchVectors(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for range 1000 {
		var cost, more [24]float32
		for i := range cost {
			cost[i], more[i] = float32(r.IntN(50)), float32(r.IntN(8)) // often several are the smallest
		}
		a, i := nearestGo(&cost, &more)
		if b, j := nearest(&cost, &more); a != b || i != j {
			t.Fatal("nearest", a, i, b, j)
		}
		if a, b := lowestGo((*[candidates]float32)(cost[:])), lowest((*[candidates]float32)(cost[:])); a != b {
			t.Fatal("lowest", a, b)
		}
		x := make([]float32, 8+8*r.IntN(20))
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		if a, b := autocorrelateGo(x), autocorrelate(x); a != b {
			t.Fatal("autocorrelate", a, b)
		}
	}
}
