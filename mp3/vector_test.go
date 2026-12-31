//go:build goexperiment.simd && amd64 && !nosimd

package mp3

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestVectors checks that the vector code has the same results as the plain one.
func TestVectors(t *testing.T) {
	if !avx2 {
		t.Skip("there is no AVX2")
	}
	r := rand.New(rand.NewPCG(1, 2))
	fill := func(x []float32) {
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
	}
	equal := func(name string, a, b []float32) {
		t.Helper()
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("%s: %v at %d, want %v", name, b[i], i, a[i])
			}
		}
	}
	for range 100 {
		var x, y [2][lines]float32
		fill(x[0][:])
		fill(x[1][:])
		y = x
		n := r.IntN(lines + 1)
		scaleGo(x[0][:n], 1.7)
		scale(y[0][:n], 1.7)
		equal("scale", x[0][:], y[0][:])
		bothGo(x[0][:n], x[1][:n])
		both(y[0][:n], y[1][:n])
		equal("both", x[0][:], y[0][:])
		equal("both", x[1][:], y[1][:])
		smoothGo(&x[0], n%32)
		smooth(&y[0], n%32)
		equal("smooth", x[0][:], y[0][:])

		var overlap [2][9][8]float32
		var out [2]samples
		for i := range overlap[0] {
			fill(overlap[0][i][:])
		}
		overlap[1] = overlap[0]
		longGo(x[0][144:], &overlap[0], &windows[n&1], &out[0], 8)
		long(x[0][144:], &overlap[1], &windows[n&1], &out[1], 8)
		for i := range out[0] {
			equal("long", out[0][i][:], out[1][i][:])
		}
		for i := range overlap[0] {
			equal("overlap", overlap[0][i][:], overlap[1][i][:])
		}

		var rows [2][16][64]float32
		for i := range out[0] {
			fill(out[0][i][:])
		}
		cosinesRows(out[0][:8], rows[0][:8])
		cosines(out[0][:8], rows[1][:8])
		for i := range 8 {
			equal("cosines", rows[0][i][:], rows[1][i][:])
		}
		for i := range rows[0] {
			fill(rows[0][i][:])
		}
		var a, b [32]float32
		foldGo(&rows[0], &a)
		fold(&rows[0], &b)
		equal("fold", a[:], b[:])
	}
}
