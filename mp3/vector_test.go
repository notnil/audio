//go:build goexperiment.simd && amd64 && !nosimd

package mp3

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/notnil/audio/internal/quant"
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

		pcm := make([]float32, 7*32+512)
		fill(pcm)
		var u, v [8][32]float32
		splitGo(pcm, &u)
		split(pcm, &v)
		for i := range u {
			equal("split", u[i][:], v[i][:])
		}
		var many [36][32]float32
		for i := range many {
			fill(many[i][:])
		}
		longSpectrumGo(x[0][:144], &many, 8, &longWindows[1])
		longSpectrum(x[1][:144], &many, 8, &longWindows[1])
		equal("longSpectrum", x[0][:144], x[1][:144])

		var costs [allGains]float32
		var depths [2][5][allGains]float32
		fill(costs[:])
		step := 2 + 2*r.IntN(2)
		most := r.IntN(5)
		deepenGo(&depths[0], &costs, deepest-deepLower, step, most)
		depths[1] = depths[0]
		deepen(&depths[1], &costs, deepest-deepLower, step, most)
		deepenGo(&depths[0], &costs, deepest-deepLower, step, most)
		for i := range depths[0] {
			equal("deepen", depths[0][i][:], depths[1][i][:])
		}

		if a, b := loudnessGo(pcm[:104]), loudness(pcm[:104]); a != b {
			t.Fatal("loudness", a, b)
		}

		var spectrum, power, root [lines]float32
		lo := r.IntN(500)
		hi := lo + r.IntN(70)
		var noise [2][candidates]float32
		var counts [2][2][candidates]int32
		fill(spectrum[:])
		quant.Prepare(power[:], root[:], spectrum[:])
		a0, a1, a2 := measureGo(power[lo:hi], root[lo:hi], &[3][8]float32{})
		b0, b1, b2 := measure(power[lo:hi], root[lo:hi])
		equal("measure", []float32{a0, a1, a2}, []float32{b0, b1, b2})
		equal("energy", []float32{energyGo(spectrum[lo:hi], &[8]float32{})}, []float32{energy(spectrum[lo:hi])})
		var curves [2][16]float32
		at, width, value := 10*r.Float32()-5, float32(r.IntN(30)), 100*r.Float32()
		addSizesGo(&curves[0], at, width, value, width/2)
		addSizes(&curves[1], at, width, value, width/2)
		equal("addSizes", curves[0][:], curves[1][:])
		g := 150 + r.IntN(70)
		_, peak, _ := measure(power[lo:hi], root[lo:hi])
		triesGo(spectrum[lo:hi], power[lo:hi], root[lo:hi], g, &noise[0], &counts[0][0], &counts[0][1])
		tries(&spectrum, &power, &root, lo, hi, g, peak, &noise[1], &counts[1][0], &counts[1][1])
		equal("tries", noise[0][:], noise[1][:])
		if counts[0] != counts[1] {
			t.Fatal("tries")
		}

		values := make([]int32, 2*r.IntN(50))
		for i := range values {
			values[i] = int32(math.Exp(6 * r.Float64()))
		}
		var s0, s1 sums
		addPairsGo(&encodeCodes().pairs, values, &s0)
		addPairs(&encodeCodes().pairs, values, &s1)
		if s0 != s1 {
			t.Fatal("addPairs")
		}
	}
}
