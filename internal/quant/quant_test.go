package quant

import (
	"math"
	"math/rand"
	"testing"
)

func TestBand(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for n := 0; n <= 200; n++ {
		x, power, root := make([]float32, n), make([]float32, n), make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64() * math.Exp2(float64(r.Intn(20))-8))
		}
		Prepare(power, root, x)
		for _, quarters := range []int{-60, -20, -3, 0, 9, 30, 60} {
			k := NewStep(quarters)
			q := make([]int32, n)
			most, noise := Band(q, x, power, root, &k)
			var want int32
			var exact float64
			for i, v := range q {
				want = max(want, v)
				if v < 0 || v > Most {
					t.Fatalf("a value of %d", v)
				}
				d := math.Abs(float64(x[i])) - math.Pow(float64(v), 4./3)*math.Exp2(float64(quarters)/4)
				exact += d * d
			}
			if most != want {
				t.Fatalf("%d values, step %d: at most %d instead of %d", n, quarters, most, want)
			}
			// Values that are too large have a noise that is not exact.
			if want < Most && math.Abs(float64(noise)-exact) > 0.02*exact+1e-9 {
				t.Errorf("%d values, step %d: a noise of %g instead of %g", n, quarters, noise, exact)
			}
		}
	}
}

func TestSums(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	for n := 0; n <= 200; n++ {
		x, y := make([]float32, n), make([]float32, n)
		for i := range x {
			x[i], y[i] = float32(r.NormFloat64()), float32(r.NormFloat64())
		}
		a0, a1, a2 := measureGo(x, y, &[3][8]float32{})
		if b0, b1, b2 := Measure(x, y); a0 != b0 || a1 != b1 || a2 != b2 {
			t.Fatal("Measure", n)
		}
		if energyGo(x, &[8]float32{}) != Energy(x) {
			t.Fatal("Energy", n)
		}
		if n >= 8 && n%8 == 0 && loudnessGo(x) != Loudness(x) {
			t.Fatal("Loudness", n)
		}
	}
}
