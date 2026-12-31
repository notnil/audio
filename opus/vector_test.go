//go:build goexperiment.simd && amd64 && !nosimd

package opus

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
	noise := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		return x
	}
	equal := func(name string, a, b []float32) {
		t.Helper()
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("%s: %v at %d, want %v", name, b[i], i, a[i])
			}
		}
	}
	// check calls two functions with places for their results.
	check := func(name string, start []float32, plain, vector func(dst []float32) []float32) {
		t.Helper()
		a, b := append([]float32(nil), start...), append([]float32(nil), start...)
		equal(name+", values", plain(a), vector(b))
		equal(name, a, b)
	}
	for range 200 {
		n := 1 + r.IntN(170)
		whole := (n + 7) &^ 7
		x, y, z, w := noise(2*n+40), noise(2*n+40), noise(n+40), noise(n+40)
		check("leak", noise(whole), func(d []float32) []float32 {
			leakGo(d, x, 0.7, 0.3, 2)
			return nil
		}, func(d []float32) []float32 {
			leak(d, x, 0.7, 0.3, 2)
			return nil
		})
		check("leakBack", noise(whole), func(d []float32) []float32 {
			return []float32{leakBackGo(d, x, 0.7, 0.3)}
		}, func(d []float32) []float32 {
			return []float32{leakBack(d, x, 0.7, 0.3)}
		})
		check("highPass", noise(8+whole), func(d []float32) []float32 {
			highPassGo(d, x)
			return nil
		}, func(d []float32) []float32 {
			highPass(d, x)
			return nil
		})
		check("pairEnergies", noise(n&^7), func(d []float32) []float32 {
			return []float32{pairEnergiesGo(d, x)}
		}, func(d []float32) []float32 {
			return []float32{pairEnergies(d, x)}
		})
		in := [][]float32{x, y}[:1+n&1]
		check("splitPairs", noise(2*n), func(d []float32) []float32 {
			splitPairsGo(d[:n], d[n:], in)
			return nil
		}, func(d []float32) []float32 {
			splitPairs(d[:n], d[n:], in)
			return nil
		})
		check("combine", noise(n), func(d []float32) []float32 {
			return []float32{combineGo(d, x, y, z, w, 0.6, 0.1, new([8]float32))}
		}, func(d []float32) []float32 {
			return []float32{combine(d, x, y, z, w, 0.6, 0.1)}
		})
		check("dots", nil, func([]float32) []float32 {
			a, b, c := dotsGo(z, z, x, y)
			return []float32{a, b, c, dotGo(x, y), sumAbsGo(x), totalGo(x, new([8]float32))}
		}, func([]float32) []float32 {
			a, b, c := dots(z, z, x, y)
			return []float32{a, b, c, dot(x, y), sumAbs(x), total(x)}
		})
		check("addHalves", noise(n), func(d []float32) []float32 {
			addHalvesGo(d, x)
			return nil
		}, func(d []float32) []float32 {
			addHalves(d, x)
			return nil
		})
		check("mix, subtract", noise(2*n), func(d []float32) []float32 {
			mixGo(d[:n], x, y, 0.3, 0.4)
			subtractGo(d[n:], x[:n], y[:n])
			return nil
		}, func(d []float32) []float32 {
			mix(d[:n], x, y, 0.3, 0.4)
			subtract(d[n:], x[:n], y[:n])
			return nil
		})
		check("emphasize", noise(n), func(d []float32) []float32 {
			return []float32{emphasizeGo(d, x[:n], 7)}
		}, func(d []float32) []float32 {
			return []float32{emphasize(d, x[:n], 7)}
		})
		check("haar", noise(16*(n&^15)), func(d []float32) []float32 {
			haarGo(d, 8<<(n&1))
			return nil
		}, func(d []float32) []float32 {
			haar(d, 8<<(n&1))
			return nil
		})
		size := []int{2, 24, 32}[n%3]
		weights := noise(3 * 40 * size)
		check("accumulate", noise(size), func(d []float32) []float32 {
			accumulateGo(d, weights, 3*size, x[:min(n, 40)])
			return nil
		}, func(d []float32) []float32 {
			accumulate(d, weights, 3*size, x[:min(n, 40)])
			return nil
		})

		// The search for pulses.
		var p, q finder
		k := 1 + r.IntN(2*n)
		a, b := append([]float32(nil), x[:n]...), append([]float32(nil), x[:n]...)
		p.loadGo(a, 0)
		q.load(b)
		u0, xy0, yy0 := p.projectGo(n, 0.8)
		u1, xy1, yy1 := q.project(n, 0.8)
		if u0 != u1 {
			t.Fatal("project", u0, u1)
		}
		equal("project", []float32{xy0, yy0}, []float32{xy1, yy1})
		equal("place", []float32{p.placeGo(n, k, xy0, yy0)}, []float32{q.place(n, k, xy1, yy1)})
		equal("place", p.z[:n], q.z[:n])
		p.storeGo(a, 0)
		q.store(b)
		equal("store", a, b)

		var l, m listener
		xr, xi := noise(hearStep), noise(hearStep)
		xr[5], xi[5], xr[hearStep-5], xi[hearStep-5] = 0, 0, 0, 0
		copy(l.angle[:], x)
		copy(l.turn[:], y)
		m = l
		var s, v [4][240]float32
		l.followGo(xr, xi, &s[0], &s[1], &s[2], &s[3], 1)
		m.follow(xr, xi, &v[0], &v[1], &v[2], &v[3])
		for i := range s {
			equal("follow", s[i][:], v[i][:])
		}
		equal("follow", l.bend[:], m.bend[:])
	}
}

// TestTurn compares both ways to rotate pairs.
func TestTurn(t *testing.T) {
	for n := 32; n <= 176; n++ {
		x, y := make([]float32, n), make([]float32, n)
		for i := range x {
			x[i] = float32(math.Sin(float64(i * i)))
		}
		copy(y, x)
		c, s := float32(math.Cos(0.4)), float32(math.Sin(0.4))
		turnShort(x, c, s)
		turnLong(y, c, s)
		for i := range x {
			if math.Abs(float64(x[i]-y[i])) > 1e-6 {
				t.Fatal(n, i, x[i], y[i])
			}
		}
	}
}
