//go:build goexperiment.simd && amd64 && !nosimd

package opus

import (
	"math"
	"simd/archsimd"
)

type vec = archsimd.Float32x8

func get(x []float32) vec    { return archsimd.LoadFloat32x8Array((*[8]float32)(x)) }
func put(x []float32, v vec) { v.StoreArray((*[8]float32)(x)) }
func all(x float32) vec      { return archsimd.BroadcastFloat32x8(x) }

func leak(dst, x []float32, r, gain, state float32) {
	if !avx2 {
		leakGo(dst, x, r, gain, state)
		return
	}
	w := powers(r)
	w1, w2, w3, w4, w5, w6, w7, w8 := all(w[0]), all(w[1]), all(w[2]), all(w[3]), all(w[4]), all(w[5]), all(w[6]), all(w[7])
	g := all(gain)
	last := get(w[:]).Mul(all(state))
	for len(dst) >= 8 && len(x) >= 16 {
		p := (*[16]float32)(x)
		v := get(p[8:16]).Add(get(p[7:15]).Mul(w1)).Add(get(p[6:14]).Mul(w2)).Add(get(p[5:13]).Mul(w3))
		v = v.Add(get(p[4:12]).Mul(w4)).Add(get(p[3:11]).Mul(w5)).Add(get(p[2:10]).Mul(w6)).Add(get(p[1:9]).Mul(w7))
		v = v.Mul(g).Add(last)
		put(dst, v)
		last = v.Mul(w8)
		dst, x = dst[8:], x[8:]
	}
	archsimd.ClearAVXUpperBits()
}

func leakBack(dst, x []float32, r, gain float32) float32 {
	if !avx2 {
		return leakBackGo(dst, x, r, gain)
	}
	w := powers(r)
	w1, w2, w3, w4, w5, w6, w7, w8 := all(w[0]), all(w[1]), all(w[2]), all(w[3]), all(w[4]), all(w[5]), all(w[6]), all(w[7])
	g := all(gain)
	var last, peak vec
	x = x[:len(dst)+8]
	for i := len(dst) - 8; i >= 0; i -= 8 {
		p := (*[16]float32)(x[i:])
		v := get(p[0:8]).Add(get(p[1:9]).Mul(w1)).Add(get(p[2:10]).Mul(w2)).Add(get(p[3:11]).Mul(w3))
		v = v.Add(get(p[4:12]).Mul(w4)).Add(get(p[5:13]).Mul(w5)).Add(get(p[6:14]).Mul(w6)).Add(get(p[7:15]).Mul(w7))
		v = v.Mul(g).Add(last)
		put(dst[i:], v)
		last = v.Mul(w8)
		peak = peak.Max(v)
	}
	var t [8]float32
	peak.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return max(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7])
}

func highPass(y, x []float32) {
	if !avx2 {
		highPassGo(y, x)
		return
	}
	half, quarter, eighth, sixteenth := all(0.5), all(0.25), all(0.125), all(0.0625)
	last := get(y)
	y, x = y[8:], x[:len(y)]
	for len(y) >= 8 && len(x) >= 16 {
		p := (*[16]float32)(x)
		v := get(p[8:16]).Sub(get(p[7:15])).Sub(get(p[6:14]).Mul(half))
		v = v.Add(get(p[4:12]).Add(get(p[3:11])).Mul(quarter))
		last = v.Add(get(p[2:10]).Sub(get(p[0:8])).Mul(eighth)).Add(last.Mul(sixteenth))
		put(y, last)
		y, x = y[8:], x[8:]
	}
	archsimd.ClearAVXUpperBits()
}

var evenOdd = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7}

func pairEnergies(dst, x []float32) float32 {
	if !avx2 {
		return pairEnergiesGo(dst, x)
	}
	order := archsimd.LoadUint32x8Array(&evenOdd)
	var sum vec
	for len(dst) >= 8 && len(x) >= 16 {
		a, b := get(x[:8]), get(x[8:16])
		u, v := a.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b), a.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b)
		e := u.Mul(u).Add(v.Mul(v)).Permute(order)
		put(dst, e)
		sum = sum.Add(e)
		dst, x = dst[8:], x[16:]
	}
	var t [8]float32
	sum.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return dotRest(&t, nil, nil)
}

func splitPairs(u, v []float32, in [][]float32) {
	i := 0
	if avx2 {
		order := archsimd.LoadUint32x8Array(&evenOdd)
		x, y := in[0][:2*len(u)], in[len(in)-1][:2*len(u)]
		half := all(0.5)
		v := v[:len(u)]
		for ; i+8 <= len(u); i += 8 {
			a, b := get(x[2*i:]), get(x[2*i+8:])
			if len(in) > 1 {
				a, b = a.Add(get(y[2*i:])).Mul(half), b.Add(get(y[2*i+8:])).Mul(half)
			}
			put(u[i:], a.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b).Permute(order))
			put(v[i:], a.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b).Permute(order))
		}
		archsimd.ClearAVXUpperBits()
	}
	var rest [2][]float32
	for j, x := range in {
		rest[j&1] = x[2*i:]
	}
	splitPairsGo(u[i:], v[i:], rest[:len(in)])
}

func combine(dst, u, v, a, b []float32, first, second float32) float32 {
	var t [8]float32
	i := 0
	if avx2 {
		n := len(dst)
		u, v, a, b := u[:n], v[:n], a[:n], b[:n]
		w0, w1, w2, w3, half := all(1-first), all(first), all(1-second), all(second), all(0.5)
		var sum vec
		for ; i+8 <= n; i += 8 {
			p := get(a[i:]).Mul(w0).Add(get(u[i:]).Mul(w1))
			q := get(b[i:]).Mul(w2).Add(get(v[i:]).Mul(w3))
			put(dst[i:], p.Add(q).Mul(half))
			d := p.Sub(q)
			sum = sum.Add(d.Mul(d))
		}
		sum.StoreArray(&t)
		archsimd.ClearAVXUpperBits()
	}
	return combineGo(dst[i:], u[i:], v[i:], a[i:], b[i:], first, second, &t)
}

func dots(x, a, b, c []float32) (float32, float32, float32) {
	n := len(x)
	a, b, c = a[:n], b[:n], c[:n]
	if !avx2 || n < 8 {
		return dotsGo(x, a, b, c)
	}
	var r, s, t vec
	i := 0
	for ; i+8 <= n; i += 8 {
		v := get(x[i:])
		r, s, t = r.Add(v.Mul(get(a[i:]))), s.Add(v.Mul(get(b[i:]))), t.Add(v.Mul(get(c[i:])))
	}
	var sums [3][8]float32
	r.StoreArray(&sums[0])
	s.StoreArray(&sums[1])
	t.StoreArray(&sums[2])
	archsimd.ClearAVXUpperBits()
	return dotRest(&sums[0], x[i:], a[i:]), dotRest(&sums[1], x[i:], b[i:]), dotRest(&sums[2], x[i:], c[i:])
}

// turns8 is turns for eight at once.
func turns8(y, x vec) vec {
	x2, y2 := x.Mul(x), y.Mul(y)
	xy := x.Mul(y)
	big, little := x2.Max(y2), x2.Min(y2)
	t := xy.Mul(big.Add(little.Mul(all(0.43157974))))
	t = t.Div(big.Add(little.Mul(all(0.67848403))).Mul(big.Add(little.Mul(all(0.08595542)))))
	zero, quarter, minusQuarter := vec{}, all(math.Pi/2), all(-math.Pi/2)
	sign := minusQuarter.IfElse(y.Less(zero), quarter)
	flat := t.Add(sign).Add(quarter.IfElse(xy.Less(zero), minusQuarter))
	v := sign.Sub(t).IfElse(x2.Less(y2), flat).Mul(all(0.5 / math.Pi))
	return zero.IfElse(x2.Add(y2).Less(all(1e-18)), v)
}

func (l *listener) follow(xr, xi []float32, power, noisy, tones, quick *[240]float32) {
	const n = hearStep
	const k = 1. / n
	const pi4 = math.Pi * math.Pi * math.Pi * math.Pi
	i := 1
	if avx2 {
		back := archsimd.LoadUint32x8Array(&backward)
		abs := archsimd.BroadcastUint32x8(1<<31 - 1)
		for ; i+8 <= 240; i += 8 {
			ar, ai := get(xr[i:]), get(xi[i:])
			br, bi := get(xr[n-i-7:]).Permute(back), get(xi[n-i-7:]).Permute(back)
			put(power[i:], ar.Mul(ar).Add(br.Mul(br)).Add(ai.Mul(ai).Add(bi.Mul(bi))).Mul(all(k*k)))
			angle1 := turns8(ai.Sub(bi), ar.Add(br))
			turn1 := angle1.Sub(get(l.angle[i:]))
			bend1 := turn1.Sub(get(l.turn[i:]))
			angle2 := turns8(br.Sub(ar), ai.Add(bi))
			turn2 := angle2.Sub(angle1)
			bend2 := turn2.Sub(turn1)
			bend1 = bend1.Sub(bend1.Round())
			bend2 = bend2.Sub(bend2.Round())
			put(noisy[i:], bend1.ToBits().And(abs).BitsToFloat32().Add(bend2.ToBits().And(abs).BitsToFloat32()))
			bend1 = bend1.Mul(bend1)
			bend1 = bend1.Mul(bend1)
			bend2 = bend2.Mul(bend2)
			bend2 = bend2.Mul(bend2)
			one, less := all(1), all(0.015)
			sum := get(l.bend[i:]).Add(bend1).Add(bend2.Add(bend2))
			put(tones[i:], one.Div(one.Add(sum.Mul(all(40*16*pi4*0.25)))).Sub(less))
			put(quick[i:], one.Div(one.Add(bend2.Mul(all(40*16*pi4)))).Sub(less))
			put(l.angle[i:], angle2)
			put(l.turn[i:], turn2)
			put(l.bend[i:], bend2)
		}
		archsimd.ClearAVXUpperBits()
	}
	l.followGo(xr, xi, power, noisy, tones, quick, i)
}
