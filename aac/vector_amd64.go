//go:build goexperiment.simd && amd64 && !nosimd

package aac

import (
	"simd/archsimd"
	"unsafe"
)

var avx2 = archsimd.X86.AVX2()

func midSide(l, r []float32) {
	r = r[:len(l)]
	if avx2 && len(l) >= 8 {
		for len(l) >= 8 && len(r) >= 8 {
			m, s := archsimd.LoadFloat32x8(l), archsimd.LoadFloat32x8(r)
			m.Add(s).Store(l)
			m.Sub(s).Store(r)
			l, r = l[8:], r[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	midSideGo(l, r)
}

func addTo(dst, src []float32, v float32) {
	if !avx2 {
		addToGo(dst, src, v)
		return
	}
	src = src[:len(dst)]
	a := archsimd.BroadcastFloat32x8(v)
	for len(dst) >= 8 && len(src) >= 8 {
		archsimd.LoadFloat32x8(src).Add(a).Store(dst)
		dst, src = dst[8:], src[8:]
	}
	archsimd.ClearAVXUpperBits()
	addToGo(dst, src, v)
}

// smallest returns the smallest number of a vector.
func smallest(v archsimd.Float32x8) float32 {
	x := v.GetLo().Min(v.GetHi())
	x = x.Min(x.ConcatPermuteScalars(2, 3, 0, 1, x))
	return x.Min(x.ConcatPermuteScalars(1, 0, 3, 2, x)).GetElem(0)
}

func lowest(x *[candidates]float32) float32 {
	if !avx2 {
		return lowestGo(x)
	}
	v := smallest(archsimd.LoadFloat32x8(x[:8]).Min(archsimd.LoadFloat32x8(x[8:])))
	archsimd.ClearAVXUpperBits()
	return v
}

func nearest(cost, more *[24]float32) (float32, int) {
	if !avx2 {
		return nearestGo(cost, more)
	}
	var sums [24]float32
	a := archsimd.LoadFloat32x8(cost[:8]).Add(archsimd.LoadFloat32x8(more[:8]))
	b := archsimd.LoadFloat32x8(cost[8:16]).Add(archsimd.LoadFloat32x8(more[8:16]))
	c := archsimd.LoadFloat32x8(cost[16:]).Add(archsimd.LoadFloat32x8(more[16:]))
	a.Store(sums[:8])
	b.Store(sums[8:16])
	c.Store(sums[16:])
	v := smallest(a.Min(b).Min(c))
	archsimd.ClearAVXUpperBits()
	i := 0
	for i < 23 && sums[i] != v {
		i++
	}
	return v, i
}

func autocorrelate(x []float32) (r [9]float32) {
	if !avx2 {
		return autocorrelateGo(x)
	}
	var s [9]archsimd.Float32x8
	for ; len(x) >= 16; x = x[8:] {
		p := (*[16]float32)(x)
		v := archsimd.LoadFloat32x8(p[8:16])
		s[0] = s[0].Add(v.Mul(v))
		s[1] = s[1].Add(v.Mul(archsimd.LoadFloat32x8(p[7:15])))
		s[2] = s[2].Add(v.Mul(archsimd.LoadFloat32x8(p[6:14])))
		s[3] = s[3].Add(v.Mul(archsimd.LoadFloat32x8(p[5:13])))
		s[4] = s[4].Add(v.Mul(archsimd.LoadFloat32x8(p[4:12])))
		s[5] = s[5].Add(v.Mul(archsimd.LoadFloat32x8(p[3:11])))
		s[6] = s[6].Add(v.Mul(archsimd.LoadFloat32x8(p[2:10])))
		s[7] = s[7].Add(v.Mul(archsimd.LoadFloat32x8(p[1:9])))
		s[8] = s[8].Add(v.Mul(archsimd.LoadFloat32x8(p[0:8])))
	}
	var t [9][8]float32
	for k := range s {
		s[k].StoreArray(&t[k])
	}
	archsimd.ClearAVXUpperBits()
	for k := range t {
		s := &t[k]
		r[k] = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
	}
	return r
}

func relax(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	if !avx2 {
		relaxGo(next, cost, bits, noise, weight, far)
		return
	}
	b0 := archsimd.BroadcastFloat32x8(far)
	b1 := b0
	for d := range lengths.near[:2*near+1] {
		n := archsimd.BroadcastFloat32x8(lengths.near[d])
		b0 = b0.Min(archsimd.LoadFloat32x8(cost[d : d+8]).Add(n))
		b1 = b1.Min(archsimd.LoadFloat32x8(cost[d+8 : d+16]).Add(n))
	}
	w := archsimd.BroadcastFloat32x8(weight)
	b0 = b0.Add(archsimd.LoadFloat32x8(bits[:8]).Add(archsimd.LoadFloat32x8(noise[:8]).Mul(w)))
	b1 = b1.Add(archsimd.LoadFloat32x8(bits[8:]).Add(archsimd.LoadFloat32x8(noise[8:]).Mul(w)))
	b0.Min(archsimd.LoadFloat32x8(next[:8])).Store(next[:8])
	b1.Min(archsimd.LoadFloat32x8(next[8:])).Store(next[8:])
	archsimd.ClearAVXUpperBits()
}

func load8(p unsafe.Pointer, i int) archsimd.Float32x8 {
	return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p, 4*i)))
}

func store8(v archsimd.Float32x8, p unsafe.Pointer, i int) {
	v.StoreArray((*[8]float32)(unsafe.Add(p, 4*i)))
}

func windowIn(u *[64]float32, x, w *[320]float32) {
	if !avx2 {
		windowInGo(u, x, w)
		return
	}
	to, a, b := unsafe.Pointer(u), unsafe.Pointer(x), unsafe.Pointer(w)
	for m := 0; m < 64; m += 8 {
		v := load8(a, m).Mul(load8(b, m))
		v = v.Add(load8(a, m+64).Mul(load8(b, m+64)))
		v = v.Add(load8(a, m+128).Mul(load8(b, m+128)))
		v = v.Add(load8(a, m+192).Mul(load8(b, m+192)))
		v = v.Add(load8(a, m+256).Mul(load8(b, m+256)))
		store8(v, to, m)
	}
	archsimd.ClearAVXUpperBits()
}

func foldIn(x, y, r []float32) {
	if !avx2 {
		foldInGo(x, y, r)
		return
	}
	a, b, from := unsafe.Pointer(&x[:256][0]), unsafe.Pointer(&y[:256][0]), unsafe.Pointer(&r[:512][0])
	for i := 0; i < 256; i += 8 {
		u, v := load8(from, 504-i), load8(from, i)
		store8(u.Sub(v), a, i)
		store8(u.Add(v), b, 248-i)
	}
	archsimd.ClearAVXUpperBits()
}

func turnIn(re, im, c, s []float32, t *[2][256]float32) {
	if !avx2 {
		turnInGo(re, im, c, s, t)
		return
	}
	pt := unsafe.Pointer(t)
	pr, pi, pc, ps := unsafe.Pointer(&re[:256][0]), unsafe.Pointer(&im[:256][0]), unsafe.Pointer(&c[:256][0]), unsafe.Pointer(&s[:256][0])
	for k := 0; k < 32; k += 2 {
		c, s := load8(pc, 8*k), load8(ps, 8*k)
		t0, t1 := load8(pt, 8*k), load8(pt, 8*k+256)
		store8(c.Mul(t0).Sub(s.Mul(t1)), pr, 8*k)
		store8(c.Mul(t1).Add(s.Mul(t0)), pi, 8*k)
		c, s = load8(pc, 8*k+8), load8(ps, 8*k+8)
		t0, t1 = load8(pt, 8*k+8), load8(pt, 8*k+264)
		store8(c.Mul(t0).Add(s.Mul(t1)), pr, 8*k+8)
		store8(c.Mul(t1).Sub(s.Mul(t0)), pi, 8*k+8)
	}
	archsimd.ClearAVXUpperBits()
}

func foldOut(v, c, s []float32) {
	if !avx2 {
		foldOutGo(v, c, s)
		return
	}
	n := len(c) &^ 15
	to, pc, ps := unsafe.Pointer(&v[:2*n][0]), unsafe.Pointer(&c[0]), unsafe.Pointer(&s[:n][0])
	sign := archsimd.BroadcastUint32x8(1 << 31)
	for i := 0; i < n; i += 16 {
		c, s := load8(pc, i), load8(ps, i)
		store8(s.Sub(c), to, i)
		store8(c.Add(s), to, 2*n-8-i)
		c, s = load8(pc, i+8), load8(ps, i+8)
		store8(s.ToBits().Xor(sign).BitsToFloat32().Sub(c), to, i+8)
		store8(c.Sub(s), to, 2*n-16-i)
	}
	archsimd.ClearAVXUpperBits()
}

func windowOut(dst, v, w []float32) {
	n := len(dst) &^ 7
	if !avx2 || n == 0 {
		windowOutGo(dst, v, w)
		return
	}
	to, a, b := unsafe.Pointer(&dst[0]), unsafe.Pointer(&v[:20*n][0]), unsafe.Pointer(&w[:10*n][0])
	for k := 0; k < n; k += 8 {
		x := load8(a, k+18*n).Mul(load8(b, k))
		x = x.Add(load8(a, k+17*n).Mul(load8(b, k+n)))
		x = x.Add(load8(a, k+14*n).Mul(load8(b, k+2*n)))
		x = x.Add(load8(a, k+13*n).Mul(load8(b, k+3*n)))
		x = x.Add(load8(a, k+10*n).Mul(load8(b, k+4*n)))
		x = x.Add(load8(a, k+9*n).Mul(load8(b, k+5*n)))
		x = x.Add(load8(a, k+6*n).Mul(load8(b, k+6*n)))
		x = x.Add(load8(a, k+5*n).Mul(load8(b, k+7*n)))
		x = x.Add(load8(a, k+2*n).Mul(load8(b, k+8*n)))
		x = x.Add(load8(a, k+n).Mul(load8(b, k+9*n)))
		store8(x, to, k)
	}
	archsimd.ClearAVXUpperBits()
}

func correlate(sums *[8][32]float32, low []lowSlot) {
	if !avx2 {
		correlateGo(sums, low)
		return
	}
	to, from := unsafe.Pointer(sums), unsafe.Pointer(&low[0])
	n := len(low)
	const im, next = 32, 64
	for p := 0; p < 32; p += 8 {
		var r01, i01, r02, i02, r12, i12, r11, r22 archsimd.Float32x8
		at := unsafe.Add(from, 4*p)
		x2, y2, x1, y1 := load8(at, 0), load8(at, im), load8(at, next), load8(at, next+im)
		for range n - 2 {
			x0, y0 := load8(at, 2*next), load8(at, 2*next+im)
			r01 = r01.Add(x0.Mul(x1).Add(y0.Mul(y1)))
			i01 = i01.Add(y0.Mul(x1).Sub(x0.Mul(y1)))
			r02 = r02.Add(x0.Mul(x2).Add(y0.Mul(y2)))
			i02 = i02.Add(y0.Mul(x2).Sub(x0.Mul(y2)))
			r12 = r12.Add(x1.Mul(x2).Add(y1.Mul(y2)))
			i12 = i12.Add(y1.Mul(x2).Sub(x1.Mul(y2)))
			r11 = r11.Add(x1.Mul(x1).Add(y1.Mul(y1)))
			r22 = r22.Add(x2.Mul(x2).Add(y2.Mul(y2)))
			x2, y2, x1, y1 = x1, y1, x0, y0
			at = unsafe.Add(at, 4*next)
		}
		store8(r01, to, p)
		store8(i01, to, p+32)
		store8(r02, to, p+64)
		store8(i02, to, p+96)
		store8(r12, to, p+128)
		store8(i12, to, p+160)
		store8(r11, to, p+192)
		store8(r22, to, p+224)
	}
	archsimd.ClearAVXUpperBits()
}

func predict(dst *slot, x *[3]lowSlot, c *[4][64]float32, k, p, n int) {
	if avx2 && k >= 0 && p >= 0 && p+n <= 32 {
		to, from, pc := unsafe.Pointer(dst), unsafe.Pointer(x), unsafe.Pointer(c)
		// The last vector can go over the end, but not out of the arrays: what it writes there
		// belongs to subbands that are written later. Close to the end of x it starts earlier
		// instead, and makes some values again.
		done := 0
		for n > 0 && k <= 64-8 {
			if back := p - (32 - 8); back > 0 {
				if back > done {
					break
				}
				k, p, n, done = k-back, p-back, n+back, done-back
			}
			ar, ai, br, bi := load8(pc, k), load8(pc, k+64), load8(pc, k+128), load8(pc, k+192)
			x2, y2, x1, y1 := load8(from, p), load8(from, p+32), load8(from, p+64), load8(from, p+96)
			store8(load8(from, p+128).Add(ar.Mul(x1)).Sub(ai.Mul(y1)).Add(br.Mul(x2)).Sub(bi.Mul(y2)), to, k)
			store8(load8(from, p+160).Add(ar.Mul(y1)).Add(ai.Mul(x1)).Add(br.Mul(y2)).Add(bi.Mul(x2)), to, k+64)
			k, p, n, done = k+8, p+8, n-8, done+8
		}
		archsimd.ClearAVXUpperBits()
	}
	predictGo(dst, x, c, k, p, n)
}

func addPowers(sums *[maxReplica]float32, re, im []float32) {
	im = im[:len(re)]
	m := 0
	if avx2 && len(re) >= 8 {
		to, x, y := unsafe.Pointer(sums), unsafe.Pointer(&re[0]), unsafe.Pointer(&im[0])
		for ; m+8 <= len(re) && m+8 <= maxReplica; m += 8 {
			a, b := load8(x, m), load8(y, m)
			store8(load8(to, m).Add(a.Mul(a).Add(b.Mul(b))), to, m)
		}
		archsimd.ClearAVXUpperBits()
	}
	addPowersGo(sums, re, im, m)
}

func shape(re, im []float32, g, q *[maxReplica]float32, noise *[2][512 + maxReplica]float32, at int) {
	im = im[:len(re)]
	x, y := noise[0][at:][:len(re)], noise[1][at:][:len(re)]
	m := 0
	if avx2 && len(re) >= 8 {
		pr, pi, pg, pq, px, py := unsafe.Pointer(&re[0]), unsafe.Pointer(&im[0]), unsafe.Pointer(g), unsafe.Pointer(q), unsafe.Pointer(&x[0]), unsafe.Pointer(&y[0])
		for ; m+8 <= len(re) && m+8 <= maxReplica; m += 8 {
			g, q := load8(pg, m), load8(pq, m)
			store8(load8(pr, m).Mul(g).Add(q.Mul(load8(px, m))), pr, m)
			store8(load8(pi, m).Mul(g).Add(q.Mul(load8(py, m))), pi, m)
		}
		archsimd.ClearAVXUpperBits()
	}
	shapeGo(re, im, g, q, noise, at, m)
}

func scatter(out *part, in *[2][maxParts]float32, lines *[3]*[2][maxParts]float32, l *psLayout, gain *[maxParts]float32) {
	if !avx2 {
		scatterGo(out, in, lines, l, gain)
		return
	}
	const im = maxParts
	to, from, pg, pt := unsafe.Pointer(out), unsafe.Pointer(in), unsafe.Pointer(gain), unsafe.Pointer(&l.turn)
	tiny := archsimd.BroadcastFloat32x8(nearZero)
	// This goes past the end of what is needed, where there are other values that nothing uses.
	for k := 0; k < l.passed; k += 8 {
		x, y, t0, t1 := load8(from, k), load8(from, k+im), load8(pt, k), load8(pt, k+im)
		re, i := x.Mul(t0).Sub(y.Mul(t1)).Add(tiny), x.Mul(t1).Add(y.Mul(t0))
		for m := range lines { // a copy of them would use slow instructions
			p, turns := unsafe.Pointer(lines[m]), unsafe.Pointer(&l.turns[m])
			a := load8(unsafe.Pointer(&l.decays[m]), k)
			x, y, t0, t1 := load8(p, k), load8(p, k+im), load8(turns, k), load8(turns, k+im)
			r2 := x.Mul(t0).Sub(y.Mul(t1)).Sub(a.Mul(re))
			i2 := x.Mul(t1).Add(y.Mul(t0)).Sub(a.Mul(i))
			store8(re.Add(a.Mul(r2)), p, k)
			store8(i.Add(a.Mul(i2)), p, k+im)
			re, i = r2, i2
		}
		g := load8(pg, k)
		store8(re.Mul(g), to, k)
		store8(i.Mul(g), to, k+im)
	}
	archsimd.ClearAVXUpperBits()
}

func blend(a, b *part, h, step *[8][maxParts]float32, n int) {
	if !avx2 {
		blendGo(a, b, h, step, n)
		return
	}
	const im = maxParts
	pa, pb, ph, ps := unsafe.Pointer(a), unsafe.Pointer(b), unsafe.Pointer(h), unsafe.Pointer(step)
	for k := 0; k < n && k < maxParts; k += 8 {
		next := func(j int) archsimd.Float32x8 {
			v := load8(ph, j*im+k).Add(load8(ps, j*im+k))
			store8(v, ph, j*im+k)
			return v
		}
		ar, ai, br, bi := load8(pa, k), load8(pa, k+im), load8(pb, k), load8(pb, k+im)
		h0, h2, h4, h6 := next(0), next(2), next(4), next(6)
		store8(h0.Mul(ar).Add(h2.Mul(br)).Sub(h4.Mul(ai)).Sub(h6.Mul(bi)), pa, k)
		store8(h0.Mul(ai).Add(h2.Mul(bi)).Add(h4.Mul(ar)).Add(h6.Mul(br)), pa, k+im)
		h1, h3, h5, h7 := next(1), next(3), next(5), next(7)
		store8(h1.Mul(ar).Add(h3.Mul(br)).Sub(h5.Mul(ai)).Sub(h7.Mul(bi)), pb, k)
		store8(h1.Mul(ai).Add(h3.Mul(bi)).Add(h5.Mul(ar)).Add(h7.Mul(br)), pb, k+im)
	}
	archsimd.ClearAVXUpperBits()
}

func blendReal(a, b *part, h, step *[4][maxParts]float32, n int) {
	if !avx2 {
		blendRealGo(a, b, h, step, n)
		return
	}
	const im = maxParts
	pa, pb, ph, ps := unsafe.Pointer(a), unsafe.Pointer(b), unsafe.Pointer(h), unsafe.Pointer(step)
	for k := 0; k < n && k < maxParts; k += 8 {
		h0, h1 := load8(ph, k).Add(load8(ps, k)), load8(ph, im+k).Add(load8(ps, im+k))
		h2, h3 := load8(ph, 2*im+k).Add(load8(ps, 2*im+k)), load8(ph, 3*im+k).Add(load8(ps, 3*im+k))
		store8(h0, ph, k)
		store8(h1, ph, im+k)
		store8(h2, ph, 2*im+k)
		store8(h3, ph, 3*im+k)
		ar, ai, br, bi := load8(pa, k), load8(pa, k+im), load8(pb, k), load8(pb, k+im)
		store8(h0.Mul(ar).Add(h2.Mul(br)), pa, k)
		store8(h0.Mul(ai).Add(h2.Mul(bi)), pa, k+im)
		store8(h1.Mul(ar).Add(h3.Mul(br)), pb, k)
		store8(h1.Mul(ai).Add(h3.Mul(bi)), pb, k+im)
	}
	archsimd.ClearAVXUpperBits()
}
