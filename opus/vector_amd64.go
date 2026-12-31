//go:build goexperiment.simd && amd64 && !nosimd

package opus

import (
	"math"
	"math/bits"
	"simd/archsimd"
	"unsafe"
)

var avx2 = archsimd.X86.AVX2()

var backward = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}

func dot(a, b []float32) float32 {
	b = b[:len(a)]
	if !avx2 || len(a) < 8 {
		return dotGo(a, b)
	}
	sum := archsimd.LoadFloat32x8(a).Mul(archsimd.LoadFloat32x8(b))
	a, b = a[8:], b[8:]
	for len(a) >= 8 && len(b) >= 8 {
		sum = sum.Add(archsimd.LoadFloat32x8(a).Mul(archsimd.LoadFloat32x8(b)))
		a, b = a[8:], b[8:]
	}
	var t [8]float32
	sum.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return dotRest(&t, a, b)
}

func scaleTo(dst, src []float32, v float32) {
	src = src[:len(dst)]
	if avx2 && len(dst) >= 8 {
		w := archsimd.BroadcastFloat32x8(v)
		for len(dst) >= 8 && len(src) >= 8 {
			archsimd.LoadFloat32x8(src).Mul(w).Store(dst)
			dst, src = dst[8:], src[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	scaleToGo(dst, src, v)
}

func addTo(dst, src []float32) {
	src = src[:len(dst)]
	if avx2 && len(dst) >= 8 {
		for len(dst) >= 8 && len(src) >= 8 {
			archsimd.LoadFloat32x8(dst).Add(archsimd.LoadFloat32x8(src)).Store(dst)
			dst, src = dst[8:], src[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	addToGo(dst, src)
}

func reverse(dst, src []float32) {
	src = src[:len(dst)]
	if avx2 && len(dst) >= 8 {
		back := archsimd.LoadUint32x8Array(&backward)
		for len(dst) >= 8 && len(src) >= 8 {
			archsimd.LoadFloat32x8(src[len(src)-8:]).Permute(back).Store(dst)
			dst, src = dst[8:], src[:len(src)-8]
		}
		archsimd.ClearAVXUpperBits()
	}
	reverseGo(dst, src)
}

func unmix(x, y []float32, mid, l, r float32) {
	y = y[:len(x)]
	if avx2 && len(x) >= 8 {
		vm, vl, vr := archsimd.BroadcastFloat32x8(mid), archsimd.BroadcastFloat32x8(l), archsimd.BroadcastFloat32x8(r)
		for len(x) >= 8 && len(y) >= 8 {
			m, s := archsimd.LoadFloat32x8(x).Mul(vm), archsimd.LoadFloat32x8(y)
			vl.Mul(m.Sub(s)).Store(x)
			vr.Mul(m.Add(s)).Store(y)
			x, y = x[8:], y[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	unmixGo(x, y, mid, l, r)
}

// combSteady works on eight samples at once, since periods are longer than that.
func combSteady(dst, src []float32, period int, w *[3]float32) {
	i := 0
	if avx2 && period >= minPeriod {
		w0, w1, w2 := archsimd.BroadcastFloat32x8(w[0]), archsimd.BroadcastFloat32x8(w[1]), archsimd.BroadcastFloat32x8(w[2])
		for ; i+8 <= len(dst); i += 8 {
			s := src[i:][:12]
			a := archsimd.LoadFloat32x8(s[3:]).Add(archsimd.LoadFloat32x8(s[1:]))
			b := archsimd.LoadFloat32x8(s[4:]).Add(archsimd.LoadFloat32x8(s))
			v := archsimd.LoadFloat32x8(src[i+period+2:]).Add(w0.Mul(archsimd.LoadFloat32x8(s[2:])))
			v.Add(w1.Mul(a)).Add(w2.Mul(b)).Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	combSteadyGo(dst, src, period, w, i)
}

// pairs has the coefficients of phases 0, 4 and 2 for two neighboring samples each.
var pairs = func() (t [3][4][16]int16) {
	for i, phase := range []int{0, 4, 2} {
		a, b := &resampleFilter[2*phase], &resampleFilter[11-2*phase]
		w := [8]int32{a[0], a[1], a[2], a[3], b[3], b[2], b[1], b[0]}
		for j := range t[i] {
			for k := range 8 {
				t[i][j][2*k], t[i][j][2*k+1] = int16(w[2*j]), int16(w[2*j+1])
			}
		}
	}
	return t
}()

// resampleWide does the work of resample for a step of 4, and returns how many samples
// are done. It makes 24 at once: every third one uses the same coefficients.
func resampleWide(out []float32, x []int16) int {
	if !avx2 {
		return 0
	}
	done := 0
	least, most := archsimd.BroadcastInt32x8(-1<<15), archsimd.BroadcastInt32x8(1<<15-1)
	one, unit := archsimd.BroadcastInt32x8(1), archsimd.BroadcastFloat32x8(1./32768)
	var t [3][8]uint32 // floating point, but moved as integers, as the compiler uses SSE for others
	for at := 0; done+24 <= len(out) && at+24 <= len(x); done, at = done+24, at+16 {
		for i := range t {
			w := &pairs[i]
			p := x[at+i/2:][:23]
			v := archsimd.LoadInt16x16(p).DotProductPairs(archsimd.LoadInt16x16Array(&w[0]))
			v = v.Add(archsimd.LoadInt16x16(p[2:]).DotProductPairs(archsimd.LoadInt16x16Array(&w[1])))
			v = v.Add(archsimd.LoadInt16x16(p[4:]).DotProductPairs(archsimd.LoadInt16x16Array(&w[2])))
			v = v.Add(archsimd.LoadInt16x16(p[6:]).DotProductPairs(archsimd.LoadInt16x16Array(&w[3])))
			v = v.ShiftAllRight(14).Add(one).ShiftAllRight(1).Max(least).Min(most)
			v.ConvertToFloat32().Mul(unit).ToBits().StoreArray(&t[i])
		}
		o := (*[24]uint32)(unsafe.Pointer((*[24]float32)(out[done:])))
		for j := range 8 {
			o[3*j], o[3*j+1], o[3*j+2] = t[0][j], t[1][j], t[2][j]
		}
	}
	archsimd.ClearAVXUpperBits()
	return done
}

var (
	swapHalves = [8]uint32{4, 5, 6, 7, 0, 1, 2, 3}
	swapPairs  = [8]uint32{2, 3, 0, 1, 6, 7, 4, 5}
	swapOnes   = [8]uint32{1, 0, 3, 2, 5, 4, 7, 6}
)

// ones and twos have a number in one place, and everywhere has the indices that put the number of a
// place into all.
var ones, twos, everywhere = func() (a, b [8][8]float32, c [8][8]uint32) {
	for i := range a {
		a[i][i], b[i][i] = 1, 2
		for j := range c[i] {
			c[i][j] = uint32(i)
		}
	}
	return a, b, c
}()

func (p *finder) place(n, left int, xy, yy float32) float32 {
	if !avx2 || n < 8 || left <= 0 {
		return p.placeGo(n, left, xy, yy)
	}
	end := (n + 7) &^ 7
	for i := n; i < end; i++ {
		p.m[i], p.y[i], p.z[i] = 0, 1e30, 0 // never the best
	}
	// Everything stays in vectors, as the compiler uses old instructions for single numbers.
	a, b, one, least := all(xy), all(yy), all(1), all(-1)
	halves, pairs, singles := archsimd.LoadUint32x8Array(&swapHalves), archsimd.LoadUint32x8Array(&swapPairs), archsimd.LoadUint32x8Array(&swapOnes)
	var near [len(p.m) / 8]vec
	for ; left > 0; left-- {
		b = b.Add(one)
		most := least
		for i := 0; i <= len(p.m)-8 && i < end; i += 8 {
			u := a.Add(archsimd.LoadFloat32x8Array((*[8]float32)(p.m[i:])))
			v := u.Mul(u).Div(b.Add(archsimd.LoadFloat32x8Array((*[8]float32)(p.y[i:]))))
			near[i/8] = v
			most = most.Max(v)
		}
		most = most.Max(most.Permute(halves))
		most = most.Max(most.Permute(pairs))
		most = most.Max(most.Permute(singles))
		for i := range near[:end/8] {
			if k := near[i].Equal(most).ToBits(); k != 0 {
				lane := bits.TrailingZeros8(k) & 7
				spread := archsimd.LoadUint32x8Array(&everywhere[lane])
				m, y, z := (*[8]float32)(p.m[8*i:]), (*[8]float32)(p.y[8*i:]), (*[8]float32)(p.z[8*i:])
				v := archsimd.LoadFloat32x8Array(y)
				a = a.Add(archsimd.LoadFloat32x8Array(m).Permute(spread))
				b = b.Add(v.Permute(spread))
				v.Add(archsimd.LoadFloat32x8Array(&twos[lane])).StoreArray(y)
				archsimd.LoadFloat32x8Array(z).Add(archsimd.LoadFloat32x8Array(&ones[lane])).StoreArray(z)
				break
			}
		}
	}
	var t [8]float32
	b.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return t[0]
}

func (p *finder) load(x []float32) {
	i := 0
	if avx2 && len(x) >= 8 {
		abs, zero := archsimd.BroadcastUint32x8(1<<31-1), vec{}
		for ; i+8 <= len(x) && i <= len(p.m)-8; i += 8 {
			put(p.m[i:], get(x[i:]).ToBits().And(abs).BitsToFloat32())
			put(p.y[i:], zero)
			put(p.z[i:], zero)
		}
		archsimd.ClearAVXUpperBits()
	}
	p.loadGo(x, i)
}

func (p *finder) store(x []float32) {
	i := 0
	if avx2 && len(x) >= 8 {
		sign, zero := archsimd.BroadcastUint32x8(1<<31), archsimd.Uint32x8{}
		for ; i+8 <= len(x) && i <= len(p.z)-8; i += 8 {
			z := get(p.z[i:]).ToBits()
			none := z.Equal(zero).ToInt32x8().ToBits()
			put(x[i:], z.Or(get(x[i:]).ToBits().And(sign).AndNot(none)).BitsToFloat32())
		}
		archsimd.ClearAVXUpperBits()
	}
	p.storeGo(x, i)
}

func (p *finder) project(n int, r float32) (int32, float32, float32) {
	if !avx2 || n < 8 {
		return p.projectGo(n, r)
	}
	for i := n; i < (n+7)&^7; i++ {
		p.m[i] = 0
	}
	var used archsimd.Int32x8
	var xy, yy vec
	scale, two := all(r), all(2)
	for i := 0; i < n && i <= len(p.m)-8; i += 8 {
		m := get(p.m[i:])
		w := m.Mul(scale).ConvertToInt32()
		f := w.ConvertToFloat32()
		put(p.y[i:], f.Mul(two))
		put(p.z[i:], f)
		used = used.Add(w)
		xy, yy = xy.Add(m.Mul(f)), yy.Add(f.Mul(f))
	}
	var s, t [8]float32
	var u [8]int32
	xy.StoreArray(&s)
	yy.StoreArray(&t)
	used.StoreArray(&u)
	archsimd.ClearAVXUpperBits()
	return u[0] + u[1] + u[2] + u[3] + u[4] + u[5] + u[6] + u[7], dotRest(&s, nil, nil), dotRest(&t, nil, nil)
}

func total(x []float32) float32 {
	var t [8]float32
	if avx2 && len(x) >= 8 {
		var sum vec
		for ; len(x) >= 8; x = x[8:] {
			sum = sum.Add(get(x))
		}
		sum.StoreArray(&t)
		archsimd.ClearAVXUpperBits()
	}
	return totalGo(x, &t)
}

func sumAbs(x []float32) float32 {
	if !avx2 {
		return sumAbsGo(x)
	}
	abs := archsimd.BroadcastUint32x8(1<<31 - 1)
	var sum vec
	for ; len(x) >= 8; x = x[8:] {
		sum = sum.Add(get(x).ToBits().And(abs).BitsToFloat32())
	}
	var t [8]float32
	sum.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return dotRest(&t, nil, nil)
}

func addHalves(dst, x []float32) {
	if avx2 && len(dst) >= 8 {
		order := archsimd.LoadUint32x8Array(&evenOdd)
		quarter, half := all(0.25), all(0.5)
		for len(dst) >= 8 && len(x) >= 18 {
			a, b, c, d := get(x), get(x[8:]), get(x[2:]), get(x[10:])
			first := a.ConcatPermuteScalarsGrouped(0, 2, 4, 6, b)
			last := c.ConcatPermuteScalarsGrouped(0, 2, 4, 6, d)
			middle := a.ConcatPermuteScalarsGrouped(1, 3, 5, 7, b)
			v := first.Add(last).Mul(quarter).Add(middle.Mul(half)).Permute(order)
			put(dst, get(dst).Add(v))
			dst, x = dst[8:], x[16:]
		}
		archsimd.ClearAVXUpperBits()
	}
	addHalvesGo(dst, x)
}

func accumulate(out, weights []float32, stride int, in []float32) {
	if !avx2 || len(out)&7 != 0 {
		accumulateGo(out, weights, stride, in)
		return
	}
	for i := 0; i+8 <= len(out); i += 8 {
		sum := get(out[i:])
		for j := range in {
			sum = sum.Add(get(weights[j*stride+i:]).Mul(archsimd.BroadcastFloat32x8(in[j])))
		}
		put(out[i:], sum)
	}
	archsimd.ClearAVXUpperBits()
}

func mix(dst, a, b []float32, v, w float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	i := 0
	if avx2 && len(dst) >= 8 {
		p, q := all(v), all(w)
		for ; i+8 <= len(dst); i += 8 {
			put(dst[i:], get(a[i:]).Mul(p).Add(get(b[i:]).Mul(q)))
		}
		archsimd.ClearAVXUpperBits()
	}
	mixGo(dst[i:], a[i:], b[i:], v, w)
}

func subtract(dst, a, b []float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	i := 0
	if avx2 && len(dst) >= 8 {
		for ; i+8 <= len(dst); i += 8 {
			put(dst[i:], get(a[i:]).Sub(get(b[i:])))
		}
		archsimd.ClearAVXUpperBits()
	}
	subtractGo(dst[i:], a[i:], b[i:])
}

func emphasize(dst, x []float32, m float32) float32 {
	if !avx2 || len(x) < 16 {
		return emphasizeGo(dst, x, m)
	}
	emphasizeGo(dst[:1], x[:1], m)
	scale, share := all(32768), all(emphasis)
	i := 1
	for ; i+8 <= len(x) && i+8 <= len(dst); i += 8 {
		put(dst[i:], get(x[i:]).Mul(scale).Sub(get(x[i-1:]).Mul(scale).Mul(share)))
	}
	archsimd.ClearAVXUpperBits()
	return emphasizeGo(dst[i:], x[i:], float32(emphasis*float32(32768*x[i-1])))
}

func haar(x []float32, stride int) {
	if !avx2 || stride < 8 {
		haarGo(x, stride)
		return
	}
	h := all(0.70710678)
	for i := 0; i+2*stride <= len(x); i += 2 * stride {
		a, b := x[i:][:stride], x[i+stride:][:stride]
		for len(a) >= 8 && len(b) >= 8 {
			u, v := get(a).Mul(h), get(b).Mul(h)
			put(a, u.Add(v))
			put(b, u.Sub(v))
			a, b = a[8:], b[8:]
		}
		// Strides are powers of two, so nothing is left.
	}
	archsimd.ClearAVXUpperBits()
}

func loudest(x []float32) float32 {
	if !avx2 || len(x) < 16 {
		return loudestGo(x)
	}
	mask := archsimd.BroadcastInt32x8(1<<31 - 1)
	var most archsimd.Int32x8
	rest := x
	for len(rest) >= 8 {
		most = most.Max(archsimd.LoadFloat32x8(rest).ToBits().BitsToInt32().And(mask))
		rest = rest[8:]
	}
	most = most.Max(archsimd.LoadFloat32x8(x[len(x)-8:]).ToBits().BitsToInt32().And(mask))
	var t [8]int32
	most.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return math.Float32frombits(uint32(max(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7])))
}

func filterFive(x []float32, q *[5]float32) {
	n := len(x)
	if avx2 && n >= 13 {
		a, b, c := archsimd.BroadcastFloat32x8(q[0]), archsimd.BroadcastFloat32x8(q[1]), archsimd.BroadcastFloat32x8(q[2])
		d, e := archsimd.BroadcastFloat32x8(q[3]), archsimd.BroadcastFloat32x8(q[4])
		for ; n >= 13; n -= 8 {
			t := x[n-13 : n][:13]
			sum := archsimd.LoadFloat32x8(t[5:]).Add(a.Mul(archsimd.LoadFloat32x8(t[4:])))
			sum = sum.Add(b.Mul(archsimd.LoadFloat32x8(t[3:]))).Add(c.Mul(archsimd.LoadFloat32x8(t[2:])))
			sum = sum.Add(d.Mul(archsimd.LoadFloat32x8(t[1:]))).Add(e.Mul(archsimd.LoadFloat32x8(t)))
			sum.Store(t[5:])
		}
		archsimd.ClearAVXUpperBits()
	}
	filterFiveGo(x[:n], q)
}

func countSmall(x []float32, w float32) (n [3]int) {
	if avx2 && len(x) >= 16 {
		scale := archsimd.BroadcastFloat32x8(w)
		a, b, c := archsimd.BroadcastFloat32x8(0.25), archsimd.BroadcastFloat32x8(0.0625), archsimd.BroadcastFloat32x8(0.015625)
		var na, nb, nc archsimd.Int32x8
		for len(x) >= 8 {
			v := archsimd.LoadFloat32x8(x)
			v = v.Mul(v).Mul(scale)
			na = na.Sub(v.Less(a).ToInt32x8())
			nb = nb.Sub(v.Less(b).ToInt32x8())
			nc = nc.Sub(v.Less(c).ToInt32x8())
			x = x[8:]
		}
		var t [3][8]int32
		na.StoreArray(&t[0])
		nb.StoreArray(&t[1])
		nc.StoreArray(&t[2])
		archsimd.ClearAVXUpperBits()
		for i := range t {
			for _, v := range t[i] {
				n[i] += int(v)
			}
		}
	}
	rest := countSmallGo(x, w)
	for i, v := range rest {
		n[i] += v
	}
	return n
}
