//go:build goexperiment.simd && amd64 && !nosimd

package opus

import "simd/archsimd"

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
