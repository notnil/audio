//go:build goexperiment.simd && amd64 && !nosimd

package vorbis

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

func decouple(m, a []float32) {
	a = a[:len(m)]
	if avx2 && len(m) >= 8 {
		zero, sign := archsimd.BroadcastFloat32x8(0), archsimd.BroadcastUint32x8(1<<31)
		for len(m) >= 8 && len(a) >= 8 {
			x, y := archsimd.LoadFloat32x8(m), archsimd.LoadFloat32x8(a)
			d := y.IfElse(x.Greater(zero), y.ToBits().Xor(sign).BitsToFloat32())
			up := y.Greater(zero)
			x.IfElse(up, x.Add(d)).Store(m)
			x.Sub(d).IfElse(up, x).Store(a)
			m, a = m[8:], a[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	decoupleGo(m, a)
}

func apart(a, b, both []float32) {
	b, both = b[:len(a)], both[:2*len(a)]
	if avx2 && len(a) >= 8 {
		for len(a) >= 8 && len(b) >= 8 && len(both) >= 16 {
			x, y := archsimd.LoadFloat32x8(both), archsimd.LoadFloat32x8(both[8:])
			x, y = x.ConcatPermute128Scalars(0, 2, y), x.ConcatPermute128Scalars(1, 3, y)
			x.ConcatPermuteScalarsGrouped(0, 2, 4, 6, y).Store(a)
			x.ConcatPermuteScalarsGrouped(1, 3, 5, 7, y).Store(b)
			a, b, both = a[8:], b[8:], both[16:]
		}
		archsimd.ClearAVXUpperBits()
	}
	apartGo(a, b, both)
}
