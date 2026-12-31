//go:build goexperiment.simd && amd64 && !nosimd

package aac

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

var backward = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}

func overlap(out, a, b, w []float32) {
	n := len(w) / 2
	i := 0
	if avx2 {
		back := archsimd.LoadUint32x8Array(&backward)
		for ; i+8 <= n; i += 8 {
			j := 2*n - 8 - i
			x, y := archsimd.LoadFloat32x8(a[i:]), archsimd.LoadFloat32x8(b[i:])
			up, down := archsimd.LoadFloat32x8(w[i:]), archsimd.LoadFloat32x8(w[j:]).Permute(back)
			x.Mul(down).Add(y.Mul(up)).Store(out[i:])
			x.Mul(up).Sub(y.Mul(down)).Permute(back).Store(out[j:])
		}
		archsimd.ClearAVXUpperBits()
	}
	overlapGo(out, a, b, w, i)
}

func mirror(dst, src []float32) {
	n := len(dst)
	i := 0
	if avx2 {
		back, sign := archsimd.LoadUint32x8Array(&backward), archsimd.BroadcastUint32x8(1<<31)
		for ; i+8 <= n; i += 8 {
			v := archsimd.LoadFloat32x8(src[n-8-i:]).Permute(back)
			v.ToBits().Xor(sign).BitsToFloat32().Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	mirrorGo(dst, src, i)
}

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
