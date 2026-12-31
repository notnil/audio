//go:build goexperiment.simd && amd64 && !nosimd

package dct

import "simd/archsimd"

var reversed = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}

// Overlap joins the mirrored halves of two blocks where one fades into the other. Out and w,
// the rising half of the window, have twice the length of the others.
func Overlap(out, a, b, w []float32) {
	n := len(w) / 2
	i := 0
	if avx2 {
		back := archsimd.LoadUint32x8Array(&reversed)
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

// Mirror sets dst to src backward with the opposite sign.
func Mirror(dst, src []float32) {
	n := len(dst)
	i := 0
	if avx2 {
		back, sign := archsimd.LoadUint32x8Array(&reversed), archsimd.BroadcastUint32x8(1<<31)
		for ; i+8 <= n; i += 8 {
			v := archsimd.LoadFloat32x8(src[n-8-i:]).Permute(back)
			v.ToBits().Xor(sign).BitsToFloat32().Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	mirrorGo(dst, src, i)
}
