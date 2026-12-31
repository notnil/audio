//go:build goexperiment.simd && amd64 && !nosimd

package dct

import (
	"simd/archsimd"
	"unsafe"
)

var reversed = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}

// Overlap joins the mirrored halves of two blocks where one fades into the other. Out and w,
// the rising half of the window, have twice the length of the others.
func Overlap(out, a, b, w []float32) {
	n := len(w) / 2
	i := 0
	if avx2 && n >= 8 {
		back := archsimd.LoadUint32x8Array(&reversed)
		to, pa, pb, pw := unsafe.Pointer(&out[:2*n][0]), unsafe.Pointer(&a[:n][0]), unsafe.Pointer(&b[:n][0]), unsafe.Pointer(&w[0])
		for ; i+8 <= n; i += 8 {
			j := 2*n - 8 - i
			x, y := load8(pa, i), load8(pb, i)
			up, down := load8(pw, i), load8(pw, j).Permute(back)
			store8(x.Mul(down).Add(y.Mul(up)), to, i)
			store8(x.Mul(up).Sub(y.Mul(down)).Permute(back), to, j)
		}
		archsimd.ClearAVXUpperBits()
	}
	overlapGo(out, a, b, w, i)
}

// Mirror sets dst to src backward with the opposite sign.
func Mirror(dst, src []float32) {
	n := len(dst)
	i := 0
	if avx2 && n >= 8 {
		to, from := unsafe.Pointer(&dst[0]), unsafe.Pointer(&src[:n][0])
		back, sign := archsimd.LoadUint32x8Array(&reversed), archsimd.BroadcastUint32x8(1<<31)
		for ; i+8 <= n; i += 8 {
			v := load8(from, n-8-i).Permute(back)
			store8(v.ToBits().Xor(sign).BitsToFloat32(), to, i)
		}
		archsimd.ClearAVXUpperBits()
	}
	mirrorGo(dst, src, i)
}
