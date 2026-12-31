//go:build goexperiment.simd && amd64 && !nosimd

package dct

import (
	"simd/archsimd"
	"unsafe"
)

func load8(p unsafe.Pointer, i int) archsimd.Float32x8 {
	return archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(p, 4*i)))
}

func store8(v archsimd.Float32x8, p unsafe.Pointer, i int) {
	v.StoreArray((*[8]float32)(unsafe.Add(p, 4*i)))
}

func (e *Eight) before(re, im, src []float32, back bool) {
	if !avx2 {
		e.p.beforeEightGo(re, im, src, back)
		return
	}
	n := len(e.turns) / 2
	pr, pi, pt := unsafe.Pointer(&re[:n][0]), unsafe.Pointer(&im[:n][0]), unsafe.Pointer(&e.turns[0])
	x, y, step := unsafe.Pointer(&src[0]), unsafe.Pointer(&src[:2*n][2*n-8]), 64
	if back {
		x, y, step = y, x, -step
	}
	for i := 0; i < n; i += 8 {
		c, s := load8(pt, 2*i), load8(pt, 2*i+8)
		a, b := load8(x, 0), load8(y, 0)
		store8(a.Mul(c).Add(b.Mul(s)), pr, i)
		store8(b.Mul(c).Sub(a.Mul(s)), pi, i)
		if i+8 < n {
			x, y = unsafe.Add(x, step), unsafe.Add(y, -step)
		}
	}
	archsimd.ClearAVXUpperBits()
}

func (e *Eight) after(dst, re, im []float32) {
	if !avx2 {
		e.p.afterEightGo(dst, re, im)
		return
	}
	n := len(e.turns) / 2
	pr, pi, pt, to := unsafe.Pointer(&re[:n][0]), unsafe.Pointer(&im[:n][0]), unsafe.Pointer(&e.turns[0]), unsafe.Pointer(&dst[:2*n][0])
	for i := 0; i < n; i += 8 {
		c, s := load8(pt, 2*i), load8(pt, 2*i+8)
		a, b := load8(pr, i), load8(pi, i)
		store8(a.Mul(c).Add(b.Mul(s)), to, 2*i)
		store8(a.Mul(s).Sub(b.Mul(c)), to, 2*n-8-2*i)
	}
	archsimd.ClearAVXUpperBits()
}

// Columns sets dst[8·i+j] to src[stride·j+i], for as many i as there is room, which must be a
// multiple of eight.
func Columns(dst, src []float32, stride int) {
	if !avx2 {
		columnsGo(dst, src, stride)
		return
	}
	for ; len(dst) >= 64; dst, src = dst[64:], src[min(8, len(src)):] {
		transpose((*[64]float32)(dst),
			archsimd.LoadFloat32x8Array((*[8]float32)(src)),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[2*stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[3*stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[4*stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[5*stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[6*stride:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(src[7*stride:])))
	}
	archsimd.ClearAVXUpperBits()
}

// Rows is the opposite of Columns: it sets dst[stride·j+i] to src[8·i+j].
func Rows(dst, src []float32, stride int) {
	if !avx2 {
		rowsGo(dst, src, stride)
		return
	}
	for ; len(src) >= 64; dst, src = dst[min(8, len(dst)):], src[64:] {
		x := unsafe.Pointer((*[64]float32)(src))
		spread(unsafe.Pointer(&dst[:7*stride+8][0]), 4*stride, load8(x, 0), load8(x, 8), load8(x, 16), load8(x, 24),
			load8(x, 32), load8(x, 40), load8(x, 48), load8(x, 56))
	}
	archsimd.ClearAVXUpperBits()
}
