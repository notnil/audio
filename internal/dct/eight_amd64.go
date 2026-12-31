//go:build goexperiment.simd && amd64 && !nosimd

package dct

import "simd/archsimd"

func (p *Plan) beforeEight(re, im, src []float32, back bool) {
	if !avx2 {
		p.beforeEightGo(re, im, src, back)
		return
	}
	n := len(p.cos)
	sin := p.sin[:n]
	for i, c := range p.cos {
		c, s := archsimd.BroadcastFloat32x8(c), archsimd.BroadcastFloat32x8(sin[i])
		a := archsimd.LoadFloat32x8Array((*[8]float32)(src[16*i:]))
		b := archsimd.LoadFloat32x8Array((*[8]float32)(src[8*(2*n-1-2*i):]))
		if back {
			a, b = b, a
		}
		a.Mul(c).Add(b.Mul(s)).StoreArray((*[8]float32)(re[8*i:]))
		b.Mul(c).Sub(a.Mul(s)).StoreArray((*[8]float32)(im[8*i:]))
	}
	archsimd.ClearAVXUpperBits()
}

func (p *Plan) afterEight(dst, re, im []float32) {
	if !avx2 {
		p.afterEightGo(dst, re, im)
		return
	}
	n := len(p.cos)
	sin := p.sin[:n]
	for i, c := range p.cos {
		c, s := archsimd.BroadcastFloat32x8(c), archsimd.BroadcastFloat32x8(sin[i])
		a := archsimd.LoadFloat32x8Array((*[8]float32)(re[8*i:]))
		b := archsimd.LoadFloat32x8Array((*[8]float32)(im[8*i:]))
		a.Mul(c).Add(b.Mul(s)).StoreArray((*[8]float32)(dst[16*i:]))
		a.Mul(s).Sub(b.Mul(c)).StoreArray((*[8]float32)(dst[8*(2*n-1-2*i):]))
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
	var t [64]float32
	for ; len(src) >= 64; dst, src = dst[min(8, len(dst)):], src[64:] {
		x := (*[64]float32)(src)
		transpose(&t,
			archsimd.LoadFloat32x8Array((*[8]float32)(x[0:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[8:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[16:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[24:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[32:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[40:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[48:])),
			archsimd.LoadFloat32x8Array((*[8]float32)(x[56:])))
		for j := range 8 {
			archsimd.LoadFloat32x8Array((*[8]float32)(t[8*j:])).StoreArray((*[8]float32)(dst[stride*j:]))
		}
	}
	archsimd.ClearAVXUpperBits()
}
