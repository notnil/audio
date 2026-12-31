//go:build goexperiment.simd && amd64 && !nosimd

package dct

import (
	"simd/archsimd"
	"unsafe"
)

var avx2 = archsimd.X86.AVX2()

func (t *pass) run(dr, di, sr, si []float32) {
	switch {
	case !avx2 || t.stride%8 != 0 && (t.stride != 1 || t.radix != 8 || t.groups < 8):
		t.runGo(dr, di, sr, si)
	case t.stride == 1:
		firstAVX2(dr, di, sr, si, t)
	case t.radix == 2:
		pass2AVX2(dr, di, sr, si, t)
	case t.radix == 3:
		pass3AVX2(dr, di, sr, si, t)
	case t.radix == 4:
		pass4AVX2(dr, di, sr, si, t)
	case t.radix == 5:
		pass5AVX2(dr, di, sr, si, t)
	default:
		pass8AVX2(dr, di, sr, si, t)
	}
}

// transpose stores eight vectors as columns.
func transpose(dst *[64]float32, a, b, c, d, e, f, g, h archsimd.Float32x8) {
	spread(unsafe.Pointer(dst), 32, a, b, c, d, e, f, g, h)
}

// spread stores eight vectors as columns of rows that are step bytes apart.
func spread(dst unsafe.Pointer, step int, a, b, c, d, e, f, g, h archsimd.Float32x8) {
	a, b = a.ConcatPermuteScalarsGrouped(0, 1, 4, 5, b), a.ConcatPermuteScalarsGrouped(2, 3, 6, 7, b)
	c, d = c.ConcatPermuteScalarsGrouped(0, 1, 4, 5, d), c.ConcatPermuteScalarsGrouped(2, 3, 6, 7, d)
	e, f = e.ConcatPermuteScalarsGrouped(0, 1, 4, 5, f), e.ConcatPermuteScalarsGrouped(2, 3, 6, 7, f)
	g, h = g.ConcatPermuteScalarsGrouped(0, 1, 4, 5, h), g.ConcatPermuteScalarsGrouped(2, 3, 6, 7, h)
	a, c, i, j := a.ConcatPermuteScalarsGrouped(0, 2, 4, 6, c), a.ConcatPermuteScalarsGrouped(1, 3, 5, 7, c), b.ConcatPermuteScalarsGrouped(0, 2, 4, 6, d), b.ConcatPermuteScalarsGrouped(1, 3, 5, 7, d)
	e, g, k, l := e.ConcatPermuteScalarsGrouped(0, 2, 4, 6, g), e.ConcatPermuteScalarsGrouped(1, 3, 5, 7, g), f.ConcatPermuteScalarsGrouped(0, 2, 4, 6, h), f.ConcatPermuteScalarsGrouped(1, 3, 5, 7, h)
	a.ConcatPermute128Scalars(0, 2, e).StoreArray((*[8]float32)(unsafe.Add(dst, 0*step)))
	c.ConcatPermute128Scalars(0, 2, g).StoreArray((*[8]float32)(unsafe.Add(dst, 1*step)))
	i.ConcatPermute128Scalars(0, 2, k).StoreArray((*[8]float32)(unsafe.Add(dst, 2*step)))
	j.ConcatPermute128Scalars(0, 2, l).StoreArray((*[8]float32)(unsafe.Add(dst, 3*step)))
	a.ConcatPermute128Scalars(1, 3, e).StoreArray((*[8]float32)(unsafe.Add(dst, 4*step)))
	c.ConcatPermute128Scalars(1, 3, g).StoreArray((*[8]float32)(unsafe.Add(dst, 5*step)))
	i.ConcatPermute128Scalars(1, 3, k).StoreArray((*[8]float32)(unsafe.Add(dst, 6*step)))
	j.ConcatPermute128Scalars(1, 3, l).StoreArray((*[8]float32)(unsafe.Add(dst, 7*step)))
}

var (
	even     = [8]uint32{0, 1, 4, 5, 2, 3, 6, 7} // after taking even ones in each half
	backward = [8]uint32{7, 6, 3, 2, 5, 4, 1, 0}
)

func (p *Plan) before(re, im, src []float32) {
	n := len(re)
	if !avx2 {
		p.beforeGo(re, im, src, 0)
		return
	}
	im, src, cos, sin := im[:n], src[:2*n], p.cos[:n], p.sin[:n]
	fwd, bwd := archsimd.LoadUint32x8Array(&even), archsimd.LoadUint32x8Array(&backward)
	i := 0
	from, pc, ps, pr, pi := unsafe.Pointer(&src[0]), unsafe.Pointer(&cos[0]), unsafe.Pointer(&sin[0]), unsafe.Pointer(&re[0]), unsafe.Pointer(&im[0])
	for ; i+8 <= n; i += 8 {
		a := load8(from, 2*i).ConcatPermuteScalarsGrouped(0, 2, 4, 6, load8(from, 2*i+8)).Permute(fwd)
		// The last of the odd ones comes first.
		b := load8(from, 2*n-16-2*i).ConcatPermuteScalarsGrouped(1, 3, 5, 7, load8(from, 2*n-8-2*i)).Permute(bwd)
		c, s := load8(pc, i), load8(ps, i)
		store8(a.Mul(c).Add(b.Mul(s)), pr, i)
		store8(b.Mul(c).Sub(a.Mul(s)), pi, i)
	}
	archsimd.ClearAVXUpperBits()
	p.beforeGo(re, im, src, i)
}

func (p *Plan) after(dst, re, im []float32) {
	n := len(re)
	if !avx2 {
		p.afterGo(dst, re, im, 0)
		return
	}
	im, dst, cos, sin := im[:n], dst[:2*n], p.cos[:n], p.sin[:n]
	// Each run of the loop makes 8 values at both ends, which belong between
	// those that the other end's runs make, so it handles both ends.
	back := archsimd.LoadUint32x8Array(&[8]uint32{7, 6, 5, 4, 3, 2, 1, 0})
	i := 0
	for ; 2*i+16 <= n; i += 8 {
		j := n - 8 - i
		a, b := archsimd.LoadFloat32x8Array((*[8]float32)(re[i:])), archsimd.LoadFloat32x8Array((*[8]float32)(im[i:]))
		c, s := archsimd.LoadFloat32x8Array((*[8]float32)(cos[i:])), archsimd.LoadFloat32x8Array((*[8]float32)(sin[i:]))
		low := a.Mul(c).Add(b.Mul(s))
		high := a.Mul(s).Sub(b.Mul(c)).Permute(back)
		a, b = archsimd.LoadFloat32x8Array((*[8]float32)(re[j:])), archsimd.LoadFloat32x8Array((*[8]float32)(im[j:]))
		c, s = archsimd.LoadFloat32x8Array((*[8]float32)(cos[j:])), archsimd.LoadFloat32x8Array((*[8]float32)(sin[j:]))
		low2 := a.Mul(s).Sub(b.Mul(c)).Permute(back)
		high2 := a.Mul(c).Add(b.Mul(s))
		zip((*[16]float32)(dst[2*i:]), low, low2)
		zip((*[16]float32)(dst[2*j:]), high2, high)
	}
	archsimd.ClearAVXUpperBits()
	for ; i < n-i; i++ { // the middle
		for _, i := range [2]int{i, n - 1 - i} {
			a, b, c, s := re[i], im[i], cos[i], sin[i]
			dst[2*i] = float32(a*c) + float32(b*s)
			dst[2*n-1-2*i] = float32(a*s) - float32(b*c)
		}
	}
}

// zip stores the values of two vectors in turns.
func zip(dst *[16]float32, a, b archsimd.Float32x8) {
	lo := a.ConcatPermuteScalarsGrouped(0, 1, 4, 5, b)
	hi := a.ConcatPermuteScalarsGrouped(2, 3, 6, 7, b)
	lo, hi = lo.ConcatPermuteScalarsGrouped(0, 2, 1, 3, lo), hi.ConcatPermuteScalarsGrouped(0, 2, 1, 3, hi)
	lo.ConcatPermute128Scalars(0, 2, hi).StoreArray((*[8]float32)(dst[0:]))
	lo.ConcatPermute128Scalars(1, 3, hi).StoreArray((*[8]float32)(dst[8:]))
}
