//go:build goexperiment.simd && amd64 && !nosimd

package resample

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

func dot(x, h []float32) float32 {
	if !avx2 {
		return dotGo(x, h)
	}
	h = h[:len(x)]
	var s0, s1, s2, s3 archsimd.Float32x8
	for len(x) >= 32 && len(h) >= 32 {
		a, b := (*[32]float32)(x), (*[32]float32)(h)
		s0 = s0.Add(archsimd.LoadFloat32x8(a[:8]).Mul(archsimd.LoadFloat32x8(b[:8])))
		s1 = s1.Add(archsimd.LoadFloat32x8(a[8:16]).Mul(archsimd.LoadFloat32x8(b[8:16])))
		s2 = s2.Add(archsimd.LoadFloat32x8(a[16:24]).Mul(archsimd.LoadFloat32x8(b[16:24])))
		s3 = s3.Add(archsimd.LoadFloat32x8(a[24:]).Mul(archsimd.LoadFloat32x8(b[24:])))
		x, h = x[32:], h[32:]
	}
	var t [8]float32
	s0.Add(s1).Add(s2.Add(s3)).StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return total(&t)
}

func total(t *[8]float32) float32 {
	return ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
}

// dot2 is dot for two channels.
func dot2(x, y, h []float32) (float32, float32) {
	if !avx2 {
		return dotGo(x, h), dotGo(y, h)
	}
	x, y = x[:len(h)], y[:len(h)]
	var s0, s1, s2, s3, t0, t1, t2, t3 archsimd.Float32x8
	for len(h) >= 32 && len(x) >= 32 && len(y) >= 32 {
		a, b, c := (*[32]float32)(x), (*[32]float32)(y), (*[32]float32)(h)
		c0, c1 := archsimd.LoadFloat32x8(c[:8]), archsimd.LoadFloat32x8(c[8:16])
		s0 = s0.Add(archsimd.LoadFloat32x8(a[:8]).Mul(c0))
		t0 = t0.Add(archsimd.LoadFloat32x8(b[:8]).Mul(c0))
		s1 = s1.Add(archsimd.LoadFloat32x8(a[8:16]).Mul(c1))
		t1 = t1.Add(archsimd.LoadFloat32x8(b[8:16]).Mul(c1))
		c2, c3 := archsimd.LoadFloat32x8(c[16:24]), archsimd.LoadFloat32x8(c[24:])
		s2 = s2.Add(archsimd.LoadFloat32x8(a[16:24]).Mul(c2))
		t2 = t2.Add(archsimd.LoadFloat32x8(b[16:24]).Mul(c2))
		s3 = s3.Add(archsimd.LoadFloat32x8(a[24:]).Mul(c3))
		t3 = t3.Add(archsimd.LoadFloat32x8(b[24:]).Mul(c3))
		x, y, h = x[32:], y[32:], h[32:]
	}
	var t, u [8]float32
	s0.Add(s1).Add(s2.Add(s3)).StoreArray(&t)
	t0.Add(t1).Add(t2.Add(t3)).StoreArray(&u)
	archsimd.ClearAVXUpperBits()
	return total(&t), total(&u)
}
