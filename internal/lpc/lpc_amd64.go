//go:build goexperiment.simd && amd64 && !nosimd

package lpc

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

// Correlate sets r[lag] to the sum of x[i]*x[i-lag]. The samples start behind a number of others,
// which is larger than the largest lag. It leaves out up to three at the end.
func Correlate(r, x []float64, before int) {
	if !avx2 {
		correlateGo(r, x, before)
		return
	}
	n := (len(x) - before) &^ 3
	lag := 0
	for ; lag+5 <= len(r); lag += 5 {
		var s0, s1, s2, s3, s4 archsimd.Float64x4
		a := x[before : before+n]
		b := x[before-lag-4:][:n+4]
		for len(a) >= 4 && len(b) >= 8 {
			v := archsimd.LoadFloat64x4(a)
			p := (*[8]float64)(b)
			s4 = s4.Add(archsimd.LoadFloat64x4(p[:4]).Mul(v))
			s3 = s3.Add(archsimd.LoadFloat64x4(p[1:5]).Mul(v))
			s2 = s2.Add(archsimd.LoadFloat64x4(p[2:6]).Mul(v))
			s1 = s1.Add(archsimd.LoadFloat64x4(p[3:7]).Mul(v))
			s0 = s0.Add(archsimd.LoadFloat64x4(p[4:8]).Mul(v))
			a, b = a[4:], b[4:]
		}
		var t [5][4]float64
		s0.StoreArray(&t[0])
		s1.StoreArray(&t[1])
		s2.StoreArray(&t[2])
		s3.StoreArray(&t[3])
		s4.StoreArray(&t[4])
		for i := range t {
			r[lag+i] = t[i][0] + t[i][2] + (t[i][1] + t[i][3])
		}
	}
	for lag < len(r) {
		// This may find more than is needed.
		var s0, s1, s2, s3 archsimd.Float64x4
		a := x[before : before+n]
		b := x[before-lag-3:][:n+3]
		for len(a) >= 4 && len(b) >= 7 {
			v := archsimd.LoadFloat64x4(a)
			p := (*[7]float64)(b)
			s3 = s3.Add(archsimd.LoadFloat64x4(p[:4]).Mul(v))
			s2 = s2.Add(archsimd.LoadFloat64x4(p[1:5]).Mul(v))
			s1 = s1.Add(archsimd.LoadFloat64x4(p[2:6]).Mul(v))
			s0 = s0.Add(archsimd.LoadFloat64x4(p[3:7]).Mul(v))
			a, b = a[4:], b[4:]
		}
		var t [4][4]float64
		s0.StoreArray(&t[0])
		s1.StoreArray(&t[1])
		s2.StoreArray(&t[2])
		s3.StoreArray(&t[3])
		for i := range min(4, len(r)-lag) {
			r[lag+i] = t[i][0] + t[i][2] + (t[i][1] + t[i][3])
		}
		lag += 4
	}
	archsimd.ClearAVXUpperBits()
}
