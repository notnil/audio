//go:build !goexperiment.simd || !amd64 || nosimd

package lpc

// Correlate sets r[lag] to the sum of x[i]*x[i-lag]. The samples start behind a number of others,
// which is larger than the largest lag. It leaves out up to three at the end.
func Correlate(r, x []float64, before int) { correlateGo(r, x, before) }
