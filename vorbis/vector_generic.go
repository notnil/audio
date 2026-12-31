//go:build !goexperiment.simd || !amd64 || nosimd

package vorbis

func decouple(m, a []float32)    { decoupleGo(m, a) }
func apart(a, b, both []float32) { apartGo(a, b, both) }
