//go:build !goexperiment.simd || !amd64 || nosimd

package resample

func dot(x, h []float32) float32 { return dotGo(x, h) }

func dot2(x, y, h []float32) (float32, float32) { return dotGo(x, h), dotGo(y, h) }
