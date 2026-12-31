//go:build !goexperiment.simd || !amd64 || nosimd

package audio

func intToFloat(dst []float32, src []int32, scale float32) { intToFloatGo(dst, src, scale) }
func floatToInt(dst []int32, src []float32, bits int)      { floatToIntGo(dst, src, bits) }
