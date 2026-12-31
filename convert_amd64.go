//go:build goexperiment.simd && amd64 && !nosimd

package audio

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

func intToFloat(dst []float32, src []int32, scale float32) {
	dst = dst[:len(src)]
	i := 0
	if avx2 {
		s := archsimd.BroadcastFloat32x8(scale)
		for ; i+8 <= len(src); i += 8 {
			archsimd.LoadInt32x8(src[i:]).ConvertToFloat32().Mul(s).Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	intToFloatGo(dst[i:], src[i:], scale)
}

func floatToInt(dst []int32, src []float32, bits int) {
	dst = dst[:len(src)]
	i := 0
	if avx2 {
		scale := float32(uint32(1) << (bits - 1))
		s := archsimd.BroadcastFloat32x8(scale)
		lo, hi := archsimd.BroadcastFloat32x8(-scale), archsimd.BroadcastFloat32x8(scale-1)
		for ; i+8 <= len(src); i += 8 {
			v := archsimd.LoadFloat32x8(src[i:]).Mul(s)
			v = v.Masked(v.Equal(v)) // clears what is not a number
			v.Max(lo).Min(hi).Round().ConvertToInt32().Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	floatToIntGo(dst[i:], src[i:], bits)
}
