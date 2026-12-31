//go:build !goexperiment.simd || !amd64 || nosimd

package aac

func overlap(out, a, b, w []float32) { overlapGo(out, a, b, w, 0) }
func mirror(dst, src []float32)      { mirrorGo(dst, src, 0) }
func midSide(l, r []float32)         { midSideGo(l, r) }
