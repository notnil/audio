//go:build !goexperiment.simd || !amd64 || nosimd

package dct

// Overlap joins the mirrored halves of two blocks where one fades into the other. Out and w,
// the rising half of the window, have twice the length of the others.
func Overlap(out, a, b, w []float32) { overlapGo(out, a, b, w, 0) }

// Mirror sets dst to src backward with the opposite sign.
func Mirror(dst, src []float32) { mirrorGo(dst, src, 0) }
