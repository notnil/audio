//go:build !goexperiment.simd || !amd64 || nosimd

package opus

func dot(a, b []float32) float32              { return dotGo(a, b[:len(a)]) }
func scaleTo(dst, src []float32, v float32)   { scaleToGo(dst, src, v) }
func addTo(dst, src []float32)                { addToGo(dst, src) }
func reverse(dst, src []float32)              { reverseGo(dst, src) }
func unmix(x, y []float32, mid, l, r float32) { unmixGo(x, y, mid, l, r) }
func combSteady(dst, src []float32, period int, w *[3]float32) {
	combSteadyGo(dst, src, period, w, 0)
}
func resampleWide(out []float32, x []int16) int { return 0 }
