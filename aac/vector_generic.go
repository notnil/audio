//go:build !goexperiment.simd || !amd64 || nosimd

package aac

func overlap(out, a, b, w []float32)      { overlapGo(out, a, b, w, 0) }
func mirror(dst, src []float32)           { mirrorGo(dst, src, 0) }
func midSide(l, r []float32)              { midSideGo(l, r) }
func addTo(dst, src []float32, v float32) { addToGo(dst, src, v) }

func lowest(x []float32) float32 { return lowestGo(x, never) }

func relax(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	relaxGo(next, cost, bits, noise, weight, far)
}

func quantizeBand(q []int32, x, power, root []float32, k *steps) (int32, float32) {
	return quantizeGo(q, x, power, root, k, 0, new([8]float32))
}
