//go:build !goexperiment.simd || !amd64 || nosimd

package aac

func midSide(l, r []float32)              { midSideGo(l, r) }
func addTo(dst, src []float32, v float32) { addToGo(dst, src, v) }

func lowest(x []float32) float32 { return lowestGo(x, never) }

func relax(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	relaxGo(next, cost, bits, noise, weight, far)
}
