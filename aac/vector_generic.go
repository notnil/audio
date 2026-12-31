//go:build !goexperiment.simd || !amd64 || nosimd

package aac

func midSide(l, r []float32)              { midSideGo(l, r) }
func addTo(dst, src []float32, v float32) { addToGo(dst, src, v) }

func lowest(x *[candidates]float32) float32          { return lowestGo(x) }
func nearest(cost, more *[24]float32) (float32, int) { return nearestGo(cost, more) }
func autocorrelate(x []float32) [9]float32           { return autocorrelateGo(x) }

func relax(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	relaxGo(next, cost, bits, noise, weight, far)
}

func windowIn(u *[64]float32, x, w *[320]float32)       { windowInGo(u, x, w) }
func foldIn(x, y, r []float32)                          { foldInGo(x, y, r) }
func turnIn(re, im, c, s []float32, t *[2][256]float32) { turnInGo(re, im, c, s, t) }
func foldOut(v, c, s []float32)                         { foldOutGo(v, c, s) }
func windowOut(dst, v, w []float32)                     { windowOutGo(dst, v, w) }

func correlate(sums *[8][32]float32, low []lowSlot)                    { correlateGo(sums, low) }
func predict(dst *slot, x *[3]lowSlot, c *[4][64]float32, k, p, n int) { predictGo(dst, x, c, k, p, n) }
func addPowers(sums *[maxReplica]float32, re, im []float32)            { addPowersGo(sums, re, im, 0) }
func shape(re, im []float32, g, q *[maxReplica]float32, noise *[2][512 + maxReplica]float32, at int) {
	shapeGo(re, im, g, q, noise, at, 0)
}

func scatter(out *part, in *[2][maxParts]float32, lines *[3]*[2][maxParts]float32, l *psLayout, gain *[maxParts]float32) {
	scatterGo(out, in, lines, l, gain)
}
func blend(a, b *part, h, step *[8][maxParts]float32, n int)     { blendGo(a, b, h, step, n) }
func blendReal(a, b *part, h, step *[4][maxParts]float32, n int) { blendRealGo(a, b, h, step, n) }
