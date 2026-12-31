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
func resampleWide(out []float32, x []int16) int             { return 0 }
func (p *finder) place(n, left int, xy, yy float32) float32 { return p.placeGo(n, left, xy, yy) }
func loudest(x []float32) float32                           { return loudestGo(x) }
func filterFive(x []float32, q *[5]float32)                 { filterFiveGo(x, q) }
func countSmall(x []float32, w float32) [3]int              { return countSmallGo(x, w) }

func leak(dst, x []float32, r, gain, state float32)      { leakGo(dst, x, r, gain, state) }
func leakBack(dst, x []float32, r, gain float32) float32 { return leakBackGo(dst, x, r, gain) }
func highPass(y, x []float32)                            { highPassGo(y, x) }
func pairEnergies(dst, x []float32) float32              { return pairEnergiesGo(dst, x) }
func splitPairs(u, v []float32, in [][]float32)          { splitPairsGo(u, v, in) }
func combine(dst, u, v, a, b []float32, first, second float32) float32 {
	return combineGo(dst, u, v, a, b, first, second, new([8]float32))
}
func dots(x, a, b, c []float32) (float32, float32, float32) { return dotsGo(x, a, b, c) }

func (p *finder) load(x []float32)                                   { p.loadGo(x, 0) }
func (p *finder) store(x []float32)                                  { p.storeGo(x, 0) }
func (p *finder) project(n int, r float32) (int32, float32, float32) { return p.projectGo(n, r) }
func total(x []float32) float32                                      { return totalGo(x, new([8]float32)) }
func sumAbs(x []float32) float32                                     { return sumAbsGo(x) }
func addHalves(dst, x []float32)                                     { addHalvesGo(dst, x) }
func accumulate(out, weights []float32, stride int, in []float32) {
	accumulateGo(out, weights, stride, in)
}
func mix(dst, a, b []float32, v, w float32)         { mixGo(dst, a, b, v, w) }
func subtract(dst, a, b []float32)                  { subtractGo(dst, a, b) }
func emphasize(dst, x []float32, m float32) float32 { return emphasizeGo(dst, x, m) }
func haar(x []float32, stride int)                  { haarGo(x, stride) }

func (l *listener) follow(xr, xi []float32, power, noisy, tones, quick *[240]float32) {
	l.followGo(xr, xi, power, noisy, tones, quick, 1)
}
