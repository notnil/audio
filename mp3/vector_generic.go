//go:build !goexperiment.simd || !amd64 || nosimd

package mp3

func long(x []float32, overlap *[9][8]float32, window *[9][2]float32, out *samples, at int) {
	longGo(x, overlap, window, out, at)
}
func cosines(in [][32]float32, rows [][64]float32) { cosinesRows(in, rows) }
func fold(rows *[16][64]float32, out *[32]float32) { foldGo(rows, out) }
func smooth(x *[lines]float32, n int)              { smoothGo(x, n) }
func scale(x []float32, v float32)                 { scaleGo(x, v) }
func both(x, y []float32)                          { bothGo(x, y) }

func split(x []float32, out *[8][32]float32) { splitGo(x, out) }
func longSpectrum(x []float32, rows *[36][32]float32, at int, window *[36]float32) {
	longSpectrumGo(x, rows, at, window)
}
func addPairs(t *[256]sums, q []int32, s *sums) { addPairsGo(t, q, s) }
func deepen(depths *[5][allGains]float32, costs *[allGains]float32, from, step, most int) {
	deepenGo(depths, costs, from, step, most)
}
func addTo(dst, x []float32)                         { addToGo(dst, x) }
func ramp(dst []float32, first, slope, most float32) { rampGo(dst, first, slope, most, 0) }
func lowestSums(dst, a, b []float32, add float32)    { lowestSumsGo(dst, a, b, add) }
func loudness(x []float32) float32                   { return loudnessGo(x) }
func measure(power, root []float32) (sum, peak, form float32) {
	return measureGo(power, root, &[3][8]float32{})
}
func energy(x []float32) float32 { return energyGo(x, &[8]float32{}) }
func addSizes(curve *[16]float32, at, width, value, least float32) {
	addSizesGo(curve, at, width, value, least)
}

func tries(x, power, root *[lines]float32, lo, hi, g int, _ float32, noise *[candidates]float32, ones, sums *[candidates]int32) {
	triesGo(x[lo:hi], power[lo:hi], root[lo:hi], g, noise, ones, sums)
}
