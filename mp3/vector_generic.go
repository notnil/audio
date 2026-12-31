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
func longSpectrum(x []float32, rows *[36][32]float32, at int, table *[18][36]float32) {
	longSpectrumGo(x, rows, at, table)
}
func addPairs(t *[256]sums, q []int32, s *sums) { addPairsGo(t, q, s) }
func deepen(sum, best, costs []float32, at, step, from, to int) {
	deepenGo(sum, best, costs, at, step, from, to)
}
func ramp(dst []float32, first, slope, most float32) { rampGo(dst, first, slope, most, 0) }
func lowest(dst, a, b []float32, add float32)        { lowestGo(dst, a, b, add) }
