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
