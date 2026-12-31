//go:build !goexperiment.simd || !amd64 || nosimd

package flac

func crc16(c uint16, b []byte) uint16 { return crc16Go(c, b) }

func restore(a, b *predictor) { restoreGo(a, b) }

func join(a, b []int32, mode byte) { joinGo(a, b, mode) }

func applyWindow(dst []float64, x []int32, w []float64)   { applyWindowGo(dst, x, w) }
func correlate(r, x []float64, before int)                { correlateGo(r, x, before) }
func predict(dst, x, coefs []int32, shift, size uint)     { predictGo(dst, x, coefs, shift) }
func fixedSums(x []int32, _ uint) [5]uint64               { return fixedSumsGo(x) }
func foldSums(dst []uint64, res []int32, size, order int) { foldSumsGo(dst, res, size, order) }
func foldShiftSums(dst []uint64, res []int32, size, order int, k uint) {
	foldShiftSumsGo(dst, res, size, order, k)
}
func usedBits(x []int32) (all, diff, size int32) { return usedBitsGo(x) }
func split(mid, side, l, r []int32)              { splitGo(mid, side, l, r) }

func riceCodes(out []byte, res []int32, k uint, acc uint64, n uint) (count, pos int, acc2 uint64, n2 uint) {
	return 0, 0, acc, n
}
