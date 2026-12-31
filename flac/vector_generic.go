//go:build !goexperiment.simd || !amd64 || nosimd

package flac

func crc16(c uint16, b []byte) uint16 { return crc16Go(c, b) }

func restore(a, b *predictor) { restoreGo(a, b) }

func join(a, b []int32, mode byte) { joinGo(a, b, mode) }
