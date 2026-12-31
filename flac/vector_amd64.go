//go:build goexperiment.simd && amd64 && !nosimd

package flac

import "simd/archsimd"

//go:generate sh -c "go run ./gen >restore_amd64.go"

var avx2 = archsimd.X86.AVX2()

// vectors is what the vector code of a predictor keeps.
type vectors struct {
	lags [32][8]int32 // for each lag, the coefficients of the samples of a step
}

// Remainders of powers of x that move 128 bits of a check sum forward by 128 or
// 512 bits. The first is for the lower half and the second for the upper.
var (
	fold128 = [2]uint64{power(128), power(192)}
	fold512 = [2]uint64{power(512), power(576)}
)

// power returns x to the power n modulo the polynomial of the check sum.
func power(n int) uint64 {
	v := uint32(1)
	for range n {
		v <<= 1
		if v>>16 != 0 {
			v ^= 0x18005
		}
	}
	return uint64(v)
}

var reversed = [16]int8{15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}

// crc16 folds 64 bytes at a time with carryless products.
func crc16(c uint16, b []byte) uint16 {
	if !avx2 || len(b) < 128 {
		return crc16Go(c, b)
	}
	order := archsimd.LoadInt8x16Array(&reversed)
	var first [2]uint64
	first[1] = uint64(c) << 48
	p := (*[64]byte)(b)
	v0 := archsimd.LoadUint8x16(p[:16]).PermuteOrZero(order).AsUint64x2().Xor(archsimd.LoadUint64x2Array(&first))
	v1 := archsimd.LoadUint8x16(p[16:32]).PermuteOrZero(order).AsUint64x2()
	v2 := archsimd.LoadUint8x16(p[32:48]).PermuteOrZero(order).AsUint64x2()
	v3 := archsimd.LoadUint8x16(p[48:]).PermuteOrZero(order).AsUint64x2()
	b = b[64:]
	k := archsimd.LoadUint64x2Array(&fold512)
	for ; len(b) >= 64; b = b[64:] {
		p := (*[64]byte)(b)
		v0 = v0.CarrylessMultiplyEven(k).Xor(v0.CarrylessMultiplyOdd(k)).Xor(archsimd.LoadUint8x16(p[:16]).PermuteOrZero(order).AsUint64x2())
		v1 = v1.CarrylessMultiplyEven(k).Xor(v1.CarrylessMultiplyOdd(k)).Xor(archsimd.LoadUint8x16(p[16:32]).PermuteOrZero(order).AsUint64x2())
		v2 = v2.CarrylessMultiplyEven(k).Xor(v2.CarrylessMultiplyOdd(k)).Xor(archsimd.LoadUint8x16(p[32:48]).PermuteOrZero(order).AsUint64x2())
		v3 = v3.CarrylessMultiplyEven(k).Xor(v3.CarrylessMultiplyOdd(k)).Xor(archsimd.LoadUint8x16(p[48:]).PermuteOrZero(order).AsUint64x2())
	}
	k = archsimd.LoadUint64x2Array(&fold128)
	v1 = v1.Xor(v0.CarrylessMultiplyEven(k)).Xor(v0.CarrylessMultiplyOdd(k))
	v2 = v2.Xor(v1.CarrylessMultiplyEven(k)).Xor(v1.CarrylessMultiplyOdd(k))
	v3 = v3.Xor(v2.CarrylessMultiplyEven(k)).Xor(v2.CarrylessMultiplyOdd(k))
	// What is left has the same check sum as all that was folded into it.
	var rest [16]byte
	v3.AsUint8x16().PermuteOrZero(order).StoreArray(&rest)
	return crc16Go(crc16Go(0, rest[:]), b)
}

// restore undoes the prediction of one channel, or of two at once if b is not
// nil. That takes little more time than one, as each step waits for the one
// before.
func restore(a, b *predictor) {
	lags := (a.order + 3) &^ 3
	if b != nil {
		lags = (max(a.order, b.order) + 3) &^ 3
	}
	if !avx2 || len(a.out) < lags+8 {
		restoreGo(a, b)
		return
	}
	restoreLPC(a.out[:lags], a.coefs[:a.order], a.shift)
	a.setLags(lags)
	i := lags
	if b == nil {
		switch lags {
		case 4:
			i = restoreOne4(a, i)
		case 8:
			i = restoreOne8(a, i)
		case 12:
			i = restoreOne12(a, i)
		default:
			i = restoreOneAny(a, lags, i)
		}
		archsimd.ClearAVXUpperBits()
	} else {
		restoreLPC(b.out[:lags], b.coefs[:b.order], b.shift)
		b.setLags(lags)
		switch lags {
		case 4:
			i = restoreTwo4(a, b, i)
		case 8:
			i = restoreTwo8(a, b, i)
		case 12:
			i = restoreTwo12(a, b, i)
		default:
			i = restoreTwoAny(a, b, lags, i)
		}
		archsimd.ClearAVXUpperBits()
		restoreLPC(b.out[i-b.order:], b.coefs[:b.order], b.shift)
	}
	restoreLPC(a.out[i-a.order:], a.coefs[:a.order], a.shift)
}

// setLags prepares the coefficients for steps of four samples: the vector for
// each sample before them holds what it is multiplied by for each of the four.
func (p *predictor) setLags(n int) {
	clear(p.coefs[p.order:])
	for j := range p.lags[:n] {
		for t := range 4 {
			p.lags[j][2*t] = 0
			if j+t < 32 {
				p.lags[j][2*t] = p.coefs[j+t]
			}
		}
	}
}

func join(a, b []int32, mode byte) {
	if !avx2 {
		joinGo(a, b, mode)
		return
	}
	b = b[:len(a)]
	i := 0
	switch mode {
	case leftSide:
		for ; i+8 <= len(a); i += 8 {
			archsimd.LoadInt32x8(a[i:]).Sub(archsimd.LoadInt32x8(b[i:])).Store(b[i:])
		}
	case rightSide:
		for ; i+8 <= len(a); i += 8 {
			archsimd.LoadInt32x8(a[i:]).Add(archsimd.LoadInt32x8(b[i:])).Store(a[i:])
		}
	case midSide:
		one := archsimd.BroadcastInt32x8(1)
		for ; i+8 <= len(a); i += 8 {
			s := archsimd.LoadInt32x8(b[i:])
			m := archsimd.LoadInt32x8(a[i:]).ShiftAllLeft(1).Or(s.And(one))
			m.Add(s).ShiftAllRight(1).Store(a[i:])
			m.Sub(s).ShiftAllRight(1).Store(b[i:])
		}
	}
	archsimd.ClearAVXUpperBits()
	joinGo(a[i:], b[i:], mode)
}
