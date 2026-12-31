//go:build goexperiment.simd && amd64 && !nosimd

package flac

import (
	"encoding/binary"
	"simd/archsimd"
)

func applyWindow(dst []float64, x []int32, w []float64) {
	x, w = x[:len(dst)], w[:len(dst)]
	i := 0
	if avx2 {
		for ; i+4 <= len(dst); i += 4 {
			archsimd.LoadInt32x4(x[i:]).ConvertToFloat64().Mul(archsimd.LoadFloat64x4(w[i:])).Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	applyWindowGo(dst[i:], x[i:], w[i:])
}

func correlate(r, x []float64, before int) {
	if !avx2 {
		correlateGo(r, x, before)
		return
	}
	n := (len(x) - before) &^ 3
	lag := 0
	for ; lag+5 <= len(r); lag += 5 {
		var s0, s1, s2, s3, s4 archsimd.Float64x4
		a := x[before : before+n]
		b := x[before-lag-4:][:n+4]
		for len(a) >= 4 && len(b) >= 8 {
			v := archsimd.LoadFloat64x4(a)
			p := (*[8]float64)(b)
			s4 = s4.Add(archsimd.LoadFloat64x4(p[:4]).Mul(v))
			s3 = s3.Add(archsimd.LoadFloat64x4(p[1:5]).Mul(v))
			s2 = s2.Add(archsimd.LoadFloat64x4(p[2:6]).Mul(v))
			s1 = s1.Add(archsimd.LoadFloat64x4(p[3:7]).Mul(v))
			s0 = s0.Add(archsimd.LoadFloat64x4(p[4:8]).Mul(v))
			a, b = a[4:], b[4:]
		}
		var t [5][4]float64
		s0.StoreArray(&t[0])
		s1.StoreArray(&t[1])
		s2.StoreArray(&t[2])
		s3.StoreArray(&t[3])
		s4.StoreArray(&t[4])
		for i := range t {
			r[lag+i] = t[i][0] + t[i][2] + (t[i][1] + t[i][3])
		}
	}
	for lag < len(r) {
		// This may find more than is needed.
		var s0, s1, s2, s3 archsimd.Float64x4
		a := x[before : before+n]
		b := x[before-lag-3:][:n+3]
		for len(a) >= 4 && len(b) >= 7 {
			v := archsimd.LoadFloat64x4(a)
			p := (*[7]float64)(b)
			s3 = s3.Add(archsimd.LoadFloat64x4(p[:4]).Mul(v))
			s2 = s2.Add(archsimd.LoadFloat64x4(p[1:5]).Mul(v))
			s1 = s1.Add(archsimd.LoadFloat64x4(p[2:6]).Mul(v))
			s0 = s0.Add(archsimd.LoadFloat64x4(p[3:7]).Mul(v))
			a, b = a[4:], b[4:]
		}
		var t [4][4]float64
		s0.StoreArray(&t[0])
		s1.StoreArray(&t[1])
		s2.StoreArray(&t[2])
		s3.StoreArray(&t[3])
		for i := range min(4, len(r)-lag) {
			r[lag+i] = t[i][0] + t[i][2] + (t[i][1] + t[i][3])
		}
		lag += 4
	}
	archsimd.ClearAVXUpperBits()
}

// predict works on 8 samples at a time.
func predict(dst, x, coefs []int32, shift, size uint) {
	order := len(coefs)
	n := len(x)
	dst = dst[:n]
	i := order
	if avx2 && n >= order+8 {
		if _, ok := fits(coefs, shift, size); ok {
			i = predictNarrow(dst, x, coefs, shift)
		} else {
			i = predictWide(dst, x, coefs, shift)
		}
		archsimd.ClearAVXUpperBits()
	}
	predictGo(dst[i-order:], x[i-order:], coefs, shift)
}

// predictNarrow is for predictors whose sums fit 32 bits.
func predictNarrow(dst, x, coefs []int32, shift uint) int {
	order := len(coefs)
	var c [maxOrder]archsimd.Int32x8
	for j, v := range coefs {
		c[j] = archsimd.BroadcastInt32x8(v)
	}
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := order
	switch order {
	case 1:
		for ; i+8 <= len(x); i += 8 {
			p := (*[9]int32)(x[i-1:])
			s := archsimd.LoadInt32x8(p[:8]).Mul(c[0])
			archsimd.LoadInt32x8(p[1:]).Sub(s.ShiftRight(sh)).Store(dst[i:])
		}
	case 2:
		for ; i+8 <= len(x); i += 8 {
			p := (*[10]int32)(x[i-2:])
			s := archsimd.LoadInt32x8(p[:8]).Mul(c[1])
			s = s.Add(archsimd.LoadInt32x8(p[1:9]).Mul(c[0]))
			archsimd.LoadInt32x8(p[2:]).Sub(s.ShiftRight(sh)).Store(dst[i:])
		}
	case 8:
		for ; i+8 <= len(x); i += 8 {
			p := (*[16]int32)(x[i-8:])
			s := archsimd.LoadInt32x8(p[:8]).Mul(c[7])
			s = s.Add(archsimd.LoadInt32x8(p[1:9]).Mul(c[6]))
			s = s.Add(archsimd.LoadInt32x8(p[2:10]).Mul(c[5]))
			s = s.Add(archsimd.LoadInt32x8(p[3:11]).Mul(c[4]))
			s = s.Add(archsimd.LoadInt32x8(p[4:12]).Mul(c[3]))
			s = s.Add(archsimd.LoadInt32x8(p[5:13]).Mul(c[2]))
			s = s.Add(archsimd.LoadInt32x8(p[6:14]).Mul(c[1]))
			s = s.Add(archsimd.LoadInt32x8(p[7:15]).Mul(c[0]))
			archsimd.LoadInt32x8(p[8:]).Sub(s.ShiftRight(sh)).Store(dst[i:])
		}
	default:
		for ; i+8 <= len(x); i += 8 {
			var s archsimd.Int32x8
			p := x[i-order:][:order+8]
			j := 0
			for ; j+4 <= order; j += 4 {
				q := (*[11]int32)(p[j:])
				k := (*[4]archsimd.Int32x8)(c[order-4-j:])
				s = s.Add(archsimd.LoadInt32x8(q[:8]).Mul(k[3]))
				s = s.Add(archsimd.LoadInt32x8(q[1:9]).Mul(k[2]))
				s = s.Add(archsimd.LoadInt32x8(q[2:10]).Mul(k[1]))
				s = s.Add(archsimd.LoadInt32x8(q[3:]).Mul(k[0]))
			}
			for ; j < order; j++ {
				s = s.Add(archsimd.LoadInt32x8(p[j:]).Mul(c[order-1-j]))
			}
			archsimd.LoadInt32x8(p[order:]).Sub(s.ShiftRight(sh)).Store(dst[i:])
		}
	}
	return i
}

// predictWide adds up in 64 bits.
func predictWide(dst, x, coefs []int32, shift uint) int {
	order := len(coefs)
	var c [maxOrder]archsimd.Int32x8
	for j, v := range coefs {
		c[j] = archsimd.BroadcastInt32x8(v)
	}
	// Only the lower 32 bits of the shifted sums count, so it does not matter
	// that the shift is not arithmetic.
	sh := archsimd.BroadcastUint64x4(uint64(shift))
	low := archsimd.BroadcastInt64x4(0xffffffff)
	i := order
	for ; i+8 <= len(x); i += 8 {
		var even, odd archsimd.Int64x4
		p := x[i-order:][:order+8]
		for j := range order {
			v, k := archsimd.LoadInt32x8(p[j:]), c[order-1-j]
			even = even.Add(v.MulWidenEven(k))
			odd = odd.Add(v.AsUint64x4().ShiftAllRight(32).AsInt32x8().MulWidenEven(k))
		}
		lo := even.AsUint64x4().ShiftRight(sh).And(low.AsUint64x4())
		hi := odd.AsUint64x4().ShiftRight(sh).ShiftAllLeft(32)
		archsimd.LoadInt32x8(p[order:]).Sub(lo.Or(hi).AsInt32x8()).Store(dst[i:])
	}
	return i
}

func fixedSums(x []int32, size uint) (s [5]uint64) {
	if !avx2 || len(x) < 12 || size > 27 {
		return fixedSumsGo(x)
	}
	// The largest difference takes 4 more bits than the samples, so this many
	// steps cannot exceed 32 bits.
	steps := 1 << (28 - size)
	low := archsimd.BroadcastUint64x4(0xffffffff)
	i := 4
	for i+8 <= len(x) {
		var s0, s1, s2, s3, s4 archsimd.Int32x8
		for end := min(len(x)-7, i+8*steps); i < end; i += 8 {
			p := (*[12]int32)(x[i-4:])
			a, b, c := archsimd.LoadInt32x8(p[4:]), archsimd.LoadInt32x8(p[3:11]), archsimd.LoadInt32x8(p[2:10])
			d, e := archsimd.LoadInt32x8(p[1:9]), archsimd.LoadInt32x8(p[:8])
			s0 = s0.Add(a.Abs())
			ab, bc, cd := a.Sub(b), b.Sub(c), c.Sub(d)
			s1 = s1.Add(ab.Abs())
			abc, bcd := ab.Sub(bc), bc.Sub(cd)
			s2 = s2.Add(abc.Abs())
			third := abc.Sub(bcd)
			s3 = s3.Add(third.Abs())
			s4 = s4.Add(third.Sub(bcd.Sub(cd.Sub(d.Sub(e)))).Abs())
		}
		for j, v := range [5]archsimd.Uint64x4{widen(s0.AsUint32x8(), low), widen(s1.AsUint32x8(), low),
			widen(s2.AsUint32x8(), low), widen(s3.AsUint32x8(), low), widen(s4.AsUint32x8(), low)} {
			var t [4]uint64
			v.StoreArray(&t)
			s[j] += t[0] + t[1] + t[2] + t[3]
		}
	}
	archsimd.ClearAVXUpperBits()
	for j, v := range fixedSumsGo(x[i-4:]) {
		s[j] += v
	}
	return s
}

// widen returns the sums of neighbors in 64 bits.
func widen(v archsimd.Uint32x8, low archsimd.Uint64x4) archsimd.Uint64x4 {
	w := v.AsUint64x4()
	return w.And(low).Add(w.ShiftAllRight(32))
}

func foldSums(dst []uint64, res []int32, size, order int) {
	foldShiftSums(dst, res, size, order, 0)
}

func foldShiftSums(dst []uint64, res []int32, size, order int, k uint) {
	if !avx2 || size < 16 {
		foldShiftSumsGo(dst, res, size, order, k)
		return
	}
	low := archsimd.BroadcastUint64x4(0xffffffff)
	sh := archsimd.BroadcastUint32x8(uint32(k))
	lo := order
	for p := range dst {
		hi := (p + 1) * size
		var s uint64
		part := res[lo:hi]
		// Only the first partition may have a length that is no multiple of 8.
		for len(part)&7 != 0 {
			s += uint64(fold(part[0]) >> (k & 31))
			part = part[1:]
		}
		var sum archsimd.Uint64x4
		for ; len(part) >= 8; part = part[8:] {
			v := archsimd.LoadInt32x8(part)
			u := v.ShiftAllLeft(1).Xor(v.ShiftAllRight(31)).AsUint32x8().ShiftRight(sh)
			sum = sum.Add(widen(u, low))
		}
		var t [4]uint64
		sum.StoreArray(&t)
		dst[p] = s + t[0] + t[1] + t[2] + t[3]
		lo = hi
	}
	archsimd.ClearAVXUpperBits()
}

func usedBits(x []int32) (all, diff, size int32) {
	if !avx2 || len(x) < 8 {
		return usedBitsGo(x)
	}
	first := archsimd.BroadcastInt32x8(x[0])
	var a, d, m archsimd.Int32x8
	i := 0
	for ; i+8 <= len(x); i += 8 {
		v := archsimd.LoadInt32x8(x[i:])
		a = a.Or(v)
		d = d.Or(v.Xor(first))
		m = m.Or(v.Xor(v.ShiftAllRight(31)))
	}
	var t [3][8]int32
	a.StoreArray(&t[0])
	d.StoreArray(&t[1])
	m.StoreArray(&t[2])
	archsimd.ClearAVXUpperBits()
	all, diff, size = usedBitsGo(x[i:])
	if i < len(x) {
		diff |= x[i] ^ x[0]
	}
	for j := range 8 {
		all |= t[0][j]
		diff |= t[1][j]
		size |= t[2][j]
	}
	return
}

func split(mid, side, l, r []int32) {
	mid, side, r = mid[:len(l)], side[:len(l)], r[:len(l)]
	i := 0
	if avx2 {
		for ; i+8 <= len(l); i += 8 {
			a, b := archsimd.LoadInt32x8(l[i:]), archsimd.LoadInt32x8(r[i:])
			a.Add(b).ShiftAllRight(1).Store(mid[i:])
			a.Sub(b).Store(side[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	splitGo(mid[i:], side[i:], l[i:], r[i:])
}

// riceCodes writes the codes of groups of eight numbers to out, which has room
// for 8 bytes for each, as long as none of the codes is very long. It returns how
// many numbers it has written, and the new state of the writer.
func riceCodes(out []byte, res []int32, k uint, acc uint64, n uint) (count, pos int, acc2 uint64, n2 uint) {
	if !avx2 || len(res) < 8 {
		return 0, 0, acc, n
	}
	const most = 28 // so that two fit in what is written at once
	kv := archsimd.BroadcastUint32x8(uint32(k))
	head := archsimd.BroadcastUint32x8(1 << k)
	mask := archsimd.BroadcastUint32x8(1<<k - 1)
	kv1 := archsimd.BroadcastUint32x8(uint32(k + 1))
	limit := archsimd.BroadcastInt32x8(most)
	low := archsimd.BroadcastUint64x4(0xffffffff)
	i := 0
	for ; i+8 <= len(res); i += 8 {
		v := archsimd.LoadInt32x8(res[i:])
		u := v.ShiftAllLeft(1).Xor(v.ShiftAllRight(31)).AsUint32x8()
		size := u.ShiftRight(kv).Add(kv1)
		// Sizes above 1<<31 do not occur, as k is not zero for such numbers.
		if size.AsInt32x8().Greater(limit).ToBits() != 0 {
			break
		}
		code := u.And(mask).Or(head)
		c, z := code.AsUint64x4(), size.AsUint64x4()
		zOdd := z.ShiftAllRight(32)
		// Pairs, and then pairs of these.
		pair := c.And(low).ShiftLeft(zOdd).Or(c.ShiftAllRight(32))
		both := z.And(low).Add(zOdd)
		next := both.InterleaveHiGrouped(both)
		four := pair.ShiftLeft(next).Or(pair.InterleaveHiGrouped(pair))
		total := both.Add(next)
		var codes, sizes [4]uint64
		total.StoreArray(&sizes)
		if max(sizes[0], sizes[2]) <= 56 {
			four.StoreArray(&codes)
			acc |= codes[0] << ((64 - n - uint(sizes[0])) & 63)
			n += uint(sizes[0])
			binary.BigEndian.PutUint64(out[pos:], acc)
			pos += int(n >> 3)
			acc <<= n & 56
			n &= 7
			acc |= codes[2] << ((64 - n - uint(sizes[2])) & 63)
			n += uint(sizes[2])
			binary.BigEndian.PutUint64(out[pos:], acc)
			pos += int(n >> 3)
			acc <<= n & 56
			n &= 7
			continue
		}
		pair.StoreArray(&codes)
		both.StoreArray(&sizes)
		for j := range 4 {
			acc |= codes[j] << ((64 - n - uint(sizes[j])) & 63)
			n += uint(sizes[j])
			binary.BigEndian.PutUint64(out[pos:], acc)
			pos += int(n >> 3)
			acc <<= n & 56
			n &= 7
		}
	}
	archsimd.ClearAVXUpperBits()
	return i, pos, acc, n
}
