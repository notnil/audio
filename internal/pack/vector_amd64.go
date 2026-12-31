//go:build goexperiment.simd && amd64 && !nosimd

package pack

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

// These return how many samples they have converted.

func mono16(dst []byte, s []int32, shift int) int {
	if !avx2 {
		return 0
	}
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := 0
	for ; i+16 <= len(s); i += 16 {
		// The first shifts make values that fit 16 bits, so that packing does
		// not limit them.
		a := archsimd.LoadInt32x8(s[i:]).ShiftLeft(sh).ShiftAllLeft(16).ShiftAllRight(16)
		b := archsimd.LoadInt32x8(s[i+8:]).ShiftLeft(sh).ShiftAllLeft(16).ShiftAllRight(16)
		lo, hi := a.ConcatPermute128Scalars(0, 2, b), a.ConcatPermute128Scalars(1, 3, b)
		lo.SaturateToInt16ConcatGrouped(hi).AsUint8x32().Store(dst[2*i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func stereo16(dst []byte, l, r []int32, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	mask := archsimd.BroadcastInt32x8(0xffff)
	i := 0
	for ; i+8 <= len(l); i += 8 {
		a := archsimd.LoadInt32x8(l[i:]).ShiftLeft(sh).And(mask)
		b := archsimd.LoadInt32x8(r[i:]).ShiftLeft(sh).ShiftAllLeft(16)
		a.Or(b).AsUint8x32().Store(dst[4*i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func fromMono16(d []int32, src []byte, shift int) int {
	if !avx2 {
		return 0
	}
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := 0
	for ; i+8 <= len(d); i += 8 {
		archsimd.LoadUint8x16(src[2*i:]).AsInt16x8().ExtendToInt32().ShiftRight(sh).Store(d[i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func fromStereo16(l, r []int32, src []byte, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := 0
	for ; i+8 <= len(l); i += 8 {
		v := archsimd.LoadUint8x32(src[4*i:]).AsInt32x8()
		v.ShiftAllLeft(16).ShiftAllRight(16).ShiftRight(sh).Store(l[i:])
		v.ShiftAllRight(16).ShiftRight(sh).Store(r[i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

// Bytes 0 to 2 of each sample to the front of the half, and back into the upper
// bytes of each sample.
var (
	pack24 = [32]int8{0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
		0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1}
	unpack24 = [32]int8{-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11,
		-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11}
)

func stereo24(dst []byte, l, r []int32, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	order := archsimd.LoadInt8x32Array(&pack24)
	i := 0
	// Each step makes 48 bytes and writes 4 more.
	for ; i+8 < len(l); i += 8 {
		a := archsimd.LoadInt32x8(l[i:]).ShiftLeft(sh)
		b := archsimd.LoadInt32x8(r[i:]).ShiftLeft(sh)
		lo := a.InterleaveLoGrouped(b).AsUint8x32().PermuteOrZeroGrouped(order)
		hi := a.InterleaveHiGrouped(b).AsUint8x32().PermuteOrZeroGrouped(order)
		d := dst[6*i:][:52]
		lo.GetLo().Store(d)
		hi.GetLo().Store(d[12:])
		lo.GetHi().Store(d[24:])
		hi.GetHi().Store(d[36:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func fromStereo24(l, r []int32, src []byte, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift + 8))
	order := archsimd.LoadInt8x32Array(&unpack24)
	var none archsimd.Uint8x32
	i := 0
	for ; i+8 < len(l); i += 8 {
		s := src[6*i:][:52]
		a := none.SetLo(archsimd.LoadUint8x16(s)).SetHi(archsimd.LoadUint8x16(s[24:]))
		b := none.SetLo(archsimd.LoadUint8x16(s[12:])).SetHi(archsimd.LoadUint8x16(s[36:]))
		x := a.PermuteOrZeroGrouped(order).AsInt32x8().ShiftRight(sh)
		y := b.PermuteOrZeroGrouped(order).AsInt32x8().ShiftRight(sh)
		x.ConcatPermuteScalarsGrouped(0, 2, 4, 6, y).Store(l[i:])
		x.ConcatPermuteScalarsGrouped(1, 3, 5, 7, y).Store(r[i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func stereo32(dst []byte, l, r []int32, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := 0
	for ; i+8 <= len(l); i += 8 {
		a := archsimd.LoadInt32x8(l[i:]).ShiftLeft(sh)
		b := archsimd.LoadInt32x8(r[i:]).ShiftLeft(sh)
		lo, hi := a.InterleaveLoGrouped(b), a.InterleaveHiGrouped(b)
		lo.ConcatPermute128Scalars(0, 2, hi).AsUint8x32().Store(dst[8*i:])
		lo.ConcatPermute128Scalars(1, 3, hi).AsUint8x32().Store(dst[8*i+32:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

func fromStereo32(l, r []int32, src []byte, shift int) int {
	if !avx2 {
		return 0
	}
	r = r[:len(l)]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	i := 0
	for ; i+8 <= len(l); i += 8 {
		a := archsimd.LoadUint8x32(src[8*i:]).AsInt32x8().ShiftRight(sh)
		b := archsimd.LoadUint8x32(src[8*i+32:]).AsInt32x8().ShiftRight(sh)
		x, y := a.ConcatPermute128Scalars(0, 2, b), a.ConcatPermute128Scalars(1, 3, b)
		x.ConcatPermuteScalarsGrouped(0, 2, 4, 6, y).Store(l[i:])
		x.ConcatPermuteScalarsGrouped(1, 3, 5, 7, y).Store(r[i:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}

// surround16 is for six channels of 16 bits.
func surround16(dst []byte, src [][]int32, shift int) int {
	if !avx2 {
		return 0
	}
	n := len(src[0])
	a0, a1, b0, b1, c0, c1 := src[0][:n], src[1][:n], src[2][:n], src[3][:n], src[4][:n], src[5][:n]
	sh := archsimd.BroadcastUint32x8(uint32(shift))
	mask := archsimd.BroadcastInt32x8(0xffff)
	// Pairs of channels take 32 bits, and those of a sample come behind each other. These bring
	// them to their places in each of three vectors.
	pa := archsimd.LoadUint32x8Array(&[8]uint32{0, 3, 6, 1, 4, 7, 2, 5})
	pb := archsimd.LoadUint32x8Array(&[8]uint32{5, 0, 3, 6, 1, 4, 7, 2})
	pc := archsimd.LoadUint32x8Array(&[8]uint32{2, 5, 0, 3, 6, 1, 4, 7})
	turn := archsimd.LoadUint32x8Array(&[8]uint32{1, 2, 3, 1, 2, 3, 1, 2})
	first, second := turn.Equal(archsimd.BroadcastUint32x8(1)), turn.Equal(archsimd.BroadcastUint32x8(2))
	i := 0
	for ; i+8 <= n; i += 8 {
		a := archsimd.LoadInt32x8(a0[i:]).ShiftLeft(sh).And(mask).Or(archsimd.LoadInt32x8(a1[i:]).ShiftLeft(sh).ShiftAllLeft(16)).Permute(pa)
		b := archsimd.LoadInt32x8(b0[i:]).ShiftLeft(sh).And(mask).Or(archsimd.LoadInt32x8(b1[i:]).ShiftLeft(sh).ShiftAllLeft(16)).Permute(pb)
		c := archsimd.LoadInt32x8(c0[i:]).ShiftLeft(sh).And(mask).Or(archsimd.LoadInt32x8(c1[i:]).ShiftLeft(sh).ShiftAllLeft(16)).Permute(pc)
		to := dst[12*i:][:96]
		a.IfElse(first, b.IfElse(second, c)).AsUint8x32().Store(to)
		c.IfElse(first, a.IfElse(second, b)).AsUint8x32().Store(to[32:])
		b.IfElse(first, c.IfElse(second, a)).AsUint8x32().Store(to[64:])
	}
	archsimd.ClearAVXUpperBits()
	return i
}
