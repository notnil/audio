package opus

import (
	"math"
	"math/bits"
)

// The speech codec is defined with integers. The names say the widths of the factors:
// w is all 32 bits, b the lower 16 bits, t the upper 16.

func mulWB(a, b int32) int32  { return int32(int64(a) * int64(int16(b)) >> 16) }
func mulWW(a, b int32) int32  { return int32(int64(a) * int64(b) >> 16) }
func mulBB(a, b int32) int32  { return int32(int16(a)) * int32(int16(b)) }
func mulTT(a, b int32) int32  { return (a >> 16) * (b >> 16) }
func mulTop(a, b int32) int32 { return int32(int64(a) * int64(b) >> 32) }

func round(a int32, n uint) int32 { return (a>>(n-1) + 1) >> 1 }

func round64(a int64, n uint) int64 { return (a>>(n-1) + 1) >> 1 }

func clamp16(a int32) int32 { return min(max(a, -1<<15), 1<<15-1) }

func clamp32(a int64) int32 { return int32(min(max(a, -1<<31), 1<<31-1)) }

func addSat(a, b int32) int32 { return clamp32(int64(a) + int64(b)) }

func shiftSat(a int32, n uint) int32 {
	lo, hi := int32(-1<<31)>>n, int32(1<<31-1)>>n
	return min(max(a, lo), hi) << n
}

func zeros(a int32) int32 { return int32(bits.LeadingZeros32(uint32(a))) }

func abs(a int32) int32 {
	if a < 0 {
		return -a
	}
	return a
}

// inverse is about 1<<n / b.
func inverse(b int32, n int32) int32 {
	room := zeros(abs(b)) - 1
	norm := b << uint(room)
	inv := (1<<31 - 1) >> 2 / (norm >> 16)
	v := inv << 16
	rest := (1<<29 - mulWB(norm, inv)) << 3
	v += mulWW(rest, inv)
	shift := 61 - room - n
	if shift <= 0 {
		return shiftSat(v, uint(-shift))
	}
	return v >> uint(shift)
}

// divide is about a<<n / b.
func divide(a, b int32, n int32) int32 {
	roomA, roomB := zeros(abs(a))-1, zeros(abs(b))-1
	na, nb := a<<uint(roomA&31), b<<uint(roomB)
	inv := int32((1<<31-1)>>2) / (nb >> 16)
	v := mulWB(na, inv)
	na -= mulTop(nb, v) << 3
	v += mulWB(na, inv)
	shift := 29 + roomA - roomB - n
	if shift < 0 {
		return shiftSat(v, uint(-shift))
	}
	return v >> uint(shift)
}

// roughRoot is about the square root of x.
func roughRoot(x int32) int32 {
	if x <= 0 {
		return 0
	}
	lz := zeros(x)
	frac := int32(bits.RotateLeft32(uint32(x), int(lz)-24)) & 0x7f
	y := int32(46214)
	if lz&1 != 0 {
		y = 32768
	}
	y >>= uint(lz >> 1)
	return y + mulWB(y, 213*frac)
}

// power returns 2^(x/128).
func power(x int32) int32 {
	if x < 0 {
		return 0
	}
	if x >= 3967 {
		return 1<<31 - 1
	}
	v := int32(1) << uint(x>>7)
	f := x & 0x7f
	f += mulWB(mulBB(f, 128-f), -174)
	if x < 2048 {
		return v + v*f>>7
	}
	return v + v>>7*f
}

// loudness returns the sum of the squares of x and by how much it is shifted down.
func loudness(x []int16) (energy int32, shift int) {
	sum := func(start uint32, shift uint) uint32 {
		s := start
		i := 0
		for ; i+1 < len(x); i += 2 {
			a, b := int32(x[i]), int32(x[i+1])
			s += (uint32(a*a) + uint32(b*b)) >> shift
		}
		if i < len(x) {
			a := int32(x[i])
			s += uint32(a*a) >> shift
		}
		return s
	}
	n := 31 - int(zeros(int32(len(x))))
	shift = max(0, n+3-int(zeros(int32(sum(uint32(len(x)), uint(n))))))
	return int32(sum(0, uint(shift))), shift
}

func randomLinear(seed int32) int32 { return 907633515 + seed*196314165 }

// logarithm returns about 128 * log2(x), the opposite of power.
func logarithm(x int32) int32 {
	lz := zeros(x)
	f := int32(bits.RotateLeft32(uint32(x), int(lz)-24)) & 0x7f
	return f + int32(int64(f*(128-f))*179>>16) + (31-lz)<<7
}

// sigmoid is an S-shaped function. The argument has 5 bits behind the point, the result 15.
func sigmoid(x int32) int32 {
	slope := [6]int32{237, 153, 73, 30, 12, 7}
	if x < 0 {
		if x = -x; x >= 6*32 {
			return 0
		}
		return [6]int32{16384, 8812, 3906, 1554, 589, 219}[x>>5] - slope[x>>5]*(x&31)
	}
	if x >= 6*32 {
		return 1<<15 - 1
	}
	return [6]int32{16384, 23955, 28861, 31213, 32178, 32548}[x>>5] + slope[x>>5]*(x&31)
}

func addPositive(a, b int32) int32 { return int32(min(uint32(a)+uint32(b), 1<<31-1)) }

// nearest rounds x.
func nearest(x float32) int32 { return int32(math.RoundToEven(float64(x))) }

func nearest16(x float32) int16 { return int16(clamp16(nearest(clamp(x, -1<<20, 1<<20)))) }
