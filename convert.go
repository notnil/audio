package audio

import "math"

// Convert writes the samples of src to dst with another sample size: from 1 to 32
// bits, or 0 for floating point samples. It rounds to the nearest value and
// limits what is out of range. It uses the memory of dst again if it can. Dst and
// src must be different buffers.
func Convert(dst, src *Buffer, bits int) { convert(dst, src, bits, nil) }

// Ditherer converts samples like Convert, but adds noise when it has to round.
// That turns distortion, which is audible in quiet passages of 16 bit audio,
// into a steady hiss far below it. The noise has a triangular distribution over
// two steps, and is the same in every run. The zero value is ready to use.
type Ditherer struct{ state []uint64 }

// Convert is like the function Convert.
func (d *Ditherer) Convert(dst, src *Buffer, bits int) { convert(dst, src, bits, d) }

func convert(dst, src *Buffer, bits int, d *Ditherer) {
	f := src.Format
	f.Bits = bits
	dst.Reset(f, src.Len())
	dst.Pos = src.Pos
	for c := range src.Channels {
		var state *uint64
		if d != nil && bits != 0 && (src.Bits == 0 || bits < src.Bits) {
			for len(d.state) <= c {
				d.state = append(d.state, uint64(len(d.state))*0x9e3779b97f4a7c15+1)
			}
			state = &d.state[c]
		}
		switch {
		case bits == 0 && src.Bits == 0:
			copy(dst.Float[c], src.Float[c])
		case bits == 0:
			intToFloat(dst.Float[c], src.Int[c], 1/float32(uint64(1)<<(src.Bits-1)))
		case src.Bits == 0 && state != nil:
			ditherFloat(dst.Int[c], src.Float[c], bits, state)
		case src.Bits == 0 && bits <= 24:
			floatToInt(dst.Int[c], src.Float[c], bits)
		case src.Bits == 0:
			floatToWide(dst.Int[c], src.Float[c], bits)
		case state != nil:
			ditherInt(dst.Int[c], src.Int[c], src.Bits-bits, bits, state)
		case bits >= src.Bits:
			shiftUp(dst.Int[c], src.Int[c], bits-src.Bits)
		default:
			shiftDown(dst.Int[c], src.Int[c], src.Bits-bits, bits)
		}
	}
}

func intToFloatGo(dst []float32, src []int32, scale float32) {
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] = float32(v) * scale
	}
}

// floatToIntGo is for up to 24 bits, where float32 holds the limits exactly.
func floatToIntGo(dst []int32, src []float32, bits int) {
	dst = dst[:len(src)]
	scale := float32(uint32(1) << (bits - 1))
	lo, hi := -scale, scale-1
	for i, v := range src {
		v *= scale
		if v != v {
			v = 0
		}
		dst[i] = int32(math.RoundToEven(float64(min(max(v, lo), hi))))
	}
}

func floatToWide(dst []int32, src []float32, bits int) {
	dst = dst[:len(src)]
	scale := float64(uint64(1) << (bits - 1))
	for i, v := range src {
		x := float64(v) * scale
		if x != x {
			x = 0
		}
		dst[i] = int32(math.RoundToEven(min(max(x, -scale), scale-1)))
	}
}

func shiftUp(dst, src []int32, n int) {
	dst = dst[:len(src)]
	if n == 0 {
		copy(dst, src)
		return
	}
	for i, v := range src {
		dst[i] = v << (n & 31)
	}
}

func shiftDown(dst, src []int32, n, bits int) {
	dst = dst[:len(src)]
	half, limit := int64(1)<<(n-1), int64(1)<<(bits-1)-1
	for i, v := range src {
		dst[i] = int32(min((int64(v)+half)>>(n&63), limit))
	}
}

// noise returns the sum of two random numbers from 0 to 1<<32-1.
func noise(state *uint64) uint64 {
	// This is SplitMix64.
	*state += 0x9e3779b97f4a7c15
	z := *state
	z = (z ^ z>>30) * 0xbf58476d1ce4e5b9
	z = (z ^ z>>27) * 0x94d049bb133111eb
	z ^= z >> 31
	return z>>32 + z&0xffffffff
}

func ditherInt(dst, src []int32, n, bits int, state *uint64) {
	dst = dst[:len(src)]
	half, limit := int64(1)<<(n-1), int64(1)<<(bits-1)-1
	step := int64(1) << n
	for i, v := range src {
		x := int64(v) + half + int64(noise(state)>>(32-uint(n))) - step
		dst[i] = int32(min(max(x>>(n&63), -limit-1), limit))
	}
}

func ditherFloat(dst []int32, src []float32, bits int, state *uint64) {
	dst = dst[:len(src)]
	scale := float64(uint64(1) << (bits - 1))
	for i, v := range src {
		x := float64(float64(v) * scale)
		if x != x {
			x = 0
		}
		x += float64(noise(state))/(1<<32) - 1
		dst[i] = int32(math.RoundToEven(min(max(x, -scale), scale-1)))
	}
}
