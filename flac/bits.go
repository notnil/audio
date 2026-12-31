package flac

import (
	"encoding/binary"
	"math/bits"
)

// bitReader reads bits from the first one of a byte on. Reading past the end
// gives zeros and sets over.
type bitReader struct {
	data []byte
	pos  int    // of the next byte to load
	acc  uint64 // the next bits, from the top
	n    uint   // how many bits of acc count; the others are right, or zero
	over bool
}

// fill makes at least 56 bits available.
func (b *bitReader) fill() {
	if b.pos+8 <= len(b.data) {
		b.acc |= binary.BigEndian.Uint64(b.data[b.pos:]) >> (b.n & 63)
		b.pos += int(63-b.n) >> 3
		b.n |= 56
		return
	}
	// The bits behind the first n may already be there; adding them again does
	// not change them.
	for b.n < 56 {
		if b.pos < len(b.data) {
			b.acc |= uint64(b.data[b.pos]) << (56 - b.n)
		}
		b.pos++
		b.n += 8
	}
}

// offset returns the number of bits read so far.
func (b *bitReader) offset() int { return b.pos*8 - int(b.n) }

// bits reads up to 32 bits.
func (b *bitReader) bits(n uint) uint32 {
	if b.n < n {
		b.fill()
	}
	v := uint32(b.acc >> 32 >> (32 - n))
	b.acc <<= n
	b.n -= n
	return v
}

// signed reads a number in two's complement with 1 to 33 bits.
func (b *bitReader) signed(n uint) int64 {
	if b.n < n {
		b.fill()
	}
	v := int64(b.acc) >> (64 - n)
	b.acc <<= n
	b.n -= n
	return v
}

// unary counts the zeros in front of a one.
func (b *bitReader) unary() uint {
	var q uint
	for {
		if z := uint(bits.LeadingZeros64(b.acc)); z < b.n {
			b.acc <<= z + 1
			b.n -= z + 1
			return q + z
		}
		q += b.n
		b.acc, b.n = 0, 0
		if b.pos >= len(b.data) {
			b.over = true
			return q
		}
		b.fill()
	}
}

// rice reads numbers in Rice codes with the parameter k, from 0 to 30.
func (b *bitReader) rice(out []int32, k uint) {
	k &= 31
	data, pos, acc, n := b.data, b.pos, b.acc, b.n
	one := uint64(1) << k
	i := 0
	for i < len(out) {
		if pos+8 > len(data) {
			b.pos, b.acc, b.n = pos, acc, n
			b.riceSlow(out[i:], k)
			return
		}
		acc |= binary.BigEndian.Uint64(data[pos:]) >> (n & 63)
		pos += int(63-n) >> 3
		n |= 56
		left := int(n - k) // so many bits can hold the zeros and the one
		for {
			// The bit that is set here does not matter, but lets the compiler
			// leave out the case of zero.
			q := uint(64 - bits.Len64(acc|1))
			if int(q) >= left {
				break
			}
			// The upper half of the product has the one that ends the zeros and
			// the lower bits of the number, and the lower half has the rest.
			hi, lo := bits.Mul64(acc<<(q&63), one<<1)
			u := uint32(uint64(q)*one + hi - one)
			acc = lo
			left -= int(q + k + 1)
			out[i] = int32(u>>1) ^ -int32(u&1)
			i++
			if i == len(out) {
				break
			}
		}
		if left == int(n-k) {
			// Not even one code fits what is loaded.
			b.pos, b.acc, b.n = pos, acc, n
			b.riceSlow(out[i:i+1], k)
			pos, acc, n = b.pos, b.acc, b.n
			i++
			continue
		}
		n = uint(left) + k
	}
	b.pos, b.acc, b.n = pos, acc, n
}

func (b *bitReader) riceSlow(out []int32, k uint) {
	for i := range out {
		u := uint32(b.unary()<<k) | b.bits(k)
		if b.over {
			return
		}
		out[i] = int32(u>>1) ^ -int32(u&1)
	}
}
