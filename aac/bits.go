package aac

import "encoding/binary"

// padding is how far the decoder may read past the end before it has to notice.
const padding = 2048

// bits reads from a copy of a packet with zeros behind it.
type bits struct {
	data []byte
	pos  int // in bits
	end  int
}

func newBits(p []byte) *bits {
	b := new(bits)
	b.reset(p)
	return b
}

func (b *bits) reset(p []byte) {
	b.data = append(b.data[:0], p...)
	b.data = append(b.data, zeros[:]...)
	b.pos, b.end = 0, 8*len(p)
}

var zeros [padding]byte

// peek returns the next bits at the top. At least 57 are valid.
func (b *bits) peek() uint64 {
	i := b.pos >> 3
	if i > len(b.data)-8 {
		return 0
	}
	return binary.BigEndian.Uint64(b.data[i:]) << (b.pos & 7)
}

// read returns up to 32 bits.
func (b *bits) read(n uint) uint {
	v := b.peek() >> (64 - n) // a shift by 64 gives zero
	b.pos += int(n)
	return uint(v)
}
