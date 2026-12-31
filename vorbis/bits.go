package vorbis

import "encoding/binary"

func binary64(b []byte) uint64 { return binary.LittleEndian.Uint64(b) }

// bits reads numbers whose lowest bit comes first.
type bits struct {
	b   []byte
	acc uint64
	n   int // bits in acc
	// fake is how many bits were added behind the end.
	fake int
}

// refill makes sure that there are at least 56 bits.
func (r *bits) refill() {
	if len(r.b) >= 8 {
		r.acc |= binary64(r.b) << (r.n & 63)
		k := (63 - r.n) >> 3
		r.b = r.b[k:]
		r.n += 8 * k
		return
	}
	for r.n < 56 {
		if len(r.b) > 0 {
			r.acc |= uint64(r.b[0]) << r.n
			r.b = r.b[1:]
		} else {
			r.fake += 8
		}
		r.n += 8
	}
}

// read returns a number with up to 32 bits.
func (r *bits) read(n int) uint32 {
	if r.n < n {
		r.refill()
	}
	v := uint32(r.acc & (1<<n - 1))
	r.acc >>= n
	r.n -= n
	return v
}

func (r *bits) flag() bool { return r.read(1) != 0 }

// over reports if more was read than there is.
func (r *bits) over() bool { return r.fake > r.n }

// left returns how many bits there are.
func (r *bits) left() int { return 8*len(r.b) + r.n - r.fake }
