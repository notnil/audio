package opus

import "math/bits"

// coder is the part of a range coder that is the same on both sides.
type coder struct {
	size uint32 // of the range
	used int    // bits in all, but for those that the range has room for
}

// tell returns the number of bits used so far, rounded up.
func (c *coder) tell() int { return c.used - bits.Len32(c.size) }

// tellFine is tell in units of 1/8 bit.
func (c *coder) tellFine() int { return tellFine(c.used, c.size) }

// rangeDecoder reads the symbols of a frame. Those with a probability come from its
// start, plain bits from its end.
type rangeDecoder struct {
	coder
	data []byte
	off  int // of the next byte at the start
	back int // bytes used at the end

	value uint32 // the distance from the top of the range
	last  uint32 // the byte that has a bit left

	window uint64 // plain bits
	count  int    // of them
	bad    bool
}

func (d *rangeDecoder) init(data []byte) {
	*d = rangeDecoder{data: data, coder: coder{size: 1 << 7, used: 9}}
	d.last = d.next()
	d.value = d.size - 1 - d.last>>1
	d.fill()
}

func (d *rangeDecoder) next() uint32 {
	if d.off < len(d.data) {
		d.off++
		return uint32(d.data[d.off-1])
	}
	return 0
}

func (d *rangeDecoder) fill() {
	for d.size <= 1<<23 {
		b := d.next()
		d.used += 8
		d.size <<= 8
		d.value = (d.value<<8 + uint32(^uint8(d.last<<7|b>>1))) & (1<<31 - 1)
		d.last = b
	}
}

var tellBorders = [8]uint32{35733, 38967, 42495, 46340, 50535, 55109, 60097, 65535}

func tellFine(used int, size uint32) int {
	l := bits.Len32(size)
	r := size >> uint(l-16)
	b := r>>12 - 8
	if r > tellBorders[b&7] {
		b++
	}
	return used<<3 - (l<<3 + int(b))
}

// decode returns where the next symbol is within a total of frequencies. A call of
// update must follow.
func (d *rangeDecoder) decode(total uint32) (at, unit uint32) {
	unit = d.size / total
	return total - min(d.value/unit+1, total), unit
}

func (d *rangeDecoder) update(unit, low, high, total uint32) {
	s := unit * (total - high)
	d.value -= s
	if low > 0 {
		d.size = unit * (high - low)
	} else {
		d.size -= s
	}
	d.fill()
}

// flag reads a bit that is set with a probability of one in 1<<log.
func (d *rangeDecoder) flag(log uint) bool {
	s := d.size >> (log & 31)
	set := d.value < s
	if set {
		d.size = s
	} else {
		d.value -= s
		d.size -= s
	}
	if d.size <= 1<<23 {
		d.fill()
	}
	return set
}

// symbol reads a symbol. The model has the frequencies of all symbols behind each
// one, out of 1<<log.
func (d *rangeDecoder) symbol(model []uint8, log uint) int {
	unit := d.size >> (log & 31)
	s, v := d.size, d.value
	for i, m := range model {
		t := s
		s = unit * uint32(m)
		if v >= s {
			d.value = v - s
			d.size = t - s
			if d.size <= 1<<23 {
				d.fill()
			}
			return i
		}
	}
	return 0 // not reached: models end with 0
}

// uniform reads one of n numbers that are all as likely.
func (d *rangeDecoder) uniform(n uint32) uint32 {
	n--
	if l := bits.Len32(n); l > 8 {
		l -= 8
		top := n>>l + 1
		s, unit := d.decode(top)
		d.update(unit, s, s+1, top)
		if v := s<<l | d.bits(l); v <= n {
			return v
		}
		d.bad = true
		return n
	}
	n++
	s, unit := d.decode(n)
	d.update(unit, s, s+1, n)
	return s
}

// bits reads up to 25 plain bits.
func (d *rangeDecoder) bits(n int) uint32 {
	for d.count < n {
		if d.back < len(d.data) {
			d.back++
			d.window |= uint64(d.data[len(d.data)-d.back]) << uint(d.count&63)
		}
		d.count += 8
	}
	v := uint32(d.window) & (1<<uint(n) - 1)
	d.window >>= uint(n)
	d.count -= n
	d.used += n
	return v
}

// laplace reads a number whose probabilities fall by the same factor with each step
// away from zero.
func (d *rangeDecoder) laplace(zero uint32, decay int32) int32 {
	unit := d.size >> 15
	at := 1<<15 - min(d.value/unit+1, 1<<15)
	v := int32(0)
	low, width := uint32(0), zero
	if at >= zero {
		v = 1
		low = zero
		width = uint32(int32(32768-32-zero)*(16384-decay)>>15) + 1
		for width > 1 && at >= low+2*width {
			width *= 2
			low += width
			width = uint32(int32(width-2)*decay>>15) + 1
			v++
		}
		if width <= 1 {
			n := (at - low) >> 1
			v += int32(n)
			low += 2 * n
		}
		if at < low+width {
			v = -v
		} else {
			low += width
		}
	}
	d.update(unit, low, min(low+width, 32768), 32768)
	return v
}
