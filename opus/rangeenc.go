package opus

import "math/bits"

// rangeEncoder is the opposite of rangeDecoder.
type rangeEncoder struct {
	coder
	data  []byte
	off   int // bytes at the start
	back  int // bytes at the end
	low   uint32
	carry int // bytes of 255 that a carry could still change
	held  int // the byte before those, or -1

	window uint64 // plain bits
	count  int    // of them
	full   bool   // did not fit
}

func (e *rangeEncoder) init(data []byte) {
	*e = rangeEncoder{coder: coder{size: 1 << 31, used: 33}, data: data, held: -1}
}

func (e *rangeEncoder) put(b byte) {
	if e.off+e.back >= len(e.data) {
		e.full = true
		return
	}
	e.data[e.off] = b
	e.off++
}

func (e *rangeEncoder) putBack(b byte) {
	if e.off+e.back >= len(e.data) {
		e.full = true
		return
	}
	e.back++
	e.data[len(e.data)-e.back] = b
}

func (e *rangeEncoder) emit(c int) {
	if c == 255 {
		e.carry++
		return
	}
	over := c >> 8
	if e.held >= 0 {
		e.put(byte(e.held + over))
	}
	for ; e.carry > 0; e.carry-- {
		e.put(byte(255 + over))
	}
	e.held = c & 255
}

func (e *rangeEncoder) normalize() {
	for e.size <= 1<<23 {
		e.emit(int(e.low >> 23))
		e.low = e.low << 8 & (1<<31 - 1)
		e.size <<= 8
		e.used += 8
	}
}

// encode writes a symbol that has the part from low to high of a total of frequencies.
func (e *rangeEncoder) encode(low, high, total uint32) {
	e.part(e.size/total, low, high, total)
}

func (e *rangeEncoder) part(unit, low, high, total uint32) {
	if low > 0 {
		e.low += e.size - unit*(total-low)
		e.size = unit * (high - low)
	} else {
		e.size -= unit * (total - high)
	}
	e.normalize()
}

func (e *rangeEncoder) flag(set bool, log uint) {
	s := e.size >> (log & 31)
	if set {
		e.low += e.size - s
		e.size = s
	} else {
		e.size -= s
	}
	e.normalize()
}

func (e *rangeEncoder) symbol(v int, model []uint8, log uint) {
	unit := e.size >> (log & 31)
	if v > 0 {
		e.low += e.size - unit*uint32(model[v-1])
		e.size = unit * uint32(model[v-1]-model[v])
	} else {
		e.size -= unit * uint32(model[v])
	}
	e.normalize()
}

func (e *rangeEncoder) uniform(v, n uint32) {
	n--
	if l := bits.Len32(n); l > 8 {
		l -= 8
		e.encode(v>>l, v>>l+1, n>>l+1)
		e.bits(v&(1<<l-1), l)
		return
	}
	e.encode(v, v+1, n+1)
}

func (e *rangeEncoder) bits(v uint32, n int) {
	e.window |= uint64(v) << uint(e.count)
	e.count += n
	for e.count >= 8 {
		e.putBack(byte(e.window))
		e.window >>= 8
		e.count -= 8
	}
	e.used += n
}

func (e *rangeEncoder) bit(set bool) {
	v := uint32(0)
	if set {
		v = 1
	}
	e.bits(v, 1)
}

// laplace returns the number that was written, which can be closer to zero than v.
func (e *rangeEncoder) laplace(v int32, zero uint32, decay int32) int32 {
	unit := e.size >> 15
	low, width := uint32(0), zero
	if v != 0 {
		n, negative := v, v < 0
		if negative {
			n = -n
		}
		low = zero
		width = uint32(int32(32768-32-zero) * (16384 - decay) >> 15)
		i := int32(1)
		for ; width > 0 && i < n; i++ {
			width *= 2
			low += width + 2
			width = uint32(int32(width) * decay >> 15)
		}
		if width == 0 {
			most := int32(32768 - low)
			if negative {
				most++
			}
			extra := min(n-i, most>>1-1)
			low += uint32(2*extra + 1)
			if negative {
				low--
			}
			width = min(1, 32768-low)
			v = i + extra
			if negative {
				v = -v
			}
		} else {
			width++
			if !negative {
				low += width
			}
		}
	}
	e.part(unit, low, low+width, 32768)
	return v
}

// shrink makes the frame smaller.
func (e *rangeEncoder) shrink(n int) {
	copy(e.data[n-e.back:n], e.data[len(e.data)-e.back:])
	e.data = e.data[:n]
}

// finish writes what is left. It returns the bytes that are needed at the start, if no
// plain bits were written.
func (e *rangeEncoder) finish() int {
	l := bits.LeadingZeros32(e.size)
	mask := uint32(1<<31-1) >> uint(l)
	end := (e.low + mask) &^ mask
	if end|mask >= e.low+e.size {
		l++
		mask >>= 1
		end = (e.low + mask) &^ mask
	}
	for ; l > 0; l -= 8 {
		e.emit(int(end >> 23))
		end = end << 8 & (1<<31 - 1)
	}
	if e.held >= 0 || e.carry > 0 {
		e.emit(0)
	}
	clear(e.data[e.off : len(e.data)-e.back])
	if e.count > 0 {
		if e.back >= len(e.data) {
			e.full = true
			return e.off
		}
		if e.off+e.back >= len(e.data) && -l < e.count {
			e.window &= 1<<uint(-l) - 1
			e.full = true
		}
		e.data[len(e.data)-e.back-1] |= byte(e.window)
	}
	return e.off
}

// patch replaces the first n bits, which were written as if they were unknown.
func (e *rangeEncoder) patch(v uint32, n uint) {
	shift := 8 - n
	mask := byte(1<<n-1) << shift
	switch {
	case e.off > 0:
		e.data[0] = e.data[0]&^mask | byte(v)<<shift
	case e.held >= 0:
		e.held = int(byte(e.held)&^mask | byte(v)<<shift)
	default:
		e.low = e.low&^(uint32(mask)<<23) | v<<(23+shift)
	}
}
