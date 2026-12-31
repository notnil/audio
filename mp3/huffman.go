package mp3

import (
	"encoding/binary"
	"math"
	"sync"
)

// padding is how many zeros must follow the data of a bit reader.
const padding = 8

// bits reads from data that has the padding.
type bits struct {
	data []byte
	pos  int // in bits
}

func (b *bits) read(n int) int {
	v := b.peek() >> 1 >> (63 - uint(n))
	b.pos += n
	return int(v)
}

// peek returns at least 57 bits, from the highest one down.
func (b *bits) peek() uint64 {
	if at := b.pos >> 3; uint(at) <= uint(len(b.data)-8) && len(b.data) >= 8 {
		return binary.BigEndian.Uint64(b.data[at:]) << (b.pos & 7)
	}
	return 0
}

const (
	quickBits = 10
	firstBits = 8
)

// decodeTable finds pairs of numbers.
type decodeTable struct {
	// quick has entries for a code with its signs: length | (16+x)<<5 | (16+y)<<10,
	// or 0 if it is longer than quickBits.
	quick [1 << quickBits]uint16

	// first has them for a code without signs: length | x<<8 | y<<12, or if it is longer than
	// firstBits, the place in second<<5 | the bits to look at | 1<<31.
	first  [1 << firstBits]uint32
	second []uint16 // length | x<<8 | y<<12

	escape int // bits that follow a 15
}

// The numbers are to the power of 4/3 in the result.
var powers [8192 + 16]float32

var signed [32]float32 // from -16 to 15

var decodeTables = sync.OnceValue(func() *[32]*decodeTable {
	for i := range powers {
		powers[i] = float32(math.Pow(float64(i), 4./3))
	}
	for i := range 16 {
		signed[16+i], signed[16-i] = powers[i], -powers[i]
	}
	signed[0] = 0
	signed[16] = 0
	list := new([32]*decodeTable)
	for i := range list {
		switch {
		case i == 0, i == 4, i == 14:
			list[i] = new(decodeTable)
		case i < 16:
			list[i] = newDecodeTable(&codeTables[i])
		case i == 16:
			list[i] = newDecodeTable(&codeTables[0])
		case i == 24:
			list[i] = newDecodeTable(&codeTables[14])
		default:
			t := *list[i&^7]
			list[i] = &t
		}
		if i >= 16 {
			list[i].escape = int(escapeBits[i-16])
			for j, v := range list[i].quick {
				if x, y := v>>5&31, v>>10; x == 1 || x == 31 || y == 1 || y == 31 {
					list[i].quick[j] = 0 // a 15
				}
			}
		}
	}
	return list
})

func newDecodeTable(c *codeTable) *decodeTable {
	t := new(decodeTable)
	var longest [1 << firstBits]int
	for _, v := range c.codes {
		if n := int(v & 31); n > firstBits {
			p := &longest[v>>5>>(n-firstBits)]
			*p = max(*p, n-firstBits)
		}
	}
	for i, n := range longest {
		if n > 0 {
			t.first[i] = 1<<31 | uint32(len(t.second))<<5 | uint32(n)
			t.second = append(t.second, make([]uint16, 1<<n)...)
		}
	}
	for i, v := range c.codes {
		x, y := i/c.size, i%c.size
		n, code := int(v&31), int(v>>5)
		entry := uint32(n | x<<8 | y<<12)
		if n <= firstBits {
			for j := range 1 << (firstBits - n) {
				t.first[code<<(firstBits-n)|j] = entry
			}
		} else {
			e := t.first[code>>(n-firstBits)]
			at, size := int(e>>5&(1<<20-1)), int(e&31)
			rest := n - firstBits
			low := code & (1<<rest - 1)
			for j := range 1 << (size - rest) {
				t.second[at+low<<(size-rest)+j] = uint16(entry)
			}
		}
		signs := min(x, 1) + min(y, 1)
		all := n + signs
		if all > quickBits {
			continue
		}
		for s := range 1 << signs {
			u, v, s := x, y, s
			if y > 0 {
				if s&1 != 0 {
					v = -y
				}
				s >>= 1
			}
			if x > 0 && s&1 != 0 {
				u = -x
			}
			from := (code<<signs | s0(x, y, u, v)) << (quickBits - all)
			for j := range 1 << (quickBits - all) {
				t.quick[from|j] = uint16(all | (16+u)<<5 | (16+v)<<10)
			}
		}
	}
	return t
}

// s0 returns the bits for the signs of u and v.
func s0(x, y, u, v int) (s int) {
	if x > 0 {
		s = 0
		if u < 0 {
			s = 1
		}
	}
	if y > 0 {
		s <<= 1
		if v < 0 {
			s |= 1
		}
	}
	return s
}

// pairs decodes pairs of numbers until dst is full. It returns how many numbers it has if
// the bits end before.
func (t *decodeTable) pairs(b *bits, dst []float32, end int) int {
	data, pos := b.data, b.pos
	i := 0
	for ; i+1 < len(dst); i += 2 {
		at := pos >> 3
		if pos >= end || uint(at) > uint(len(data)-8) {
			break
		}
		w := binary.BigEndian.Uint64(data[at:]) << (pos & 7)
		d := dst[i:][:2]
		if e := t.quick[w>>(64-quickBits)]; e != 0 {
			pos += int(e & 31)
			d[0], d[1] = signed[e>>5&31], signed[e>>10&31]
			continue
		}
		e := t.first[w>>(64-firstBits)]
		if e>>31 != 0 {
			at := int(e>>5&(1<<20-1)) + int(w<<firstBits>>(64-e&31))
			if at >= len(t.second) {
				break
			}
			e = uint32(t.second[at])
		}
		n := e & 31
		if n == 0 {
			break // there is no such table
		}
		w <<= n
		pos += int(n)
		x, y := int(e>>8&15), int(e>>12&15)
		for k, v := range [2]int{x, y} {
			if v == 0 {
				d[k] = 0
				continue
			}
			if v == 15 && t.escape > 0 {
				v += int(w >> (64 - uint(t.escape)))
				w <<= uint(t.escape)
				pos += t.escape
			}
			d[k] = math.Float32frombits(math.Float32bits(powers[v]) | uint32(w>>32)&(1<<31))
			w <<= 1
			pos++
		}
	}
	if pos > end && i > 0 {
		i -= 2 // the last ones have bits of something else
	}
	b.pos = pos
	return i
}

// quadTable has the same as quick above for four numbers of -1 to 1: length | the numbers
// plus one, with 2 bits each from bit 8 on.
var quadTables = sync.OnceValue(func() *[2][1 << quickBits]uint16 {
	t := new([2][1 << quickBits]uint16)
	for kind := range t {
		for v := range 16 {
			n, code := int(quadCodes[v]&7), int(quadCodes[v]>>3)
			if kind == 1 {
				n, code = 4, 15-v
			}
			var on []int
			for k := range 4 {
				if v&(8>>k) != 0 {
					on = append(on, k)
				}
			}
			all := n + len(on)
			for s := range 1 << len(on) {
				e := uint16(all | 0x55<<8)
				for j, k := range on {
					if s>>(len(on)-1-j)&1 != 0 {
						e -= 1 << (8 + 2*k)
					} else {
						e += 1 << (8 + 2*k)
					}
				}
				from := (code<<len(on) | s) << (quickBits - all)
				for j := range 1 << (quickBits - all) {
					t[kind][from|j] = e
				}
			}
		}
	}
	return t
})

// fours has the numbers for the entries of quadTables without the length.
var fours = func() (t [171][4]float32) {
	for i := range t {
		for k := range 4 {
			t[i][k] = float32(i>>(2*k)&3 - 1)
		}
	}
	return t
}()

// quads decodes four numbers at a time until dst is full or the bits end, and returns how
// many there are.
func quads(t *[1 << quickBits]uint16, b *bits, dst []float32, end int) int {
	data, pos := b.data, b.pos
	i := 0
	for ; i+1 < len(dst); i += 4 {
		at := pos >> 3
		if pos >= end || uint(at) > uint(len(data)-8) {
			break
		}
		w := binary.BigEndian.Uint64(data[at:]) << (pos & 7)
		e := t[w>>(64-quickBits)]
		pos += int(e & 31)
		if pos > end {
			break // some encoders fill up with bits that are no code
		}
		d, v := dst[i:], &fours[min(e>>8, 170)]
		if len(d) < 4 {
			b.pos = pos
			return i + copy(d, v[:])
		}
		*(*[4]float32)(d) = *v
	}
	b.pos = pos
	return i
}
