package vorbis

import (
	"math"
	mathbits "math/bits"
	"slices"
)

// fastBits is the length of codes that need one look into a table.
const fastBits = 10

// codebook has a code for numbers, each of which can stand for a vector.
type codebook struct {
	size    int // of the vectors
	entries int
	values  []float32 // or nil
	bits    int       // that index fast
	// fast has for the next bits the number and the length of its code, which is in the
	// lower 8 bits. Zero is for codes that do not exist. If long is set, the number is the
	// place in rest from where to search.
	fast []uint32
	rest []longCode // sorted
}

const long = 0x80

type longCode struct {
	code  uint32 // with its first bit on top
	entry uint32 // as in codebook.fast
}

// maxValues limits the memory of all codebooks of a stream.
const maxValues = 1 << 24

// parse reads a codebook. Budget is how many values there may be.
func (c *codebook) parse(r *bits, budget *int) error {
	if r.read(24) != 0x564342 {
		return formatError("no codebook where one should be")
	}
	c.size = int(r.read(16))
	c.entries = int(r.read(24))
	*budget -= c.entries * max(c.size, 1)
	if *budget < 0 {
		return formatError("the codebooks are too large")
	}
	lengths := make([]uint8, c.entries)
	if r.flag() { // in order
		length := uint8(r.read(5)) + 1
		for i := 0; i < c.entries; length++ {
			n := int(r.read(mathbits.Len(uint(c.entries - i))))
			if n > c.entries-i || length > 32 || r.over() {
				return formatError("bad codebook")
			}
			for range n {
				lengths[i] = length
				i++
			}
		}
	} else {
		sparse := r.flag()
		if r.left() < c.entries {
			return formatError("bad codebook")
		}
		for i := range lengths {
			if !sparse || r.flag() {
				lengths[i] = uint8(r.read(5)) + 1
			}
		}
	}
	if err := c.build(lengths); err != nil {
		return err
	}
	kind := r.read(4)
	if kind == 0 {
		return nil
	}
	if kind > 2 || c.size == 0 {
		return formatError("bad codebook")
	}
	low, step := unpack(r.read(32)), unpack(r.read(32))
	width := int(r.read(4)) + 1
	sum := r.flag()
	n := c.entries * c.size
	if kind == 1 {
		n = roots(c.entries, c.size)
	}
	if r.left() < n*width {
		return formatError("bad codebook")
	}
	list := make([]float32, n)
	for i := range list {
		list[i] = float32(r.read(width))
	}
	c.values = make([]float32, c.entries*c.size)
	if n == 0 {
		return nil
	}
	for e := range c.entries {
		last, rest := float32(0), e
		for k := range c.size {
			at := e*c.size + k
			v := float32(0)
			if kind == 1 {
				v = list[rest%n]
				rest /= n
			} else {
				v = list[at]
			}
			v = float32(v*step) + low + last
			if sum {
				last = v
			}
			c.values[at] = v
		}
	}
	return nil
}

// unpack returns the number that is stored in 32 bits.
func unpack(v uint32) float32 {
	m := float64(v & 0x1fffff)
	if v>>31 != 0 {
		m = -m
	}
	return float32(math.Ldexp(m, int(v>>21&0x3ff)-788))
}

// roots returns the largest number whose power of size is not above entries.
func roots(entries, size int) int {
	fits := func(v int) bool {
		p := 1
		for range size {
			if p *= v; p > entries {
				return false
			}
			if v < 2 {
				break
			}
		}
		return true
	}
	v := int(math.Pow(float64(entries), 1/float64(size)))
	for !fits(v) {
		v--
	}
	for v < entries && fits(v+1) {
		v++
	}
	return v
}

// codes returns the code of each number, with the first bit on top. Numbers without
// one have a length of 0.
func codes(lengths []uint8) ([]uint32, error) {
	list := make([]uint32, len(lengths))
	// For each length, the code of the next free place in the tree, if its last bit is set.
	// That is how libvorbis hands them out: always the leftmost.
	var free [33]uint64
	first := true
	used, last := 0, uint8(0)
	for i, n := range lengths {
		if n == 0 {
			continue
		}
		used, last = used+1, n
		if first {
			first = false
			for k := 1; k <= int(n); k++ {
				free[k] = 1 << (32 - k)
			}
			continue
		}
		k := int(n)
		for k > 0 && free[k] == 0 {
			k--
		}
		if k == 0 {
			return nil, formatError("a codebook has too many codes")
		}
		code := free[k]
		free[k] = 0
		list[i] = uint32(code)
		for j := k + 1; j <= int(n); j++ {
			free[j] = code + 1<<(32-j)
		}
	}
	if used == 1 && last == 1 {
		return list, nil
	}
	for _, f := range free {
		if f != 0 {
			return nil, formatError("a codebook has too few codes")
		}
	}
	return list, nil
}

func (c *codebook) build(lengths []uint8) error {
	list, err := codes(lengths)
	if err != nil {
		return err
	}
	most, used := 1, 0
	for _, n := range lengths {
		most = max(most, int(n))
		if n > 0 {
			used++
		}
	}
	c.bits = min(most, fastBits)
	c.fast = make([]uint32, 1<<c.bits)
	for i, n := range lengths {
		n := int(n)
		x := uint32(i)<<8 | uint32(n)
		switch {
		case n == 0:
		case used == 1 && n == 1:
			c.fast[0], c.fast[1] = x, x
		case n <= c.bits:
			for k := int(mathbits.Reverse32(list[i])); k < len(c.fast); k += 1 << n {
				c.fast[k] = x
			}
		default:
			c.rest = append(c.rest, longCode{list[i], x})
		}
	}
	slices.SortFunc(c.rest, func(a, b longCode) int {
		if a.code < b.code {
			return -1
		}
		return 1
	})
	for i := len(c.rest) - 1; i >= 0; i-- {
		c.fast[mathbits.Reverse32(c.rest[i].code)&(1<<c.bits-1)] = uint32(i)<<8 | long
	}
	return nil
}

// find returns the entry of a code that is longer than fastBits.
func (c *codebook) find(x uint32, acc uint64) uint32 {
	code := mathbits.Reverse32(uint32(acc))
	i := int(x >> 8)
	n := 1
	for i+n < len(c.rest) && c.rest[i+n].code <= code {
		i += n
		n *= 2
	}
	for ; n > 0; n /= 2 {
		if i+n < len(c.rest) && c.rest[i+n].code <= code {
			i += n
		}
	}
	return c.rest[i].entry
}

// number reads a code. It returns false at the end of the packet.
func (c *codebook) number(r *bits) (int, bool) {
	if r.n < 32 {
		r.refill()
	}
	x := c.fast[r.acc&uint64(len(c.fast)-1)]
	if x&long != 0 {
		x = c.find(x, r.acc)
	}
	n := int(x & 0xff)
	r.acc >>= n & 63
	r.n -= n
	return int(x >> 8), n > 0 && r.fake <= r.n
}

// add adds vectors to all of dst, one after another. It returns false at the end of the packet.
func (c *codebook) add(r *bits, dst []float32) bool {
	size, values, fast := c.size, c.values, c.fast
	if r.fake > 0 || len(dst)%size != 0 {
		return c.addSlow(r, dst)
	}
	acc, left, b := r.acc, r.n, r.b
	for len(dst) >= size {
		if left < 32 {
			if len(b) < 8 {
				break
			}
			acc |= binary64(b) << (left & 63)
			k := (63 - left) >> 3
			b = b[k:]
			left += 8 * k
		}
		x := fast[acc&uint64(len(fast)-1)]
		if x&long != 0 {
			x = c.find(x, acc)
		}
		n := int(x & 0xff)
		if n == 0 {
			break
		}
		acc >>= n & 63
		left -= n
		at := int(x>>8) * size
		switch size {
		case 2:
			v, d := values[at:][:2], dst[:2]
			d[0] += v[0]
			d[1] += v[1]
		case 4:
			v, d := values[at:][:4], dst[:4]
			d[0] += v[0]
			d[1] += v[1]
			d[2] += v[2]
			d[3] += v[3]
		default:
			v, d := values[at:][:size], dst[:size]
			for i, v := range v {
				d[i] += v
			}
		}
		dst = dst[size:]
	}
	r.acc, r.n, r.b = acc, left, b
	return c.addSlow(r, dst)
}

func (c *codebook) addSlow(r *bits, dst []float32) bool {
	for len(dst) > 0 {
		e, ok := c.number(r)
		if !ok {
			return false
		}
		v := c.values[e*c.size:][:c.size]
		n := min(len(dst), len(v))
		for i, v := range v[:n] {
			dst[i] += v
		}
		dst = dst[n:]
	}
	return true
}

// addApart adds vectors whose values are far from each other. If the packet ends, it adds
// nothing, as in libvorbis.
func (c *codebook) addApart(r *bits, dst []float32) bool {
	step := len(dst) / c.size
	if r.left() < 32*step {
		try := *r
		for range step {
			if _, ok := c.number(&try); !ok {
				return false
			}
		}
	}
	for i := range step {
		e, ok := c.number(r)
		if !ok {
			return false
		}
		for k, v := range c.values[e*c.size:][:c.size] {
			dst[i+k*step] += v
		}
	}
	return true
}
