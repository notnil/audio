package mp3

import (
	mathbits "math/bits"
	"sync"
)

// The lengths of codes for all tables are beside each other, so that one addition of vectors adds
// up all of them. The last lane counts numbers that need more bits.
const lanes = 16

type sums [lanes]uint16

// laneTables are the tables of the lanes. Those of 16 and 24 are for all tables after them.
var laneTables = [lanes - 1]uint8{1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24}

// classes are the first and the last lane for a largest number.
var classes = [16][2]uint8{{0, 0}, {0, 0}, {1, 2}, {3, 4}, {5, 7}, {5, 7}, {8, 10}, {8, 10}, {11, 12}, {11, 12}, {11, 12}, {11, 12}, {11, 12}, {11, 12}, {11, 12}, {11, 12}}

type pairCode struct {
	code uint32
	size uint8
}

type encodeTables struct {
	pairs [256]sums // by 16*x+y, with signs
	quads [2][16]uint8
	codes [lanes - 1][256]pairCode // without signs
}

var encodeCodes = sync.OnceValue(func() *encodeTables {
	t := new(encodeTables)
	for lane, table := range laneTables {
		c := &codeTables[table&15]
		if table == 24 {
			c = &codeTables[14]
		}
		for i, v := range c.codes {
			x, y := i/c.size, i%c.size
			t.codes[lane][16*x+y] = pairCode{v >> 5, uint8(v & 31)}
			t.pairs[16*x+y][lane] = uint16(int(v&31) + min(x, 1) + min(y, 1))
		}
	}
	for x := range 16 {
		for y := range 16 {
			t.pairs[16*x+y][lanes-1] = uint16(x/15 + y/15)
		}
	}
	for v := range 16 {
		n := mathbits.OnesCount(uint(v))
		t.quads[0][v] = uint8(int(quadCodes[v]&7) + n)
		t.quads[1][v] = uint8(4 + n)
	}
	return t
})

// addPairsGo adds up the lengths for q, which has an even number of values.
func addPairsGo(t *[256]sums, q []int32, s *sums) {
	for ; len(q) >= 2; q = q[2:] {
		p := &t[(min(q[0], 15)*16+min(q[1], 15))&255]
		for i, v := range p {
			s[i] += v
		}
	}
}

// best returns the table with the fewest bits for sums and the largest number.
func (s *sums) best(most int32) (n, table int) {
	switch {
	case most == 0:
		return 0, 0
	case most < 16:
		c := &classes[most]
		lane := c[0]
		n = int(s[lane&15])
		for i := lane + 1; i <= c[1]; i++ {
			if v := int(s[i&15]); v < n {
				n, lane = v, i
			}
		}
		return n, int(laneTables[lane])
	}
	need := uint8(mathbits.Len32(uint32(most - 15)))
	a, b := 0, 8
	for escapeBits[a] < need {
		a++
	}
	for escapeBits[b] < need {
		b++
	}
	big := int(s[lanes-1])
	n, table = int(s[13])+big*int(escapeBits[a]), 16+a
	if v := int(s[14]) + big*int(escapeBits[b]); v < n {
		n, table = v, 16+b
	}
	return n, table
}

// countBand returns about how many bits a band needs.
func (t *encodeTables) countBand(q []int32, most int32) int {
	if most == 0 {
		return 0
	}
	var s sums
	addPairs(&t.pairs, q, &s)
	n, _ := s.best(most)
	if most == 1 {
		// Small numbers can be in fours at the end of the spectrum.
		var a, b int
		for ; len(q) >= 4; q = q[4:] {
			v := (q[0]<<3 | q[1]<<2 | q[2]<<1 | q[3]) & 15
			a += int(t.quads[0][v])
			b += int(t.quads[1][v])
		}
		if len(q) >= 2 {
			v := (q[0]<<3 | q[1]<<2) & 15
			a += int(t.quads[0][v])
			b += int(t.quads[1][v])
		}
		n = min(n, a, b)
	}
	return n
}

// arrange finds the tables and regions for the numbers of a granule. It returns the bits.
func (g *granule) arrange(t *encodeTables, q *[lines]int32) int {
	end := lines
	for end > 0 && q[end-1]|q[end-2] == 0 {
		end -= 2
	}
	big := end
	for big >= 4 && uint32(q[big-1]|q[big-2]|q[big-3]|q[big-4]) <= 1 {
		big -= 4
	}
	if end-big > 0 && big+(end-big+3)/4*4 > lines {
		big += 2
	}
	var a, b int
	for i := big; i < end; i += 4 {
		v := (q[i]<<3 | q[i+1]<<2 | q[i+2]<<1 | q[i+3]) & 15
		a += int(t.quads[0][v])
		b += int(t.quads[1][v])
	}
	total := min(a, b)
	g.quads = 0
	if b < a {
		g.quads = 1
	}
	g.big = big / 2
	g.end = end
	g.tables = [3]int{}
	g.regions = [2]int{1, 1}
	if g.block != blockLong {
		g.regions = [2]int{8, 100}
		if g.block == blockShort {
			g.regions[0] = 9
		}
	}
	if big == 0 {
		return total
	}

	// The sums before each band.
	starts := g.layout.starts
	var before [40]sums
	var most [40]int32
	n := 0
	for ; n+1 < len(starts) && int(starts[n]) < big; n++ {
		part := q[starts[n]:min(big, int(starts[n+1]))]
		before[n+1] = before[n]
		addPairs(&t.pairs, part, &before[n+1])
		for _, v := range part {
			most[n] = max(most[n], v)
		}
	}
	size := func(from, to int, most int32) (int, int) {
		if from >= to {
			return 0, 0
		}
		var s sums
		for i := range s {
			s[i] = before[to][i] - before[from][i]
		}
		return s.best(most)
	}
	if g.block != blockLong {
		first := min(n, g.regions[0])
		var m [2]int32
		for i := range n {
			k := 0
			if i >= first {
				k = 1
			}
			m[k] = max(m[k], most[i])
		}
		a, b := 0, 0
		a, g.tables[0] = size(0, first, m[0])
		b, g.tables[1] = size(first, n, m[1])
		return total + a + b
	}
	// tail has the bits of the last region if it starts at each band.
	var tail, tailTable [40]int
	m := int32(0)
	for i := n - 1; i >= 0; i-- {
		m = max(m, most[i])
		tail[i], tailTable[i] = size(i, n, m)
	}
	least := 1 << 30
	first := int32(0)
	for i := 1; i <= min(16, n); i++ {
		first = max(first, most[i-1])
		a, ta := size(0, i, first)
		if a >= least {
			break
		}
		m := int32(0)
		for j := i + 1; j <= i+8; j++ {
			b, tb := 0, 0
			if i < n {
				if j <= n {
					m = max(m, most[j-1])
				}
				b, tb = size(i, min(j, n), m)
			}
			if v := a + b + tail[min(j, n)]; v < least {
				least = v
				g.regions = [2]int{i, j - i}
				g.tables = [3]int{ta, tb, tailTable[min(j, n)]}
			}
			if j >= n {
				break
			}
		}
	}
	return total + least
}
