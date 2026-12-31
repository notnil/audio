package mp3

import (
	"math"
	"sync"
)

const (
	blockLong = iota
	blockStart
	blockShort
	blockStop
)

const lines = 576 // frequencies of a granule

// granule is the side information of a granule for one channel.
type granule struct {
	bits     int
	big      int // pairs of numbers
	gain     int
	compress int // sizes of the scale factors
	block    int
	mixed    bool
	tables   [3]int
	regions  [2]int // bands that use the first two tables
	lower    [3]int // gains of short windows
	boost    bool   // of the scale factors at high frequencies
	coarse   bool   // steps of the scale factors
	quads    int    // table
	share    int    // groups of scale factors that are the same as in the granule before
	layout   *layout

	// for the encoder
	end  int    // of the numbers that are not zero
	size [4]int // of the scale factors
}

// layout has the bands in the order of the bit stream.
type layout struct {
	starts      []uint16
	long, short int // how many bands there are, with three for each short one
}

// layouts are for long, short and mixed blocks.
var layouts = sync.OnceValue(func() *[9][3]layout {
	t := new([9][3]layout)
	for rate := range t {
		long, short := longBands[rate][:], shortBands[rate][:]
		add := func(l *layout, from int) {
			at := l.starts[len(l.starts)-1]
			for i := from; i < 13; i++ {
				for range 3 {
					at += short[i+1] - short[i]
					l.starts = append(l.starts, at)
				}
			}
			l.short = 3 * (13 - from)
		}
		t[rate][0] = layout{long, 22, 0}
		t[rate][1].starts = []uint16{0}
		add(&t[rate][1], 0)
		n := 6
		if rate < 3 {
			n = 8
		}
		t[rate][2] = layout{starts: append([]uint16(nil), long[:n+1]...), long: n}
		add(&t[rate][2], 3)
	}
	return t
})

// side is the side information of a frame.
type side struct {
	back     int // where the main data begins, bytes before that of this frame
	granules [2][2]granule
}

func (s *side) read(h *header, b *bits) error {
	mpeg1 := h.version == 0
	share := 0
	if mpeg1 {
		s.back = b.read(9)
		b.read(7 - 2*h.channels)
		share = b.read(4 * h.channels)
	} else {
		s.back = b.read(8)
		b.read(h.channels)
	}
	set := &layouts()[3*h.version+h.rate]
	for i := range h.granules() {
		for c := range h.channels {
			g := &s.granules[i][c]
			*g = granule{}
			g.bits = b.read(12)
			g.big = b.read(9)
			g.gain = b.read(8)
			if mpeg1 {
				g.compress = b.read(4)
			} else {
				g.compress = b.read(9)
			}
			if g.big > lines/2 {
				return errDamaged
			}
			if i == 1 {
				g.share = share >> (4 * (h.channels - 1 - c)) & 15
			}
			g.layout = &set[0]
			if b.read(1) != 0 {
				g.block = b.read(2)
				g.mixed = b.read(1) != 0
				if g.block == blockLong {
					return errDamaged
				}
				g.regions = [2]int{8, 100}
				if g.block == blockShort {
					g.share = 0
					g.layout = &set[2]
					if !g.mixed {
						g.regions[0] = 9
						g.layout = &set[1]
					}
				}
				g.tables = [3]int{b.read(5), b.read(5)}
				g.lower = [3]int{b.read(3), b.read(3), b.read(3)}
			} else {
				g.tables = [3]int{b.read(5), b.read(5), b.read(5)}
				g.regions = [2]int{b.read(4) + 1, b.read(3) + 1}
			}
			if mpeg1 {
				g.boost = b.read(1) != 0
			} else {
				g.boost = g.compress >= 500
			}
			g.coarse = b.read(1) != 0
			g.quads = b.read(1)
		}
	}
	return nil
}

// groups says how many bands have scale factors of the same size: for long, mixed and short
// blocks, first for MPEG 1, then for each kind of MPEG 2.
var groups = [3][7][4]uint8{
	{{6, 5, 5, 5}, {6, 5, 5, 5}, {6, 5, 7, 3}, {11, 10, 0, 0}, {7, 7, 7, 0}, {6, 6, 6, 3}, {8, 8, 5, 0}},
	{{8, 9, 6, 12}, {6, 9, 9, 9}, {6, 9, 12, 6}, {15, 18, 0, 0}, {6, 15, 12, 0}, {6, 12, 9, 6}, {6, 18, 9, 0}},
	{{9, 9, 6, 12}, {9, 9, 9, 9}, {9, 9, 12, 6}, {18, 18, 0, 0}, {12, 12, 12, 0}, {12, 9, 9, 6}, {15, 12, 9, 0}},
}

// factorSizes1 has the bits of the scale factors for MPEG 1.
var factorSizes1 = [16][2]uint8{{0, 0}, {0, 1}, {0, 2}, {0, 3}, {3, 0}, {1, 1}, {1, 2}, {1, 3}, {2, 1}, {2, 2}, {2, 3}, {3, 1}, {3, 2}, {3, 3}, {4, 2}, {4, 3}}

// factorSizes2 has how many sizes there are for each group in MPEG 2. The last three are for
// the second channel with intensity stereo.
var factorSizes2 = [6][4]uint8{{5, 5, 4, 4}, {5, 5, 4, 1}, {4, 3, 1, 1}, {5, 6, 6, 1}, {4, 4, 4, 1}, {4, 3, 1, 1}}

// boosts are added to the scale factors of high frequencies.
var boosts = [22]uint8{11: 1, 1, 1, 1, 2, 2, 3, 3, 3, 2}

// factors are the scale factors of a granule, or the positions of intensity stereo.
type factors [39]uint8

const illegal = 255 // a position that means that a band does not use intensity stereo

// read reads the scale factors. For MPEG 1, f has those of the granule before. The positions
// are the same but for the illegal ones.
func (f *factors) read(b *bits, h *header, g *granule, intense bool, places *factors) {
	kind := 0
	if g.layout.short > 0 {
		kind = 2 - min(g.layout.long, 1)
	}
	var sizes [4]uint8
	row := 0
	share := g.share
	if h.version == 0 {
		t := factorSizes1[g.compress]
		sizes = [4]uint8{t[0], t[0], t[1], t[1]}
	} else {
		share = 0
		v, i := g.compress, 0
		if intense {
			v, i = v>>1, 3
		}
		for ; ; i++ {
			m := &factorSizes2[i]
			all := int(m[0]) * int(m[1]) * int(m[2]) * int(m[3])
			if v >= all && i%3 < 2 {
				v -= all
				continue
			}
			for k := 3; k >= 0; k-- {
				sizes[k] = uint8(v % int(m[k]))
				v /= int(m[k])
			}
			break
		}
		row = 1 + i
	}
	at := 0
	for i, n := range groups[kind][row] {
		if share>>(3-i)&1 == 0 {
			size := int(sizes[i])
			for j := range int(n) {
				v := uint8(b.read(size))
				f[at+j], places[at+j] = v, v
				if h.version != 0 && size > 0 && int(v) == 1<<size-1 {
					places[at+j] = illegal
				}
			}
		}
		at += int(n)
	}
	clear(f[at:])
}

var gains = sync.OnceValue(func() *[512]float32 {
	t := new([512]float32) // of 2^((i-400)/4)
	for i := range t {
		t[i] = float32(math.Exp2(float64(i-400) / 4))
	}
	return t
})

// spectrum decodes the numbers of a granule and scales them. It returns how many there are
// before only zeros follow.
func (g *granule) spectrum(b *bits, end int, h *header, f *factors, x *[lines]float32) int {
	starts := g.layout.starts
	big := 2 * g.big
	last := len(starts) - 1
	first := min(g.regions[0], last)
	second := min(first+g.regions[1], last)
	borders := [4]int{0, min(big, int(starts[first])), min(big, int(starts[second])), big}
	top := 0
	tables := decodeTables()
	for i, k := range g.tables {
		part := x[borders[i]:borders[i+1]]
		if k == 0 {
			clear(part)
			top = borders[i+1]
			continue
		}
		n := tables[k].pairs(b, part, end)
		top = borders[i] + n
		if n < len(part) {
			break
		}
	}
	if top == big && b.pos < end {
		top += quads(&quadTables()[g.quads], b, x[top:], end)
	}
	clear(x[top:])
	for top > 0 && x[top-1] == 0 {
		top--
	}

	exponent := g.gain - 210 + 400
	if h.joint && h.extension&2 != 0 {
		exponent -= 2 // the sum of both channels
	}
	shift := 1
	if g.coarse {
		shift = 2
	}
	t := gains()
	for i := range last {
		from, to := int(starts[i]), int(starts[i+1])
		if from >= top {
			break
		}
		v := exponent
		factor := 0
		if i < len(f) {
			factor = int(f[i])
		}
		if i >= g.layout.long {
			v -= g.lower[(i-g.layout.long)%3] * 8
		} else if g.boost && g.layout.short == 0 && i < len(boosts) {
			factor += int(boosts[i])
		}
		scale(x[from:to], t[max(0, v-factor<<shift)])
	}
	return top
}

// reorder puts the numbers of the three windows of short blocks beside each other.
func (l *layout) reorder(x *[lines]float32) {
	var y [lines]float32
	from := int(l.starts[l.long])
	at := from
	for i := l.long; i+3 < len(l.starts); i += 3 {
		a, n := int(l.starts[i]), int(l.starts[i+1]-l.starts[i])
		p, q, r := x[a:][:n], x[a+n:][:n], x[a+2*n:][:n]
		for j := range n {
			y[at], y[at+1], y[at+2] = p[j], q[j], r[j]
			at += 3
		}
	}
	copy(x[from:], y[from:])
}

// panning has the gains of both channels for the positions of MPEG 1.
var panning = [7][2]float32{{0, 1}, {0.21132487, 0.78867513}, {0.3660254, 0.6339746}, {0.5, 0.5}, {0.6339746, 0.3660254}, {0.78867513, 0.21132487}, {1, 0}}

// intensity makes both channels from the first one where the second one has nothing.
func (h *header) intensity(x, y *[lines]float32, g *granule, places *factors) {
	l := g.layout
	n := l.long + l.short
	var most [3]int // the last band with something in the second channel
	most = [3]int{-1, -1, -1}
	for i := range n {
		for _, v := range y[l.starts[i]:l.starts[i+1]] {
			if v != 0 {
				most[i%3] = i
				break
			}
		}
	}
	if l.long > 0 {
		m := max(most[0], most[1], most[2])
		most = [3]int{m, m, m}
	}
	// The last bands have no position of their own.
	blocks := 1
	if l.short > 0 {
		blocks = 3
	}
	var where [39]uint8
	copy(where[:], places[:])
	usual := uint8(0)
	if h.version == 0 {
		usual = 3
	}
	for i := range blocks {
		top := n - blocks + i
		before := top - blocks
		if most[i] >= before {
			where[top] = usual
		} else {
			where[top] = where[before]
		}
	}
	middle := h.extension&2 != 0
	for i := range n {
		a, b := x[l.starts[i]:l.starts[i+1]], y[l.starts[i]:l.starts[i+1]]
		place := int(where[i])
		if i <= most[i%3] || h.version == 0 && place > 6 || place > 63 {
			if middle {
				both(a, b)
			}
			continue
		}
		var left, right float32
		if h.version == 0 {
			left, right = panning[place][0], panning[place][1]
		} else {
			steps := (place + 1) >> 1 << (g.compress & 1)
			left, right = 1, gains()[max(0, 400-steps)]
			if place&1 != 0 {
				left, right = right, left
			}
		}
		if middle {
			left, right = left*math.Sqrt2, right*math.Sqrt2
		}
		for j, v := range a {
			a[j], b[j] = v*left, v*right
		}
	}
}

// smooth reduces the aliases between the first n subbands and those after them.
func smoothGo(x *[lines]float32, n int) {
	for k := 1; k <= n; k++ {
		a := (*[8]float32)(x[18*k-8:])
		b := (*[8]float32)(x[18*k:])
		for i, w := range &aliases {
			u, d := b[i], a[7-i]
			b[i] = float32(u*w[0]) - float32(d*w[1])
			a[7-i] = float32(u*w[1]) + float32(d*w[0])
		}
	}
}

var aliases = func() (t [8][2]float32) {
	for i, c := range [8]float64{-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037} {
		s := math.Sqrt(1 + c*c)
		t[i] = [2]float32{float32(1 / s), float32(-c / s)}
	}
	return t
}()
