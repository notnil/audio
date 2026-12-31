package mp3

import "math"

// Layers 1 and 2 have a number of bits for each subband. Kinds of up to 16 bits are for one
// number, with one step less than there could be. The kinds after that have 3, 5 and 9
// steps, and three numbers share a code.
var (
	kinds1  = []uint8{0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	kinds2A = []uint8{0, 17, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	kinds2B = []uint8{0, 17, 18, 3, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16}
	kinds2C = []uint8{0, 17, 18, 3, 19, 4, 5, 16}
	kinds2D = []uint8{0, 17, 18, 16}
	kinds2E = []uint8{0, 17, 18, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
	kinds2F = []uint8{0, 17, 18, 3, 19, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}
)

// allocation returns how many subbands there are and the kinds that each one can have.
func (h *header) allocation() (bands int, kinds [32][]uint8) {
	at := 0
	add := func(k []uint8, n int) {
		for range n {
			kinds[at] = k
			at++
		}
	}
	switch {
	case h.layer == 1:
		add(kinds1, 32)
		return 32, kinds
	case h.version > 0:
		add(kinds2F, 4)
		add(kinds2E[:8], 7)
		add(kinds2E[:4], 19)
		return 30, kinds
	}
	rate := h.bitrate / h.channels
	if rate == 0 {
		rate = 192000
	}
	if rate < 56000 {
		add(kinds2E, 2)
		add(kinds2E[:8], 10)
		if h.rate == 2 {
			return 12, kinds
		}
		return 8, kinds
	}
	add(kinds2A, 3)
	add(kinds2B, 8)
	add(kinds2C, 12)
	add(kinds2D, 7)
	if rate >= 96000 && h.rate != 1 {
		return 30, kinds
	}
	return 27, kinds
}

// steps returns the number of steps of a kind.
func steps(kind uint8) int {
	if kind > 16 {
		return 1<<(kind-16) + 1
	}
	return 1<<kind - 1
}

// decodeOld decodes layers 1 and 2.
func (s *state) decodeOld(f *piece, main []byte, out [][]float32) error {
	h := &f.header
	b := bits{data: main[:f.to+padding], pos: 8 * f.from}
	bands, kinds := h.allocation()
	shared := bands // from here on, both channels have the same numbers
	if h.joint {
		shared = min(bands, 4*h.extension+4)
	}
	var kind [32][2]uint8
	for i := range bands {
		k := kinds[i]
		n := bitsFor(len(k))
		kind[i][0] = k[b.read(n)]
		kind[i][1] = kind[i][0]
		if h.channels == 2 && i < shared {
			kind[i][1] = k[b.read(n)]
		}
	}
	var pattern [32][2]int // which scale factors are the same
	for i := range bands {
		for c := range h.channels {
			if kind[i][c] != 0 && h.layer == 2 {
				pattern[i][c] = b.read(2)
			}
		}
	}
	var factor [32][2][3]float32
	for i := range bands {
		for c := range h.channels {
			k := kind[i][c]
			if k == 0 {
				continue
			}
			next := func() float32 {
				return float32(4 * math.Exp2(-float64(b.read(6))/3) / float64(steps(k)))
			}
			v := next()
			t := [3]float32{v, v, v}
			if h.layer == 2 {
				switch pattern[i][c] {
				case 0:
					t[1] = next()
					t[2] = next()
				case 1:
					t[2] = next()
				case 3:
					t[1] = next()
					t[2] = t[1]
				}
			}
			factor[i][c] = t
		}
	}
	times, group := 12, 1 // of numbers that are together
	if h.layer == 2 {
		times, group = 36, 3
	}
	damaged := false
	for third := range times / 12 {
		var x [2]samples
		for t := 0; t < 12; t += group {
			for i := range bands {
				var v [3]float32
				for c := range h.channels {
					if c == 0 || i < shared {
						v = b.numbers(kind[i][c], group)
					}
					for j := range group {
						x[c][t+j][i] = v[j] * factor[i][c][third]
					}
				}
			}
		}
		if b.pos > 8*f.to {
			damaged = true
			x = [2]samples{}
		}
		for c := range h.channels {
			s.channels[c].synthesize(&x[c], 12, out[c][384*third:][:384])
		}
	}
	if damaged {
		return errDamaged
	}
	return nil
}

func bitsFor(n int) (bits int) {
	for 1<<bits < n {
		bits++
	}
	return bits
}

// numbers reads one or three numbers.
func (b *bits) numbers(kind uint8, n int) (v [3]float32) {
	switch {
	case kind == 0:
	case kind > 16:
		s := steps(kind)
		code := b.read([3]int{5, 7, 10}[kind-17])
		for i := range v {
			v[i] = float32(code%s - s/2)
			code /= s
		}
	default:
		half := 1<<(kind-1) - 1
		for i := range n {
			v[i] = float32(b.read(int(kind)) - half)
		}
	}
	return v
}
