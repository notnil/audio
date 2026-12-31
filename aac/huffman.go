package aac

import (
	"math"
	"sync"
)

// Codebooks that are not for spectral values.
const (
	bookZero      = 0
	bookEscape    = 11
	bookNoise     = 13
	bookIntensity = 14 // with the opposite sign
	bookInPhase   = 15
)

// books describes the codebooks of spectral values.
var books = [12]struct {
	codes  []uint32
	dim    int // values for each codeword
	max    int // the largest value
	signed bool
}{
	1:  {codes1[:], 4, 1, true},
	2:  {codes2[:], 4, 1, true},
	3:  {codes3[:], 4, 2, false},
	4:  {codes4[:], 4, 2, false},
	5:  {codes5[:], 2, 4, true},
	6:  {codes6[:], 2, 4, true},
	7:  {codes7[:], 2, 7, false},
	8:  {codes8[:], 2, 7, false},
	9:  {codes9[:], 2, 12, false},
	10: {codes10[:], 2, 12, false},
	11: {codes11[:], 2, 16, false},
}

// lookup has an entry for each value of the next tableBits bits, and behind them
// smaller tables for longer codes. The signs count as part of the code.
//
// The lowest five bits of an entry are the length, and the rest are the values. A
// length of 0 stands for a longer code: then there are the number of its other bits
// and the start of its table.
type lookup []uint32

const tableBits = 10

type symbol struct {
	code, length, value uint32
}

func newLookup(symbols []symbol) lookup {
	t := make(lookup, 1<<tableBits)
	// The longest code for each start tells the size of the second table.
	var longest [1 << tableBits]uint32
	for _, s := range symbols {
		if s.length > tableBits {
			p := &longest[s.code>>(s.length-tableBits)]
			*p = max(*p, s.length-tableBits)
		}
	}
	for i, n := range longest {
		if n > 0 {
			t[i] = uint32(len(t))<<9 | n<<5
			t = append(t, make([]uint32, 1<<n)...)
		}
	}
	for _, s := range symbols {
		part, code, size, length := t[:1<<tableBits], s.code, uint32(tableBits), s.length
		if length > tableBits {
			e := t[code>>(length-tableBits)]
			length -= tableBits
			code &= 1<<length - 1
			size = e >> 5 & 15
			part = t[e>>9:][:1<<size]
		}
		first := code << (size - length)
		for i := range uint32(1) << (size - length) {
			part[first+i] = s.value<<5 | s.length
		}
	}
	return t
}

// Tables of the decoder. An entry of a book with pairs has two indexes of six bits
// into power, and one with four values has four of three bits into small.
var tables struct {
	sync.Once
	books [12]lookup
	scale lookup

	power [64]float32      // v^(4/3) for v from -32 to 31
	small [8]float32       // for v from -4 to 3
	large [1 << 13]float32 // for v from 0
	gain  [512]float32     // 2^((i-256)/4)
}

func initTables() {
	pow43 := func(v int) float32 { return float32(math.Copysign(math.Pow(math.Abs(float64(v)), 4./3), float64(v))) }
	for n, b := range books {
		if b.codes == nil {
			continue
		}
		var symbols []symbol
		size, low, bits, bias := b.max+1, 0, 6, 32
		if b.signed {
			size, low = 2*b.max+1, b.max
		}
		if b.dim == 4 {
			bits, bias = 3, 4
		}
		for i, c := range b.codes {
			var v [4]int
			nonzero := 0
			for j, r := b.dim-1, i; j >= 0; j-- {
				v[j] = r%size - low
				r /= size
				if v[j] != 0 && !b.signed {
					nonzero++
				}
			}
			for signs := range 1 << nonzero {
				s, value := nonzero, uint32(0)
				for j := range b.dim {
					x := v[j]
					if x != 0 && !b.signed {
						s--
						if signs>>s&1 != 0 {
							x = -x
						}
					}
					value |= uint32(x+bias) << (j * bits)
				}
				symbols = append(symbols, symbol{c>>5<<nonzero | uint32(signs), c&31 + uint32(nonzero), value})
			}
		}
		tables.books[n] = newLookup(symbols)
	}
	var symbols []symbol
	for i, c := range codesScale {
		symbols = append(symbols, symbol{c >> 5, c & 31, uint32(i)})
	}
	tables.scale = newLookup(symbols)
	for i := range tables.power {
		tables.power[i] = pow43(i - 32)
	}
	for i := range tables.small {
		tables.small[i] = pow43(i - 4)
	}
	for i := range tables.large {
		tables.large[i] = pow43(i)
	}
	for i := range tables.gain {
		tables.gain[i] = float32(math.Exp2(float64(i-256) / 4))
	}
}

// find returns the entry of the code at the top of v.
func (t lookup) find(v uint64) uint32 {
	e := t[v>>(64-tableBits)]
	if e&31 == 0 {
		e = t[e>>9+uint32(v<<tableBits>>(64-e>>5&15))]
	}
	return e
}

// spectrum reads the values of a band and multiplies them by a gain. The length of
// dst must be a multiple of 4.
func (b *bits) spectrum(dst []float32, book int, gain float32) error {
	t := tables.books[book]
	if len(t) < 1<<tableBits {
		return errDamaged
	}
	switch {
	case book < 5:
		f := &tables.small
		for ; len(dst) >= 4; dst = dst[4:] {
			d := (*[4]float32)(dst)
			e := t.find(b.peek())
			b.pos += int(e & 31)
			d[0] = f[e>>5&7] * gain
			d[1] = f[e>>8&7] * gain
			d[2] = f[e>>11&7] * gain
			d[3] = f[e>>14&7] * gain
		}
	case book < bookEscape:
		f := &tables.power
		for ; len(dst) >= 4; dst = dst[4:] {
			d := (*[4]float32)(dst)
			v := b.peek()
			e := t.find(v)
			g := t.find(v << (e & 31))
			b.pos += int(e&31 + g&31)
			d[0] = f[e>>5&63] * gain
			d[1] = f[e>>11&63] * gain
			d[2] = f[g>>5&63] * gain
			d[3] = f[g>>11&63] * gain
		}
	default:
		f := &tables.power
		for ; len(dst) >= 2; dst = dst[2:] {
			d := (*[2]float32)(dst)
			e := t.find(b.peek())
			b.pos += int(e & 31)
			i, j := e>>5&63, e>>11&63
			d[0] = f[i] * gain
			d[1] = f[j] * gain
			// An index of 16 or 48 is a value of 16.
			if (i-16)&31 == 0 {
				v, err := b.escape()
				if err != nil {
					return err
				}
				if i == 16 {
					v = -v
				}
				d[0] = v * gain
			}
			if (j-16)&31 == 0 {
				v, err := b.escape()
				if err != nil {
					return err
				}
				if j == 16 {
					v = -v
				}
				d[1] = v * gain
			}
		}
	}
	if b.pos > b.end {
		return errDamaged
	}
	return nil
}

// escape reads a value of 16 or more, and returns its power.
func (b *bits) escape() (float32, error) {
	n := uint(4)
	for b.read(1) != 0 {
		if n++; n > 12 {
			return 0, errDamaged
		}
	}
	return tables.large[1<<n+b.read(n)], nil
}
