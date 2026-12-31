package vorbis

import (
	mathbits "math/bits"
	"slices"
)

// book is a codebook for the encoder. The values of its vectors are the integers from -most to
// most, times step, or if most is 0, it is for numbers from 0 on.
type book struct {
	size    int
	most    int
	step    int
	lengths []uint8 // 0 for what never happens
	codes   []uint32
	counts  []float64 // of the entries, for the training
}

// newBook makes the codes, whose first bit is the lowest one.
func newBook(size, most, step int, lengths []uint8) *book {
	b := &book{size: size, most: most, step: step, lengths: lengths}
	list, err := codes(lengths)
	if err != nil {
		panic(err)
	}
	b.codes = list
	for i, c := range list {
		b.codes[i] = mathbits.Reverse32(c)
	}
	return b
}

func (b *book) write(w *bitWriter) {
	w.write(0x564342, 24)
	w.write(uint32(b.size), 16)
	w.write(uint32(len(b.lengths)), 24)
	w.flag(false)
	sparse := slices.Contains(b.lengths, 0)
	w.flag(sparse)
	for _, n := range b.lengths {
		if sparse {
			w.flag(n > 0)
		}
		if n > 0 {
			w.write(uint32(n-1), 5)
		}
	}
	if b.most == 0 {
		w.write(0, 4)
		return
	}
	w.write(1, 4)
	w.write(pack(-b.most*b.step), 32)
	w.write(pack(b.step), 32)
	n := 2*b.most + 1
	width := mathbits.Len(uint(n - 1))
	w.write(uint32(width-1), 4)
	w.flag(false)
	for i := range n {
		w.write(uint32(i), width)
	}
}

// pack is the opposite of unpack for whole numbers.
func pack(v int) uint32 {
	x := uint32(788) << 21
	if v < 0 {
		v = -v
		x |= 1 << 31
	}
	return x | uint32(v)
}

func (b *book) put(w *bitWriter, i int) {
	w.write(b.codes[i], int(b.lengths[i]))
	if b.counts != nil {
		b.counts[i]++
	}
}

// stage is one of the codebooks that add up to the lines of a class.
type stage struct{ size, most, step int }

// classSpecs are the ways to store a part of a spectrum. Some have the same range, for
// loud and quiet parts.
var classSpecs = [][]stage{
	{},
	{{4, 1, 1}},
	{{4, 1, 1}},
	{{4, 2, 1}},
	{{4, 2, 1}},
	{{2, 4, 1}},
	{{2, 4, 1}},
	{{2, 7, 1}},
	{{2, 12, 1}},
	{{2, 7, 9}, {2, 4, 1}},
	{{2, 7, 135}, {2, 7, 9}, {2, 4, 1}},
}

// reach is the largest value of a class.
func reach(c int) int {
	n := 0
	for _, s := range classSpecs[c] {
		n += s.most * s.step
	}
	return n
}
