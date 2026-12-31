package vorbis

import (
	"bytes"
	"math"
	mathbits "math/bits"
	"math/rand"

	"github.com/notnil/audio/internal/ogg"
)

// randomBook writes a codebook with random codes. Kind is that of the vectors.
func randomBook(w *bitWriter, r *rand.Rand, size, entries, kind int, low, step float64, sum bool) {
	lengths := []int{0}
	for len(lengths) < entries {
		i := r.Intn(len(lengths))
		if lengths[i] < 20 {
			lengths[i]++
			lengths = append(lengths, lengths[i])
		}
	}
	w.write(0x564342, 24)
	w.write(uint32(size), 16)
	w.write(uint32(entries), 24)
	w.flag(false)
	w.flag(false)
	for _, n := range lengths {
		w.write(uint32(n-1), 5)
	}
	w.write(uint32(kind), 4)
	if kind == 0 {
		return
	}
	pack := func(v float64) {
		m, e := math.Frexp(math.Abs(v))
		bits := uint32(m*(1<<21)) | uint32(e+788-21)<<21
		if m == 0 {
			bits = 0
		}
		if v < 0 {
			bits |= 1 << 31
		}
		w.write(bits, 32)
	}
	pack(low)
	pack(step)
	w.write(3, 4)
	w.flag(sum)
	n := entries * size
	if kind == 1 {
		n = roots(entries, size)
	}
	for range n {
		w.write(uint32(r.Intn(16)), 4)
	}
}

// randomStream makes a file that uses all that the format has, with packets of noise. Such
// files do not come from any encoder.
func randomStream(seed int64) []byte {
	r := rand.New(rand.NewSource(seed))
	channels := 1 + r.Intn(4)
	sizes := [2]int{6 + r.Intn(4), 9 + r.Intn(3)}
	id := append([]byte("\x01vorbis"), 0, 0, 0, 0, byte(channels), 0x44, 0xac, 0, 0)
	id = append(id, make([]byte, 12)...)
	id = append(id, byte(sizes[0]|sizes[1]<<4), 1)

	w := &bitWriter{}
	w.write(9, 8)
	classes := 2 + r.Intn(2)
	randomBook(w, r, classes, []int{9, 27}[classes-2], 0, 0, 0, false)
	randomBook(w, r, 1, 8+r.Intn(30), 0, 0, 0, false) // for heights
	randomBook(w, r, 1, 4+r.Intn(12), 0, 0, 0, false)
	randomBook(w, r, 2, 40, 1, -7, 1, false) // for lines
	randomBook(w, r, 4, 90, 1, -3, 0.5, false)
	randomBook(w, r, 8, 60, 2, -1, 0.125, false)
	randomBook(w, r, 4, 60, 2, -0.5, 0.125, true)
	randomBook(w, r, 1, 1000, 2, -30, 4, false)
	randomBook(w, r, 1, 27, 1, 0.42, 0.006, false) // for spectral pairs
	randomBook(w, r, 2, 27, 2, 0.42, 0.006, true)
	w.write(0, 6) // times
	w.write(0, 16)

	w.write(2, 6) // floors
	w.write(0, 16)
	w.write(uint32(4+r.Intn(3)), 8)
	w.write(44100, 16)
	w.write(uint32(100+r.Intn(200)), 16)
	w.write(6, 6)
	w.write(3, 8)
	w.write(1, 4)
	w.write(8, 8)
	w.write(9, 8)
	for range 2 {
		w.write(1, 16)
		parts := 2 + r.Intn(5)
		w.write(uint32(parts), 5)
		list := make([]int, parts)
		for i := range list {
			if list[i] = r.Intn(3); i == 0 {
				list[i] = 2
			}
			w.write(uint32(list[i]), 4)
		}
		var size [3]int
		for i := range size {
			size[i] = 1 + r.Intn(4)
			w.write(uint32(size[i]-1), 3)
			w.write(uint32(i), 2)
			if i > 0 {
				w.write(2, 8)
			}
			for range 1 << i {
				w.write(uint32(r.Intn(4)&^1+r.Intn(2)), 8) // 0 is for none
			}
		}
		w.write(uint32(r.Intn(4)), 2)
		width := sizes[1] - 1 - r.Intn(2)
		w.write(uint32(width), 4)
		places := r.Perm(1<<width - 1)
		for _, k := range list {
			for range size[k] {
				w.write(uint32(places[0]+1), width)
				places = places[1:]
			}
		}
	}

	w.write(2, 6) // residues
	for kind := range 3 {
		w.write(uint32(kind), 16)
		unit := 8
		if kind == 2 {
			unit = 24 // libvorbis has other results if this is not a multiple of the channels
		}
		w.write(uint32(r.Intn(3)*unit), 24)
		w.write(uint32(200+r.Intn(1000)), 24)
		w.write(uint32((1+r.Intn(4))*unit-1), 24)
		w.write(2, 6)
		w.write(0, 8)
		var used [3]int
		for i := range used {
			used[i] = r.Intn(8)
			w.write(uint32(used[i]), 3)
			w.flag(i == 2)
			if i == 2 {
				w.write(1, 5)
				used[i] |= 8
			}
		}
		for _, u := range used {
			for ; u > 0; u &= u - 1 {
				w.write(uint32(3+r.Intn(5)), 8)
			}
		}
	}

	w.write(2, 6) // mappings
	for i := range 3 {
		w.write(0, 16)
		parts := 1 + i%2
		w.flag(parts > 1)
		if parts > 1 {
			w.write(1, 4)
		}
		w.flag(channels > 1)
		if channels > 1 {
			width := mathbits.Len(uint(channels - 1))
			w.write(uint32(channels-2), 8)
			for k := range channels - 1 {
				w.write(uint32(k), width)
				w.write(uint32(k+1), width)
			}
		}
		w.write(0, 2)
		if parts > 1 {
			for range channels {
				w.write(uint32(r.Intn(2)), 4)
			}
		}
		for k := range parts {
			w.write(0, 8)
			w.write(uint32((i+k)%3), 8)
			w.write(uint32(r.Intn(3)), 8)
		}
	}
	w.write(5, 6) // modes
	for i := range 6 {
		w.write(uint32(i&1), 1)
		w.write(0, 32)
		w.write(uint32(i/2), 8)
	}
	w.flag(true)
	setup := append([]byte("\x05vorbis"), w.bytes()...)

	var file bytes.Buffer
	o := ogg.NewWriter(&file, 1)
	o.Packet(id, 0)
	o.Flush(false)
	o.Packet([]byte("\x03vorbis\x00\x00\x00\x00\x00\x00\x00\x00\x01"), 0)
	o.Packet(setup, 0)
	o.Flush(false)
	const packets = 40
	modes := make([]int, packets)
	for i := range modes {
		modes[i] = r.Intn(6)
	}
	end := int64(0)
	for i, m := range modes {
		w := &bitWriter{}
		w.write(0, 1)
		w.write(uint32(m), 3)
		if m&1 != 0 {
			w.write(uint32(modes[max(i-1, 0)]&1), 1)
			w.write(uint32(modes[min(i+1, packets-1)]&1), 1)
		}
		for range r.Intn(1500) {
			w.write(uint32(r.Intn(256)), 8)
		}
		if i > 0 {
			end += int64(1<<sizes[m&1]+1<<sizes[modes[i-1]&1]) / 4
		}
		o.Packet(w.bytes(), end)
		if i%5 == 4 {
			o.Flush(false)
		}
	}
	o.Flush(true)
	return file.Bytes()
}

// randomPowers is for TestRandom.
var randomPowers = [][]float64{
	{25.4641, 25.9171, 33.6186},
	{41.116, 48.681},
	{76.8393, 59.7138, 73.1443},
	{41.5668},
	{70.8651, 8.90479},
	{9.94248, 14.7414, 11.0922},
	{80.0546},
	{24.9989, 38.1397, 35.6362},
	{34.6961},
	{71.9428, 68.8894},
	{16.7062, 25.1656, 12.7962},
	{60.4572},
	{12.8936, 17.6188},
	{21.675},
	{5.49093, 4.89026},
	{34.597, 30.8081, 43.9186, 33.2434},
}
