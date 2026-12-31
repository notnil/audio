package mp3

import (
	"encoding/binary"
	"math"
)

type bitWriter struct {
	buf []byte
	acc uint64
	n   uint // bits in acc, fewer than 32
}

func (w *bitWriter) reset() { w.buf, w.acc, w.n = w.buf[:0], 0, 0 }

// put adds up to 32 bits.
func (w *bitWriter) put(v uint32, n uint) {
	w.acc = w.acc<<(n&63) | uint64(v)
	w.n += n
	if w.n >= 32 {
		w.n -= 32
		w.buf = binary.BigEndian.AppendUint32(w.buf, uint32(w.acc>>(w.n&63)))
	}
}

func (w *bitWriter) bits() int { return 8*len(w.buf) + int(w.n) }

// finish fills up the last byte.
func (w *bitWriter) finish() {
	for w.n > 0 {
		w.put(0, -w.n&7)
		if w.n > 0 {
			w.n -= 8
			w.buf = append(w.buf, byte(w.acc>>(w.n&63)))
		}
	}
}

// write adds the scale factors and numbers of a granule.
func (r *result) write(w *bitWriter, l *lineup, h *header) {
	g := &r.granule
	windows := 1
	if g.block == blockShort {
		windows = 3
	}
	for i, p := range partsOf(h.version, windows == 3, g.boost) {
		if g.size[i] > 0 {
			for _, f := range r.factor[windows*p.from : windows*p.to] {
				w.put(uint32(f), uint(g.size[i]))
			}
		}
	}
	t := encodeCodes()
	starts := g.layout.starts
	at := func(i int) int { return min(2*g.big, int(starts[min(i, len(starts)-1)])) }
	borders := [4]int{0, at(g.regions[0]), at(g.regions[0] + g.regions[1]), 2 * g.big}
	for i, table := range g.tables {
		if table > 0 {
			writePairs(w, t, table, r.q[borders[i]:borders[i+1]], l.x[borders[i]:borders[i+1]])
		}
	}
	for i := 2 * g.big; i < g.end; i += 4 {
		var v, signs uint32
		n := uint(0)
		for j := i; j < i+4; j++ {
			v <<= 1
			if j < lines && r.q[j] != 0 {
				v |= 1
				signs <<= 1
				n++
				if l.x[j] < 0 {
					signs |= 1
				}
			}
		}
		code, size := uint32(quadCodes[v]>>3), uint(quadCodes[v]&7)
		if g.quads == 1 {
			code, size = 15-v, 4
		}
		w.put(code<<n|signs, size+n)
	}
}

func writePairs(w *bitWriter, t *encodeTables, table int, q []int32, x []float32) {
	lane, extra := 0, uint(0)
	switch {
	case table >= 24:
		lane, extra = 14, uint(escapeBits[table-16])
	case table >= 16:
		lane, extra = 13, uint(escapeBits[table-16])
	default:
		for int(laneTables[lane]) != table {
			lane++
		}
	}
	codes := &t.codes[lane]
	for i := 0; i+1 < len(q); i += 2 {
		a, b := min(q[i], 15), min(q[i+1], 15)
		c := codes[(a*16+b)&255]
		if extra == 0 || max(a, b) < 15 {
			// The signs of those that are not zero come behind the code.
			n0, n1 := uint(uint32(-a)>>31), uint(uint32(-b)>>31)
			s0, s1 := math.Float32bits(x[i])>>31, math.Float32bits(x[i+1])>>31
			w.put((c.code<<n0|s0&uint32(n0))<<n1|s1&uint32(n1), uint(c.size)+n0+n1)
			continue
		}
		w.put(c.code, uint(c.size))
		for k, v := range [2]int32{a, b} {
			if v == 0 {
				continue
			}
			sign := uint32(0)
			if x[i+k] < 0 {
				sign = 1
			}
			if v == 15 && extra > 0 {
				w.put(uint32(q[i+k]-15)<<1|sign, extra+1)
			} else {
				w.put(sign, 1)
			}
		}
	}
}

// compressed returns the number for the sizes of the scale factors.
func (g *granule) compressed(version int) uint32 {
	s := &g.size
	switch {
	case version == 0:
		for i, v := range &factorSizes1 {
			if int(v[0]) == s[0] && int(v[1]) == s[1] {
				return uint32(i)
			}
		}
	case g.boost:
		return uint32(500 + s[0]*3 + s[1])
	}
	return uint32((s[0]*5+s[1])<<4 | s[2]<<2 | s[3])
}

// head returns the header and the side information of a frame.
func (e *Encoder) head(f *encFrame, bitrate int, padding bool, back int) []byte {
	h := e.header
	h.extension = 0
	if f.middle {
		h.extension = 2
	}
	var w bitWriter
	w.buf = make([]byte, 0, 40)
	w.buf = h.append(w.buf, bitrate, padding)
	flag := func(v bool) {
		if v {
			w.put(1, 1)
		} else {
			w.put(0, 1)
		}
	}
	if h.version == 0 {
		w.put(uint32(back), 9)
		w.put(0, uint(7-2*h.channels))
		for c := range h.channels {
			w.put(uint32(f.share[c]), 4)
		}
	} else {
		w.put(uint32(back), 8)
		w.put(0, uint(h.channels))
	}
	for i := range h.granules() {
		for c := range h.channels {
			g := &f.results[i][c].granule
			w.put(uint32(g.bits), 12)
			w.put(uint32(g.big), 9)
			w.put(uint32(g.gain), 8)
			if h.version == 0 {
				w.put(g.compressed(0), 4)
			} else {
				w.put(g.compressed(h.version), 9)
			}
			if g.block != blockLong {
				w.put(1, 1)
				w.put(uint32(g.block), 2)
				w.put(0, 1)
				w.put(uint32(g.tables[0]), 5)
				w.put(uint32(g.tables[1]), 5)
				for _, v := range g.lower {
					w.put(uint32(v), 3)
				}
			} else {
				w.put(0, 1)
				for _, v := range g.tables {
					w.put(uint32(v), 5)
				}
				w.put(uint32(g.regions[0]-1), 4)
				w.put(uint32(g.regions[1]-1), 3)
			}
			if h.version == 0 {
				flag(g.boost)
			}
			flag(g.coarse)
			w.put(uint32(g.quads), 1)
		}
	}
	w.finish()
	return w.buf
}

// append adds the four bytes of a header.
func (h *header) append(b []byte, bitrate int, padding bool) []byte {
	mode := 3
	if h.channels == 2 {
		mode = 0
		if h.joint {
			mode = 1
		}
	}
	pad := 0
	if padding {
		pad = 1
	}
	return append(b, 0xff, 0xe0|[3]byte{3, 2, 0}[h.version]<<3|byte(4-h.layer)<<1|1,
		byte(bitrate<<4|h.rate<<2|pad<<1), byte(mode<<6|h.extension<<4|4))
}

// sizeAt returns the size of a frame for a bitrate, without padding.
func (h *header) sizeAt(bitrate int) int {
	return h.samples() / 8 * 1000 * int(bitrates[min(h.version, 1)][2][bitrate]) / h.sampleRate()
}

// pack puts a frame and its main data into the output. The frames that are large enough for what
// comes have no effect on the sound, so the smallest one is taken.
func (e *Encoder) pack(f *encFrame) {
	h := &e.header
	fixed := headerSize + h.sideSize()
	back := min(e.saved, e.maxBack())
	bitrate, padding := e.least, false
	if e.constant {
		// The bytes that rounding down leaves out come back as padding.
		total := h.samples() / 8 * 1000 * int(bitrates[min(h.version, 1)][2][bitrate])
		e.remainder += total % h.sampleRate()
		if e.remainder >= h.sampleRate() {
			e.remainder -= h.sampleRate()
			padding = true
		}
	}
	size := func() int {
		n := h.sizeAt(bitrate) - fixed
		if padding {
			n++
		}
		return n
	}
	for len(f.data.buf) > back+size() || f.tooLarge(h) {
		if bitrate < e.most && !f.tooLarge(h) {
			bitrate++
			continue
		}
		// This is rare.
		f.weight *= 0.7
		f.size *= 0.9
		e.write(f, &e.works[0].searcher)
	}
	head := e.head(f, bitrate, padding, back)
	// Only the last bytes are free that the next frames can reach.
	drop := e.saved - back
	for drop > 0 {
		n := min(drop, e.gaps[0].to-e.gaps[0].from)
		e.gaps[0].from += n
		drop -= n
		if e.gaps[0].from == e.gaps[0].to {
			e.gaps = e.gaps[1:]
		}
	}
	at := len(e.out)
	e.out = append(e.out, head...)
	n := size()
	e.out = append(e.out, make([]byte, n)...)
	e.gaps = append(e.gaps, gap{at + len(head), len(e.out)})
	e.ends = append(e.ends, len(e.out))
	e.saved = back + n - len(f.data.buf)
	for data := f.data.buf; len(data) > 0; {
		g := &e.gaps[0]
		m := copy(e.out[g.from:g.to], data)
		data = data[m:]
		if g.from += m; g.from == g.to {
			e.gaps = e.gaps[1:]
		}
	}
}

// tooLarge reports if the size of a granule does not fit its field.
func (f *encFrame) tooLarge(h *header) bool {
	for i := range h.granules() {
		for c := range h.channels {
			if f.results[i][c].granule.bits > 4095 {
				return true
			}
		}
	}
	return false
}

// take returns the frames that are complete.
func (e *Encoder) take() (list [][]byte) {
	limit := len(e.out)
	if len(e.gaps) > 0 {
		limit = e.gaps[0].from
	}
	n, at := 0, 0
	for n < len(e.ends) && e.ends[n] <= limit {
		list = append(list, e.out[at:e.ends[n]:e.ends[n]])
		at = e.ends[n]
		n++
	}
	if n == 0 {
		return nil
	}
	// The frames keep the old memory.
	e.out = append(make([]byte, 0, len(e.out)-at+4096), e.out[at:]...)
	e.ends = append(e.ends[:0], e.ends[n:]...)
	for i := range e.ends {
		e.ends[i] -= at
	}
	gaps := make([]gap, len(e.gaps))
	for i, g := range e.gaps {
		gaps[i] = gap{g.from - at, g.to - at}
	}
	e.gaps = gaps
	return list
}
