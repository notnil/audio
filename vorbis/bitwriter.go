package vorbis

// bitWriter writes numbers with their lowest bit first.
type bitWriter struct {
	b   []byte
	acc uint64
	n   int // bits in acc, less than 32
}

func (w *bitWriter) reset() { w.b, w.acc, w.n = w.b[:0], 0, 0 }

// write adds the lowest n bits of v, which has no others. N is at most 32.
func (w *bitWriter) write(v uint32, n int) {
	w.acc |= uint64(v) << w.n
	w.n += n
	if w.n >= 32 {
		a := uint32(w.acc)
		w.b = append(w.b, byte(a), byte(a>>8), byte(a>>16), byte(a>>24))
		w.acc >>= 32
		w.n -= 32
	}
}

func (w *bitWriter) flag(v bool) {
	if v {
		w.write(1, 1)
	} else {
		w.write(0, 1)
	}
}

// size returns the number of bits.
func (w *bitWriter) size() int { return 8*len(w.b) + w.n }

// bytes ends the packet.
func (w *bitWriter) bytes() []byte {
	for ; w.n > 0; w.n -= 8 {
		w.b = append(w.b, byte(w.acc))
		w.acc >>= 8
	}
	w.n, w.acc = 0, 0
	return w.b
}
