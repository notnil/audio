package flac

import (
	"encoding/binary"
	"slices"
)

// bitWriter collects bits, the first ones in the upper end of a byte.
type bitWriter struct {
	b   []byte
	acc uint64 // the bits that do not fill a byte yet, from the top
	n   uint   // how many, less than 8 between calls
}

func (w *bitWriter) reset() { w.b, w.acc, w.n = w.b[:0], 0, 0 }

// put adds the lower n bits of v, up to 56. The others must be zero.
func (w *bitWriter) put(v uint64, n uint) {
	w.acc |= v << (64 - w.n - n)
	w.n += n
	w.b = binary.BigEndian.AppendUint64(w.b, w.acc)
	w.b = w.b[:len(w.b)-8+int(w.n>>3)]
	w.acc <<= w.n &^ 7
	w.n &= 7
}

func (w *bitWriter) flush() {
	if w.n > 0 {
		w.b = append(w.b, byte(w.acc>>56))
		w.acc, w.n = 0, 0
	}
}

func (w *bitWriter) zeros(n uint) {
	for ; n > 32; n -= 32 {
		w.put(0, 32)
	}
	w.put(0, n)
}

// rice adds numbers in Rice codes.
func (w *bitWriter) rice(res []int32, k uint) {
	k &= 31
	b, acc, n := w.b, w.acc, w.n
	for len(res) > 0 {
		// Make room for as many codes as fit however long they are, up to a
		// limit.
		const most = 57
		b = slices.Grow(b, 8*len(res)+8)
		out := b[:cap(b)]
		pos := len(b)
		count, more, a, m := riceCodes(out[pos:], res, k, acc, n)
		res, pos, acc, n = res[count:], pos+more, a, m
		long := -1
		for i, v := range res {
			u := uint64(fold(v))
			size := uint(u>>k) + k + 1
			if size > most-1 {
				long = i
				break
			}
			if i == 32 && len(res) >= 128 {
				// The vector code can take over again.
				long = i
				break
			}
			acc |= (u&(1<<k-1) | 1<<k) << ((64 - n - size) & 63)
			n += size
			binary.BigEndian.PutUint64(out[pos:], acc)
			pos += int(n >> 3)
			acc <<= n & 56
			n &= 7
		}
		b = b[:pos]
		if long < 0 {
			break
		}
		u := uint64(fold(res[long]))
		w.b, w.acc, w.n = b, acc, n
		w.zeros(uint(u >> k))
		w.put(u&(1<<k-1)|1<<k, k+1)
		b, acc, n = w.b, w.acc, w.n
		res = res[long+1:]
	}
	w.b, w.acc, w.n = b, acc, n
}
