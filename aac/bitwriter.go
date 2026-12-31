package aac

import (
	"encoding/binary"
	"math"

	"github.com/notnil/audio/internal/quant"
)

type bitWriter struct {
	buf []byte
	acc uint64
	n   uint // bits in acc, fewer than 32
}

func (w *bitWriter) put(v uint32, n uint) {
	w.acc = w.acc<<n | uint64(v)
	w.n += n
	if w.n >= 32 {
		w.n -= 32
		w.buf = binary.BigEndian.AppendUint32(w.buf, uint32(w.acc>>w.n))
	}
}

func (w *bitWriter) flag(b bool) {
	if b {
		w.put(1, 1)
	} else {
		w.put(0, 1)
	}
}

// finish pads the last byte with zeros.
func (w *bitWriter) finish() []byte {
	w.put(0, -w.n&7)
	for w.n > 0 {
		w.n -= 8
		w.buf = append(w.buf, byte(w.acc>>w.n))
	}
	return w.buf
}

func (w *bitWriter) info(in *info) {
	w.put(0, 1)
	w.put(uint32(in.sequence), 2)
	w.put(uint32(in.shape), 1)
	if in.sequence != eightShort {
		w.put(uint32(in.bands), 6)
		w.put(0, 1)
		return
	}
	w.put(uint32(in.bands), 4)
	for g := range in.groups {
		for i := range in.size[g] {
			if g > 0 || i > 0 {
				w.flag(i > 0)
			}
		}
	}
}

// channel writes a channel stream with these scale factors.
func (w *bitWriter) channel(l *lines, scales *[120]int16, common bool) {
	var q [1024]int32
	var most [120]int32
	first := -1
	for b := range l.count {
		if scales[b] >= unused {
			continue
		}
		lo, hi := l.start[b], l.start[b+1]
		most[b], _ = quant.Band(q[lo:hi], l.spec[lo:hi], l.power[lo:hi], l.root[lo:hi], &lengths.steps[scales[b]&255])
		if first < 0 {
			first = int(scales[b])
		}
	}
	first = max(first, 0)
	w.put(uint32(first), 8)
	if !common {
		w.info(&l.info)
	}
	var chosen [120]uint8
	w.sections(l, q[:], &most, &chosen, scales)
	last := first
	noise, any := first-90, false
	for b := range l.count {
		if chosen[b] == bookNoise {
			e := l.en[b] / float32(l.size[b/l.bands])
			d := int(math.Round(2*math.Log2(float64(e)+1))) - noise
			if any {
				d = min(max(d, -60), 60)
				c := codesScale[d+60]
				w.put(c>>5, uint(c&31))
			} else {
				d = min(max(d, -256), 255)
				w.put(uint32(d+256), 9)
				any = true
			}
			noise += d
		} else if chosen[b] != 0 {
			c := codesScale[int(scales[b])-last+60]
			w.put(c>>5, uint(c&31))
			last = int(scales[b])
		}
	}
	w.put(0, 1) // no pulses
	w.flag(l.tns.used)
	if t := &l.tns; t.used {
		w.put(1, 2)
		w.put(1, 1) // four bits
		w.put(uint32(len(l.offsets)-1-t.bottom), 6)
		w.put(uint32(t.order), 5)
		w.put(0, 2) // upward, not compressed
		for _, c := range t.codes[:t.order] {
			w.put(uint32(c)&15, 4)
		}
	}
	w.put(0, 1) // no gain control
	for b := range l.count {
		if chosen[b] != 0 && chosen[b] != bookNoise {
			w.values(q[l.start[b]:l.start[b+1]], l.spec[l.start[b]:l.start[b+1]], int(chosen[b]))
		}
	}
}

// sections chooses the codebooks and writes them.
func (w *bitWriter) sections(l *lines, q []int32, most *[120]int32, chosen *[120]uint8, scales *[120]int16) {
	lengthBits, escape := uint(5), 31
	if l.sequence == eightShort {
		lengthBits, escape = 3, 7
	}
	head := int(4 + lengthBits)
	const never = 1 << 20
	for g := range l.groups {
		from := g * l.bands
		var cost [13]int       // the last one is for noise
		var back [51][13]uint8 // the book of the band before
		for i := range cost {
			cost[i] = head
		}
		for i := range l.bands {
			b := from + i
			best := 0
			for k := range cost {
				if cost[k] < cost[best] {
					best = k
				}
			}
			own := bookBits(q[l.start[b]:l.start[b+1]], most[b], scales[b] == replaced)
			change := cost[best] + head
			for k := range cost {
				prev := uint8(k)
				c := cost[k]
				if i > 0 && change < c {
					c, prev = change, uint8(best)
				}
				back[i][k] = prev
				cost[k] = min(c+own[k], never)
			}
		}
		book := 0
		for k := range cost {
			if cost[k] < cost[book] {
				book = k
			}
		}
		for i := l.bands - 1; i >= 0; i-- {
			chosen[from+i] = uint8(book)
			if book == 12 {
				chosen[from+i] = bookNoise
			}
			book = int(back[i][book])
		}
		for i := 0; i < l.bands; {
			n := 1
			for i+n < l.bands && chosen[from+i+n] == chosen[from+i] {
				n++
			}
			w.put(uint32(chosen[from+i]), 4)
			i += n
			for ; n >= escape; n -= escape {
				w.put(uint32(escape), lengthBits)
			}
			w.put(uint32(n), lengthBits)
		}
	}
}

// bookBits returns the bits of a band with each book.
func bookBits(q []int32, most int32, noise bool) (n [13]int) {
	const never = 1 << 20
	n[12] = never
	if noise {
		for i := range n {
			n[i] = never
		}
		n[12] = 0
		return n
	}
	if most == 0 {
		for i := range n[1:12] {
			n[i+1] = never // it would need a scale factor
		}
		return n
	}
	n[0] = never
	for c := range 2 {
		n[2*c+1], n[2*c+2] = never, never
		if int(most) > c+1 {
			continue
		}
		var sum uint32
		for r := q; len(r) >= 4; r = r[4:] {
			sum += lengths.quads[c][uint(r[0])*27+uint(r[1])*9+uint(r[2])*3+uint(r[3])]
		}
		n[2*c+1], n[2*c+2] = int(sum>>16), int(sum&0xffff)
	}
	for c, m := range [3]int32{4, 7, 12} {
		n[2*c+5], n[2*c+6] = never, never
		if most > m {
			continue
		}
		var sum uint32
		for r := q; len(r) >= 2; r = r[2:] {
			sum += lengths.pairs[c][uint(r[0])*17+uint(r[1])]
		}
		n[2*c+5], n[2*c+6] = int(sum>>16), int(sum&0xffff)
	}
	for r := q; len(r) >= 2; r = r[2:] {
		a, b := uint(r[0]), uint(r[1])
		if a > 15 {
			n[11] += escapeBits(a)
		}
		if b > 15 {
			n[11] += escapeBits(b)
		}
		n[11] += int(lengths.pairs[3][min(a, 16)*17+min(b, 16)] >> 16)
	}
	return n
}

func (w *bitWriter) values(q []int32, x []float32, book int) {
	b := &books[book]
	for ; len(q) >= b.dim; q, x = q[b.dim:], x[b.dim:] {
		i, signs, n := 0, uint32(0), uint(0)
		for j, v := range q[:b.dim] {
			v := min(int(v), b.max)
			if b.signed {
				if x[j] < 0 {
					v = -v
				}
				i = i*(2*b.max+1) + v + b.max
				continue
			}
			i = i*(b.max+1) + v
			if v != 0 {
				signs <<= 1
				n++
				if x[j] < 0 {
					signs |= 1
				}
			}
		}
		c := b.codes[i]
		w.put(c>>5, uint(c&31))
		w.put(signs, n)
		if book == bookEscape {
			for _, v := range q[:2] {
				if v := uint32(v); v > 15 {
					e := uint(4)
					for v>>(e+1) != 0 {
						e++
					}
					w.put(1<<(e-3)-2, e-3)
					w.put(v&(1<<e-1), e)
				}
			}
		}
	}
}
