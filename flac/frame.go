package flac

import (
	"fmt"

	"github.com/notnil/audio"
)

const maxBlock = 65535

// frameHeader is what a frame says about itself.
type frameHeader struct {
	variable bool   // number counts samples, not frames
	number   uint64 // of the frame or its first sample
	block    int    // samples per channel
	rate     int
	channels int
	mode     byte // how the channels depend on each other
	bits     int
	size     int // of the header in bytes
}

// Values of mode.
const (
	independent = iota
	leftSide
	rightSide
	midSide
)

// maxHeader is the largest size of a frame header.
const maxHeader = 16

var sampleRates = [12]int{0, 88200, 176400, 192000, 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000}

var sampleSizes = [8]int{0, 8, 12, -1, 16, 20, 24, 32}

// parseHeader reads a frame header at the start of b. Values that the header
// leaves to the stream come from info.
func parseHeader(b []byte, info *StreamInfo) (h frameHeader, ok bool) {
	if len(b) < 6 || b[0] != 0xff || b[1]&0xfe != 0xf8 || b[3]&1 != 0 {
		return h, false
	}
	h.variable = b[1]&1 != 0

	// The number is in an extended form of UTF-8.
	p := 5
	switch c := b[4]; {
	case c < 0x80:
		h.number = uint64(c)
	case c < 0xc0 || c == 0xff:
		return h, false
	default:
		more := 1
		for c<<more&0x40 != 0 {
			more++
		}
		if len(b) < 5+more {
			return h, false
		}
		h.number = uint64(c & (0x3f >> more))
		for range more {
			if b[p]&0xc0 != 0x80 {
				return h, false
			}
			h.number = h.number<<6 | uint64(b[p]&0x3f)
			p++
		}
	}
	if len(b) < p+5 {
		b = append(b[:len(b):len(b)], 0, 0, 0, 0, 0)[:p+5]
	}

	switch c := b[2] >> 4; {
	case c == 0:
		return h, false
	case c == 1:
		h.block = 192
	case c <= 5:
		h.block = 576 << (c - 2)
	case c == 6:
		h.block = int(b[p]) + 1
		p++
	case c == 7:
		h.block = int(b[p])<<8 + int(b[p+1]) + 1
		p += 2
	default:
		h.block = 256 << (c - 8)
	}
	if h.block > maxBlock {
		return h, false
	}

	switch c := b[2] & 15; {
	case c == 0:
		h.rate = info.SampleRate
	case c < 12:
		h.rate = sampleRates[c]
	case c == 12:
		h.rate = int(b[p]) * 1000
		p++
	case c == 13:
		h.rate = int(b[p])<<8 + int(b[p+1])
		p += 2
	case c == 14:
		h.rate = 10 * (int(b[p])<<8 + int(b[p+1]))
		p += 2
	default:
		return h, false
	}

	switch c := b[3] >> 4; {
	case c < 8:
		h.channels = int(c) + 1
	case c <= 10:
		h.channels, h.mode = 2, c-7
	default:
		return h, false
	}
	h.bits = sampleSizes[b[3]>>1&7]
	if h.bits == 0 {
		h.bits = info.Bits
	}
	if h.bits <= 0 || h.rate <= 0 || crc8(b[:p]) != b[p] {
		return h, false
	}
	h.size = p + 1
	return h, true
}

func (h *frameHeader) format(info *StreamInfo) audio.Format {
	f := audio.Format{SampleRate: h.rate, Channels: h.channels, Bits: h.bits}
	if h.channels == info.Channels {
		f.Layout = info.Layout
	}
	return f
}

// largest returns the most bytes that a sensible frame takes: that of samples
// without compression, and some more.
func (h *frameHeader) largest() int {
	return (h.block*h.channels*(h.bits+1)+7)/8 + 1024
}

func frameError(format string, args ...any) error {
	return &audio.FormatError{Format: "flac", Reason: fmt.Sprintf(format, args...)}
}

// scratch is the memory that decoding needs besides its output.
type scratch struct {
	pred [2]predictor
	wide [2][]int64
}

// predictor is a linear predictor and the channel that it is for.
type predictor struct {
	out   []int32 // the first samples and then the differences
	order int
	shift uint
	coefs [32]int32 // the first one is for the latest sample
	extra uint      // how far to shift the samples in the end

	//lint:ignore U1000 only the vector code needs it
	lags [32][8]int32
}

// decodeFrame decodes the frame at the start of data, which may have more behind
// it. It returns the size of the frame without its check sum.
func decodeFrame(out *audio.Buffer, h *frameHeader, data []byte, s *scratch) (int, error) {
	b := bitReader{data: data, pos: h.size}
	wide := h.bits == 32 && h.mode != independent
	if wide {
		for c := range s.wide {
			if cap(s.wide[c]) < h.block {
				s.wide[c] = make([]int64, h.block)
			}
			s.wide[c] = s.wide[c][:h.block]
		}
	}
	waiting := 0 // predictors in use
	for c := range h.channels {
		size := h.bits
		if c == 1 && h.mode != independent && h.mode != rightSide || c == 0 && h.mode == rightSide {
			size++ // a difference of two samples
		}
		var err error
		if wide {
			err = decodeWide(s.wide[c], out.Int[c], &b, uint(size), &s.pred[0])
		} else {
			p := &s.pred[waiting]
			err = decodeSubframe(out.Int[c], &b, uint(size), p)
			if p.order > 0 {
				waiting++
			}
			if waiting == 2 || waiting == 1 && c == h.channels-1 {
				finish(s.pred[:waiting])
				waiting = 0
			}
		}
		if err != nil {
			return 0, err
		}
		if b.over || b.offset() > 8*len(data) {
			return 0, frameError("a frame is cut short")
		}
	}
	if waiting > 0 {
		finish(s.pred[:waiting])
	}
	switch {
	case wide:
		joinWide(out.Int[0], out.Int[1], s.wide[0], s.wide[1], h.mode)
	case h.mode != independent:
		join(out.Int[0], out.Int[1], h.mode)
	}
	return (b.offset() + 7) / 8, nil
}

// Kinds of subframes.
const (
	kindConstant = 0
	kindVerbatim = 1
	kindFixed    = 8
	kindLPC      = 32
)

// subframeHeader returns the kind of prediction, its order, and the number of
// lower bits that are zero in all samples.
func subframeHeader(b *bitReader) (kind, order int, wasted uint, err error) {
	v := int(b.bits(8))
	if v&1 != 0 {
		wasted = b.unary() + 1
	}
	switch t := v >> 1; {
	case t <= 1:
		return t, 0, wasted, nil
	case t >= kindFixed && t <= kindFixed+4:
		return kindFixed, t - kindFixed, wasted, nil
	case t >= kindLPC && t < 64:
		return kindLPC, t - kindLPC + 1, wasted, nil
	default:
		return 0, 0, 0, frameError("bad type %d of a subframe", t)
	}
}

// finish undoes the prediction of the channels that wait for it.
func finish(p []predictor) {
	if len(p) == 2 {
		restore(&p[0], &p[1])
	} else {
		restore(&p[0], nil)
	}
	for i := range p {
		if n := p[i].extra; n > 0 {
			for j := range p[i].out {
				p[i].out[j] <<= n & 31
			}
		}
	}
}

// decodeSubframe decodes a channel. If the prediction has yet to be undone, it
// sets the order of p, and otherwise that is zero.
func decodeSubframe(out []int32, b *bitReader, size uint, p *predictor) error {
	p.order = 0
	kind, order, wasted, err := subframeHeader(b)
	if err != nil {
		return err
	}
	if wasted >= size {
		return frameError("%d of %d bits are unused", wasted, size)
	}
	size -= wasted
	switch kind {
	case kindConstant:
		v := int32(b.signed(size)) << wasted
		for i := range out {
			out[i] = v
		}
		return nil
	case kindVerbatim:
		for i := range out {
			out[i] = int32(b.signed(size)) << wasted
		}
		return nil
	}
	if order > len(out) {
		return frameError("a predictor of order %d for %d samples", order, len(out))
	}
	for i := range order {
		out[i] = int32(b.signed(size))
	}
	if kind == kindLPC {
		if err := p.read(b, order); err != nil {
			return err
		}
	}
	if err := residual(out, b, order); err != nil {
		return err
	}
	if kind == kindLPC {
		p.out, p.order, p.extra = out, order, wasted
		return nil
	}
	restoreFixed(out, order)
	if wasted > 0 {
		for i := range out {
			out[i] <<= wasted & 31
		}
	}
	return nil
}

// read reads the coefficients.
func (p *predictor) read(b *bitReader, order int) error {
	precision := uint(b.bits(4)) + 1
	if precision == 16 {
		return frameError("bad precision of a predictor")
	}
	shift := b.signed(5)
	if shift < 0 {
		return frameError("negative shift of a predictor")
	}
	p.shift = uint(shift)
	for i := range p.coefs[:order] {
		p.coefs[i] = int32(b.signed(precision))
	}
	return nil
}

// residual reads the differences from the prediction of all samples behind the
// first ones.
func residual(out []int32, b *bitReader, order int) error {
	method := b.bits(2)
	if method > 1 {
		return frameError("bad type of a residual")
	}
	size := uint(4 + method) // of the parameters
	escape := uint(1)<<size - 1
	partitions := 1 << b.bits(4)
	n := len(out) / partitions
	if n*partitions != len(out) || n < order {
		return frameError("%d partitions of %d samples", partitions, len(out))
	}
	lo := order
	for hi := n; hi <= len(out); hi += n {
		k := uint(b.bits(size))
		if k == escape {
			raw := uint(b.bits(5))
			if raw == 0 {
				clear(out[lo:hi])
			} else {
				for i := lo; i < hi; i++ {
					out[i] = int32(b.signed(raw))
				}
			}
		} else {
			b.rice(out[lo:hi], k)
		}
		if b.over || b.pos > len(b.data)+8 {
			return frameError("a frame is cut short")
		}
		lo = hi
	}
	return nil
}

func restoreFixed(out []int32, order int) {
	if len(out) <= order {
		return
	}
	// Each variable holds a difference of the samples before.
	switch order {
	case 1:
		a := out[0]
		for i, v := range out[1:] {
			a += v
			out[i+1] = a
		}
	case 2:
		a := out[1]
		b := a - out[0]
		for i, v := range out[2:] {
			b += v
			a += b
			out[i+2] = a
		}
	case 3:
		a := out[2]
		b := a - out[1]
		c := b - (out[1] - out[0])
		for i, v := range out[3:] {
			c += v
			b += c
			a += b
			out[i+3] = a
		}
	case 4:
		a := out[3]
		b := a - out[2]
		c := b - (out[2] - out[1])
		d := c - (out[2] - out[1] - (out[1] - out[0]))
		for i, v := range out[4:] {
			d += v
			c += d
			b += c
			a += b
			out[i+4] = a
		}
	}
}

func restoreGo(a, b *predictor) {
	restoreLPC(a.out, a.coefs[:a.order], a.shift)
	if b != nil {
		restoreLPC(b.out, b.coefs[:b.order], b.shift)
	}
}

func restoreLPC(out, coefs []int32, shift uint) {
	order := len(coefs)
	for i := order; i < len(out); i++ {
		past := out[i-order : i]
		var sum int64
		for j, c := range coefs {
			sum += int64(c) * int64(past[order-1-j])
		}
		out[i] += int32(sum >> (shift & 63))
	}
}

func joinGo(a, b []int32, mode byte) {
	b = b[:len(a)]
	switch mode {
	case leftSide:
		for i, l := range a {
			b[i] = l - b[i]
		}
	case rightSide:
		for i, r := range b {
			a[i] += r
		}
	case midSide:
		for i, m := range a {
			s := b[i]
			m = m<<1 | s&1
			a[i], b[i] = (m+s)>>1, (m-s)>>1
		}
	}
}

// decodeWide is decodeSubframe for the channels of 32 bit audio whose
// difference takes 33 bits. It needs tmp for the residual.
func decodeWide(out []int64, tmp []int32, b *bitReader, size uint, p *predictor) error {
	kind, order, wasted, err := subframeHeader(b)
	if err != nil {
		return err
	}
	if wasted >= size {
		return frameError("%d of %d bits are unused", wasted, size)
	}
	size -= wasted
	switch kind {
	case kindConstant:
		v := b.signed(size) << wasted
		for i := range out {
			out[i] = v
		}
		return nil
	case kindVerbatim:
		for i := range out {
			out[i] = b.signed(size) << wasted
		}
		return nil
	}
	if order > len(out) {
		return frameError("a predictor of order %d for %d samples", order, len(out))
	}
	for i := range order {
		out[i] = b.signed(size)
	}
	coefs, shift := fixedCoefs[order%5][:min(order, 4)], uint(0)
	if kind == kindLPC {
		if err := p.read(b, order); err != nil {
			return err
		}
		coefs, shift = p.coefs[:order], p.shift
	}
	if err := residual(tmp, b, order); err != nil {
		return err
	}
	for i := order; i < len(out); i++ {
		var sum int64
		for j, c := range coefs {
			sum += int64(c) * out[i-1-j]
		}
		out[i] = int64(tmp[i]) + sum>>(shift&63)
	}
	if wasted > 0 {
		for i := range out {
			out[i] <<= wasted & 63
		}
	}
	return nil
}

// fixedCoefs are the fixed predictors in the form of the others.
var fixedCoefs = [5][4]int32{{}, {1}, {2, -1}, {3, -3, 1}, {4, -6, 4, -1}}

func joinWide(l, r []int32, a, b []int64, mode byte) {
	for i := range l {
		x, y := a[i], b[i]
		switch mode {
		case leftSide:
			y = x - y
		case rightSide:
			x += y
		case midSide:
			m := x<<1 | y&1
			x, y = (m+y)>>1, (m-y)>>1
		}
		l[i], r[i] = int32(x), int32(y)
	}
}
