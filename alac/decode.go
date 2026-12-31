package alac

//go:generate go run ./gen

import (
	"encoding/binary"
	"fmt"
	"math/bits"

	"github.com/notnil/audio"
)

// Decoder decodes packets, which do not depend on each other. Use one for each goroutine.
type Decoder struct {
	config Config
	format audio.Format
	out    audio.Buffer
	bits   bitReader
	left   []int32 // the channels of an element, before they are separated
	right  []int32
}

// NewDecoder takes the configuration from a file, as for ParseConfig.
func NewDecoder(config []byte) (*Decoder, error) {
	c, err := ParseConfig(config)
	if err != nil {
		return nil, err
	}
	return newDecoder(c), nil
}

func newDecoder(c *Config) *Decoder {
	return &Decoder{config: *c, format: c.Format(), left: make([]int32, c.PacketSamples), right: make([]int32, c.PacketSamples)}
}

// Config describes the stream.
func (d *Decoder) Config() *Config { return &d.config }

// Format returns the format of the samples.
func (d *Decoder) Format() audio.Format { return d.format }

// Decode decodes a packet. The buffer is valid until the next call.
func (d *Decoder) Decode(packet []byte) (*audio.Buffer, error) {
	if err := d.decode(&d.out, packet); err != nil {
		return nil, err
	}
	return &d.out, nil
}

// Types of elements in a packet.
const (
	elementSingle = iota
	elementPair
	elementCoupling
	elementLow
	elementData
	elementProgram
	elementFill
	elementEnd
)

func (d *Decoder) decode(out *audio.Buffer, packet []byte) error {
	b := &d.bits
	b.reset(packet)
	n := -1
	order := orders[d.config.Channels-1].channels
	for ch := 0; ch < len(order); {
		if b.over() {
			return formatError("a packet ends too early")
		}
		switch kind := b.bits(3); kind {
		case elementSingle, elementLow, elementPair:
			count := 1
			if kind == elementPair {
				count = 2
			}
			if ch+count > len(order) {
				return formatError("a packet has too many channels")
			}
			if err := d.element(out, order[ch:ch+count], &n); err != nil {
				return err
			}
			ch += count
		case elementData:
			b.pos += 4
			align := b.bits(1) != 0
			size := b.bits(8)
			if size == 255 {
				size += b.bits(8)
			}
			if align {
				b.pos = (b.pos + 7) &^ 7
			}
			b.pos += 8 * int(size)
		case elementFill:
			size := b.bits(4)
			if size == 15 {
				size += b.bits(8) - 1
			}
			b.pos += 8 * int(size)
		case elementEnd:
			return formatError("a packet has %d channels instead of %d", ch, len(order))
		default:
			return fmt.Errorf("alac: %w: element %d", audio.ErrUnsupported, kind)
		}
	}
	return nil
}

// channelHeader says how a channel is predicted.
type channelHeader struct {
	twice bool // the residual was predicted too
	shift uint
	rate  uint32
	coefs [31]int32 // that of the oldest sample first
	order int
}

func (h *channelHeader) read(b *bitReader, c *Config) {
	v := b.bits(8)
	h.twice, h.shift = v>>4 != 0, uint(v&15)
	v = b.bits(8)
	h.rate, h.order = uint32(c.rate)*(v>>5)/4, int(v&31)
	for i := h.order - 1; i >= 0; i-- {
		h.coefs[i] = int32(int16(b.bits(16)))
	}
}

// element decodes one or two channels. n is the number of samples, or -1 for the first element.
func (d *Decoder) element(out *audio.Buffer, channels []int, n *int) error {
	b, c := &d.bits, &d.config
	b.pos += 4 // the number of the element
	if b.bits(12) != 0 {
		return formatError("bad header")
	}
	flags := b.bits(4)
	size := c.PacketSamples
	if flags&8 != 0 {
		size = int(b.bits(32))
		if uint(size-1) >= uint(c.PacketSamples) {
			return formatError("%d samples in a packet for %d", size, c.PacketSamples)
		}
	}
	if *n < 0 {
		*n = size
		// Real packets have at least one bit for every 65536 samples.
		out.Reset(d.format, size)
	} else if *n != size {
		return formatError("channels with different lengths")
	}
	low := uint(flags>>1&3) * 8 // bits that are stored as they are
	pair := len(channels) == 2
	x := out.Int[channels[0]][:size]
	var y []int32
	if pair {
		y = out.Int[channels[1]][:size]
	}
	if flags&1 != 0 {
		if b.pos+size*len(channels)*c.Bits > b.end {
			return formatError("a packet ends too early")
		}
		for i := range x {
			x[i] = b.signed(uint(c.Bits))
			if pair {
				y[i] = b.signed(uint(c.Bits))
			}
		}
		return nil
	}
	width := uint(c.Bits) - low
	if pair {
		width++
	}
	if low == 24 || low >= uint(c.Bits) || width > 32 {
		return formatError("%d bits of %d are stored as they are", low, c.Bits)
	}
	mixShift, mix := uint(b.bits(8)), int32(int8(b.bits(8)))
	var headers [2]channelHeader
	for i := range channels {
		headers[i].read(b, c)
	}
	lowBits := b.pos
	b.pos += int(low) * size * len(channels)
	for i := range channels {
		h, z := &headers[i], d.left[:size]
		if i > 0 {
			z = d.right[:size]
		}
		if !b.residual(z, width, c, h.rate) {
			return formatError("damaged samples")
		}
		if h.twice {
			integrate(z, width)
		}
		h.unpredict(z, width)
	}
	if !pair {
		copy(x, d.left)
	} else {
		unmix(x, y, d.left, d.right, mix, mixShift)
	}
	if low > 0 {
		end := b.pos
		b.pos = lowBits
		b.addLow(x, y, low)
		b.pos = end
	}
	return nil
}

// unmix gets the two channels from a weighted sum and their difference.
func unmix(x, y, u, v []int32, mix int32, shift uint) {
	u, v, y = u[:len(x)], v[:len(x)], y[:len(x)]
	if mix == 0 {
		copy(x, u)
		copy(y, v)
		return
	}
	shift = min(shift, 31)
	for i, d := range v {
		l := u[i] + d - (mix*d)>>shift
		x[i], y[i] = l, l-d
	}
}

// integrate undoes the prediction from the sample before.
func integrate(x []int32, width uint) {
	shift := (32 - width) & 31
	last := int32(0)
	for i, v := range x {
		last = (last + v) << shift >> shift
		x[i] = last
	}
}

// unpredict turns the residual into samples.
func (h *channelHeader) unpredict(x []int32, width uint) {
	n := h.order
	if n == 0 {
		return
	}
	if n == 31 {
		integrate(x, width)
		return
	}
	head := min(n+1, len(x))
	integrate(x[:head], width)
	if head == len(x) {
		return
	}
	cut := (32 - width) & 31
	switch n {
	case 4:
		unpredict4(x, &h.coefs, h.shift, cut)
	case 5:
		unpredict5(x, &h.coefs, h.shift, cut)
	case 6:
		unpredict6(x, &h.coefs, h.shift, cut)
	case 8:
		unpredict8(x, &h.coefs, h.shift, cut)
	default:
		unpredictAny(x, h.coefs[:n], h.shift, cut)
	}
}

func unpredictAny(x, coefs []int32, shift, cut uint) {
	shift &= 31
	cut &= 31
	half := int32(1) << shift >> 1
	n := len(coefs)
	for j := n + 1; j < len(x); j++ {
		w := x[j-n-1 : j : j]
		top := w[0]
		w = w[1:]
		w = w[:len(coefs)]
		sum := half
		for i, c := range coefs {
			sum += c * (w[i] - top)
		}
		e := x[j]
		x[j] = (e + top + sum>>shift) << cut >> cut
		adapt(coefs, w, top, e, shift)
	}
}

// adapt moves the coefficients against the error of a sample, those of old samples first, until
// they would have made up for it.
func adapt(coefs, w []int32, top, e int32, shift uint) {
	shift &= 31
	w = w[:len(coefs)]
	if e > 0 {
		for i, v := range w {
			d := top - v
			s := sign(d)
			coefs[i] = int32(int16(coefs[i] - s))
			if e -= int32(i+1) * (s * d >> shift); e <= 0 {
				return
			}
		}
	} else if e < 0 {
		for i, v := range w {
			d := top - v
			s := sign(d)
			coefs[i] = int32(int16(coefs[i] + s))
			if e -= int32(i+1) * (-s * d >> shift); e >= 0 {
				return
			}
		}
	}
}

func sign(x int32) int32 { return x>>31 | int32(uint32(-x)>>31) }

// bitReader reads bits from the first one of a byte on.
type bitReader struct {
	data []byte // with some zeros behind
	pos  int    // in bits
	end  int
}

const slack = 16

func (b *bitReader) reset(packet []byte) {
	b.data = append(append(b.data[:0], packet...), make([]byte, slack)...)
	b.pos, b.end = 0, 8*len(packet)
}

func (b *bitReader) over() bool { return b.pos >= b.end }

// peek returns the next bits, at least 57.
func (b *bitReader) peek() uint64 {
	if at := b.pos >> 3; at+8 <= len(b.data) {
		return binary.BigEndian.Uint64(b.data[at:]) << (b.pos & 7)
	}
	return 0
}

// bits reads 1 to 32 bits.
func (b *bitReader) bits(n uint) uint32 {
	v := uint32(b.peek() >> (64 - n))
	b.pos += int(n)
	return v
}

// signed reads a number in two's complement.
func (b *bitReader) signed(n uint) int32 {
	v := int32(int64(b.peek()) >> (64 - n))
	b.pos += int(n)
	return v
}

// addLow puts the lower bits behind the others.
func (b *bitReader) addLow(x, y []int32, n uint) {
	if y == nil {
		for i, v := range x {
			x[i] = v<<n | int32(b.bits(n))
		}
		return
	}
	y = y[:len(x)]
	for i, v := range x {
		w := b.bits(2 * n)
		x[i] = v<<n | int32(w>>n)
		y[i] = y[i]<<n | int32(w&(1<<n-1))
	}
}

const (
	meanShift  = 9 // of the fraction of the mean
	maxPrefix  = 9 // ones that stand for a number without compression
	quietLimit = 1 << (meanShift - 2)
	maxMean    = 0xffff
)

// residual reads numbers whose code depends on the mean of those before. It reports if they are
// all there.
func (b *bitReader) residual(out []int32, width uint, c *Config, rate uint32) bool {
	data, pos, end := b.data, b.pos, b.end
	limit := min(uint(c.limit), 24)
	mean := uint32(c.mean)
	run := uint32(0) // 1 behind a run of zeros, as the number is not zero then
	width &= 63
	for i := 0; i < len(out); {
		if pos >= end {
			return false
		}
		k := min(uint(bits.Len32(mean>>meanShift+3)-1), limit)
		w := binary.BigEndian.Uint64(data[pos>>3:]) << (pos & 7)
		ones := uint(bits.LeadingZeros64(^w))
		var v uint32
		if ones >= maxPrefix {
			v = uint32(w << maxPrefix >> (64 - width))
			pos += maxPrefix + int(width)
		} else {
			v = uint32(ones) * (1<<k - 1)
			pos += int(ones) + 1
			if k > 1 {
				rest := uint32(w << (ones + 1) >> (64 - k))
				pos += int(k)
				if rest >= 2 {
					v += rest - 1
				} else {
					pos--
				}
			}
		}
		u := v + run
		out[i] = int32(u>>1) ^ -int32(u&1)
		i++
		mean += rate*u - rate*mean>>meanShift
		if v > maxMean {
			mean = maxMean
		}
		run = 0
		if mean < quietLimit && i < len(out) {
			// The number of zeros that follow.
			if pos >= end {
				return false
			}
			k := uint(bits.LeadingZeros32(mean)) - 24 + uint(mean+16)>>6
			w := binary.BigEndian.Uint64(data[pos>>3:]) << (pos & 7)
			ones := uint(bits.LeadingZeros64(^w))
			var zeros int
			if ones >= maxPrefix {
				zeros = int(w << maxPrefix >> 48)
				pos += maxPrefix + 16
			} else {
				pos += int(ones+1+k) - 1
				zeros = int(ones) * int((1<<k-1)&(1<<limit-1))
				if rest := int(w << (ones + 1) >> (64 - k)); rest >= 2 {
					zeros += rest - 1
					pos++
				}
			}
			if zeros > len(out)-i {
				return false
			}
			clear(out[i : i+zeros])
			i += zeros
			if zeros < 65535 {
				run = 1
			}
			mean = 0
		}
	}
	b.pos = pos
	return pos <= end
}
