package opus

import (
	"math"
	"math/bits"
)

const (
	bandCount  = 21
	shortBlock = 120 // samples
	maxFrame   = 8 * shortBlock
)

// Kinds of spreading.
const (
	spreadNone = iota
	spreadLight
	spreadNormal
	spreadStrong
)

// pyramid has the number of ways to write a number as a sum of others: pyramid[n][k]
// is for n numbers whose magnitudes add up to less than k, or to k if the first one is
// not negative. It is the same with n and k swapped, and wraps for what cannot happen.
var pyramid = func() *[16][180]uint32 {
	t := new([16][180]uint32)
	t[0][0] = 1
	for n := 1; n < len(t); n++ {
		for k := 1; k < len(t[n]); k++ {
			t[n][k] = t[n-1][k] + t[n][k-1] + t[n-1][k-1]
		}
	}
	return t
}()

func ways(n, k int) uint32 { return pyramid[min(n, k)&15][max(n, k)] }

// pulses reads integers whose magnitudes add up to k into x, and returns the sum of
// their squares. There are at least two.
func pulses(d *rangeDecoder, x []float32, k int) float32 {
	n := len(x)
	i := d.uniform(ways(n, k) + ways(n, k+1))
	square := int32(0)
	at := 0
many:
	for ; n > 2; n-- {
		var v int32
		if k >= n {
			// Many pulses for each number.
			row := &pyramid[n&15]
			p := row[k+1]
			negative := i >= p
			if negative {
				i -= p
			}
			before := k
			if row[n] > i {
				k = n
				for {
					k--
					if p = pyramid[k&15][n]; p <= i {
						break
					}
				}
			} else {
				for p = row[k]; p > i; p = row[k] {
					k--
				}
			}
			i -= p
			v = int32(before - k)
			if negative {
				v = -v
			}
		} else {
			// Many numbers for each pulse.
			few, more := &pyramid[k&15], &pyramid[(k+1)&15]
			p, q := few[n], more[n]
			for i-p < q-p {
				x[at] = 0
				at++
				i -= p
				if n--; n == 2 {
					break many
				}
				p, q = few[n], more[n]
			}
			negative := i >= q
			if negative {
				i -= q
			}
			before := k
			for {
				k--
				if p = pyramid[k&15][n]; p <= i {
					break
				}
			}
			i -= p
			v = int32(before - k)
			if negative {
				v = -v
			}
		}
		x[at] = float32(v)
		at++
		square += v * v
	}
	p := uint32(2*k + 1)
	negative := i >= p
	if negative {
		i -= p
	}
	before := k
	k = int((i + 1) >> 1)
	if k != 0 {
		i -= uint32(2*k - 1)
	}
	v := int32(before - k)
	square += v*v + int32(k*k)
	if negative {
		v = -v
	}
	x[at] = float32(v)
	v = int32(k)
	if i != 0 {
		v = -v
	}
	x[at+1] = float32(v)
	return float32(square)
}

// rotate undoes the spreading that keeps few pulses from sounding like tones.
func rotate(x []float32, stride, k, spread int) {
	n := len(x)
	if 2*k >= n || spread == spreadNone {
		return
	}
	r := spreads.get(n, k, spread)
	second := 0
	if n >= 8*stride {
		second = 1
		for (second*second+second)*stride+stride>>2 < n {
			second++
		}
	}
	n /= stride
	for i := range stride {
		part := x[i*n:][:n]
		if second != 0 {
			turn(part, second, r.sin, r.cos)
		}
		turn(part, 1, r.cos, r.sin)
	}
}

type rotation struct{ cos, sin float32 }

func newRotation(n, k, spread int) rotation {
	gain := float32(n) / float32(n+[...]int{0, 15, 10, 5}[spread]*k)
	angle := float64(0.5 * float32(gain*gain))
	return rotation{float32(math.Cos(math.Pi / 2 * angle)), float32(math.Cos(math.Pi / 2 * (1 - angle)))}
}

// spreads holds the rotations of all sizes, which are at most 176, and pulses, at most
// half of that.
var spreads = func() *rotations {
	t := new(rotations)
	for spread := range t {
		for n := 2; n <= 176; n++ {
			for k := 1; 2*k < n; k++ {
				t[spread][rotationIndex(n, k)] = newRotation(n, k, spread+1)
			}
		}
	}
	return t
}()

type rotations [3][88 * 88]rotation

func rotationIndex(n, k int) int {
	m := (n - 1) / 2 // pulses for this size; sizes 2m+1 and 2m+2 share it
	return m*(m-1) + k - 1 + (1-n&1)*m
}

func (t *rotations) get(n, k, spread int) rotation { return t[spread-1][rotationIndex(n, k)] }

// shapes decodes the shapes of the bands, or encodes them if e is set.
type shapes struct {
	d         *rangeDecoder
	e         *rangeEncoder
	c         *coder                 // of one of them
	drop      bool                   // the encoder does not need what a decoder would get
	round     int                    // for the angle: 0 to nearest, -1 down, 1 up
	careful   bool                   // avoid noise in a part without bits
	energy    *[2][bandCount]float32 // for the encoder, linear
	band      int
	intensity int
	spread    int
	change    int // of the time resolution
	left      int // bits, in 1/8
	seed      uint32
	same      bool // channels never have opposite signs

	norm    [2][maxFrame]float32
	folding [176]float32
	tmp     [176]float32
	finder  finder
}

func random(seed uint32) uint32 { return 1664525*seed + 1013904223 }

func root(x float32) float32 { return float32(math.Sqrt(float64(x))) }

// renormalize scales x to a length.
func renormalize(x []float32, gain float32) {
	scale(x, gain/root(1e-15+dot(x, x)))
}

func mul16(a, b int32) int32 { return (16384 + int32(int16(a))*int32(int16(b))) >> 15 }

// cosine and logTangent have to give the same integers in all decoders.
func cosine(x int32) int32 {
	y := (4096 + x*x) >> 13
	return 1 + 32767 - y + mul16(y, -7651+mul16(y, 8277+mul16(-626, y)))
}

func logTangent(sin, cos int32) int32 {
	lc, ls := int32(bits.Len32(uint32(cos))), int32(bits.Len32(uint32(sin)))
	cos <<= uint(15 - lc)
	sin <<= uint(15 - ls)
	return (ls-lc)<<11 + mul16(sin, mul16(sin, -2597)+7932) - mul16(cos, mul16(cos, -2597)+7932)
}

// cost returns the costs of pulses in a band, after the greatest number of them.
func costs(band, size int) []uint8 {
	return cacheBits[cacheIndex[(size+1)*bandCount+band]:]
}

// angleSteps returns how finely the angle between two halves is coded.
func angleSteps(n, b, offset, limit int, stereo bool) int {
	m := 2*n - 1
	if stereo && n == 2 {
		m--
	}
	q := min((b+m*offset)/m, b-limit-4<<3, 8<<3)
	if q < 4 {
		return 1
	}
	steps := int([8]uint16{16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048}[q&7]) >> uint(14-q>>3)
	return (steps + 1) >> 1 << 1
}

// halves says how the energy and the bits are split between two halves.
type halves struct {
	invert    bool
	mid, side float32
	delta     int
	angle     int
	used      int
}

func (s *shapes) angle(x, y []float32, b, fill *int, blocks, blocks0, size int, stereo bool) (h halves) {
	n := len(x)
	limit := int(logWidth[s.band]) + size*8
	offset := limit>>1 - 4
	if stereo && n == 2 {
		offset = limit>>1 - 16
	}
	steps := angleSteps(n, *b, offset, limit, stereo)
	if stereo && s.band >= s.intensity {
		steps = 1
	}
	before := s.c.tellFine()
	angle := 0
	if s.e != nil {
		angle, h.invert = s.encodeAngle(x, y, *b, steps, blocks0, stereo)
	} else if d := s.d; steps != 1 {
		switch {
		case stereo && n > 2:
			half := steps / 2
			total := 3*(half+1) + half
			f, unit := d.decode(uint32(total))
			x := int(f)
			if x < (half+1)*3 {
				x /= 3
			} else {
				x = half + 1 + x - (half+1)*3
			}
			low, high := 3*x, 3*(x+1)
			if x > half {
				low = x - 1 - half + (half+1)*3
				high = low + 1
			}
			d.update(unit, uint32(low), uint32(high), uint32(total))
			angle = x
		case blocks0 > 1 || stereo:
			angle = int(d.uniform(uint32(steps + 1)))
		default:
			half := steps >> 1
			total := (half + 1) * (half + 1)
			f, unit := d.decode(uint32(total))
			at := int(f)
			var low, width int
			if at < half*(half+1)>>1 {
				angle = (int(math.Sqrt(float64(8*at+1))) - 1) >> 1
				width = angle + 1
				low = angle * (angle + 1) >> 1
			} else {
				angle = (2*(steps+1) - int(math.Sqrt(float64(8*(total-at-1)+1)))) >> 1
				width = steps + 1 - angle
				low = total - (steps+1-angle)*(steps+2-angle)>>1
			}
			d.update(unit, uint32(low), uint32(low+width), uint32(total))
		}
		angle = angle * 16384 / steps
	} else if stereo {
		if *b > 2<<3 && s.left > 2<<3 {
			h.invert = d.flag(2) && !s.same
		}
	}
	h.used = s.c.tellFine() - before
	*b -= h.used
	h.angle = angle
	switch angle {
	case 0:
		h.mid = 32767. / 32768
		*fill &= 1<<uint(blocks) - 1
		h.delta = -16384
	case 16384:
		h.side = 32767. / 32768
		*fill &= (1<<uint(blocks) - 1) << uint(blocks)
		h.delta = 16384
	default:
		mid, side := cosine(int32(angle)), cosine(int32(16384-angle))
		h.mid, h.side = float32(mid)/32768, float32(side)/32768
		h.delta = int(mul16(int32(n-1)<<7, logTangent(side, mid)))
	}
	return h
}

// partition codes a band or a part of one. It returns which of the blocks are not
// empty.
func (s *shapes) partition(x []float32, b, blocks int, low []float32, size int, gain float32, fill int) int {
	n := len(x)
	cost := costs(s.band, size)
	if size != -1 && b > int(cost[cost[0]])+12 && n > 2 {
		n >>= 1
		size--
		blocks0 := blocks
		if blocks == 1 {
			fill = fill&1 | fill<<1
		}
		blocks = (blocks + 1) >> 1
		h := s.angle(x[:n], x[n:], &b, &fill, blocks, blocks0, size, false)
		delta := h.delta
		if blocks0 > 1 && h.angle&0x3fff != 0 {
			// Give more bits to the blocks after a loud one.
			if h.angle > 8192 {
				delta -= delta >> uint(4-size)
			} else {
				delta = min(0, delta+n<<3>>uint(5-size))
			}
		}
		first := max(0, min(b, (b-delta)/2))
		second := b - first
		s.left -= h.used
		var low2 []float32
		if low != nil {
			low, low2 = low[:n], low[n:]
		}
		left := s.left
		if first >= second {
			mask := s.partition(x[:n], first, blocks, low, size, gain*h.mid, fill)
			left = first - (left - s.left)
			if left > 3<<3 && h.angle != 0 {
				second += left - 3<<3
			}
			return mask | s.partition(x[n:], second, blocks, low2, size, gain*h.side, fill>>uint(blocks))<<uint(blocks0>>1)
		}
		mask := s.partition(x[n:], second, blocks, low2, size, gain*h.side, fill>>uint(blocks)) << uint(blocks0>>1)
		left = second - (left - s.left)
		if left > 3<<3 && h.angle != 16384 {
			first += left - 3<<3
		}
		return mask | s.partition(x[:n], first, blocks, low, size, gain*h.mid, fill)
	}

	// Find the number of pulses for these bits.
	lo, hi := 0, int(cost[0])
	b--
	for range 6 {
		m := (lo + hi + 1) >> 1
		if int(cost[m]) >= b {
			hi = m
		} else {
			lo = m
		}
	}
	q := hi
	least := -1
	if lo != 0 {
		least = int(cost[lo])
	}
	if b-least <= int(cost[hi])-b {
		q = lo
	}
	price := 0
	if q != 0 {
		price = int(cost[q]) + 1
	}
	s.left -= price
	for s.left < 0 && q > 0 {
		s.left += price
		q--
		price = 0
		if q != 0 {
			price = int(cost[q]) + 1
		}
		s.left -= price
	}
	if q != 0 {
		k := q
		if q >= 8 {
			k = (8 + q&7) << uint(q>>3-1)
		}
		var square float32
		if s.e != nil {
			rotateAhead(x, blocks, k, s.spread)
			square = s.encodePulses(x, k)
			if s.drop {
				return 0
			}
		} else {
			square = pulses(s.d, x, k)
		}
		mask := 1
		if blocks > 1 {
			mask = 0
			m := n / blocks
			for i := range blocks {
				for _, v := range x[i*m : (i+1)*m] {
					if v != 0 {
						mask |= 1 << uint(i)
						break
					}
				}
			}
		}
		scale(x, gain/root(square))
		rotate(x, blocks, k, s.spread)
		return mask
	}

	if s.drop {
		return 0
	}
	all := 1<<uint(blocks) - 1
	fill &= all
	if fill == 0 {
		clear(x)
		return 0
	}
	seed := s.seed
	if low == nil {
		// Noise.
		for i := range x {
			seed = random(seed)
			x[i] = float32(int32(seed) >> 20)
		}
		fill = all
	} else {
		// Repeat a lower band, with noise at -48 dB.
		low = low[:len(x)]
		for i := range x {
			seed = random(seed)
			v := low[i]
			if seed&0x8000 != 0 {
				v += 1. / 256
			} else {
				v -= 1. / 256
			}
			x[i] = v
		}
	}
	s.seed = seed
	renormalize(x, gain)
	return fill
}

var interleaveOrder = [...]uint8{
	1, 0,
	3, 0, 2, 1,
	7, 0, 4, 3, 6, 1, 5, 2,
	15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
}

// interleave sorts the coefficients of blocks by frequency, deinterleave by block.
func (s *shapes) interleave(x []float32, stride int, ordered bool) {
	n := len(x) / stride
	tmp := s.tmp[:len(x)]
	copy(tmp, x)
	for i := range stride {
		at := i
		if ordered {
			at = int(interleaveOrder[stride-2+i])
		}
		src := tmp[at*n:][:n]
		for j, v := range src {
			x[j*stride+i] = v
		}
	}
}

func (s *shapes) deinterleave(x []float32, stride int, ordered bool) {
	n := len(x) / stride
	tmp := s.tmp[:len(x)]
	copy(tmp, x)
	for i := range stride {
		at := i
		if ordered {
			at = int(interleaveOrder[stride-2+i])
		}
		dst := x[at*n:][:n]
		for j := range dst {
			dst[j] = tmp[j*stride+i]
		}
	}
}

// haar turns pairs of blocks into their sum and difference.
func haarGo(x []float32, stride int) {
	const h = 0.70710678
	for i := 0; i+2*stride <= len(x); i += 2 * stride {
		a, b := x[i:][:stride], x[i+stride:][:stride]
		for j := range a {
			u, v := float32(h*a[j]), float32(h*b[j])
			a[j], b[j] = u+v, u-v
		}
	}
}

// channel codes one channel of a band. Out gets a copy for later bands to repeat.
func (s *shapes) channel(x []float32, b, blocks int, low []float32, size int, out []float32, gain float32, fill int) int {
	n := len(x)
	if n == 1 {
		s.sign(x)
		if out != nil {
			out[0] = x[0]
		}
		return 1
	}
	change := s.change
	long := blocks == 1
	width := n / blocks
	joined := max(change, 0)
	if low != nil && (joined != 0 || width&1 == 0 && change < 0 || blocks > 1) {
		copy(s.folding[:n], low)
		low = s.folding[:n]
	}
	for k := range joined {
		if s.e != nil {
			haar(x, 1<<uint(k))
		}
		if low != nil {
			haar(low, 1<<uint(k))
		}
		t := [16]uint8{0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3}
		fill = int(t[fill&15]) | int(t[fill>>4&15])<<2
	}
	blocks >>= uint(joined)
	width <<= uint(joined)
	divided := 0
	for ; width&1 == 0 && change < 0; change++ {
		if s.e != nil {
			haar(x, blocks)
		}
		if low != nil {
			haar(low, blocks)
		}
		fill |= fill << uint(blocks)
		blocks <<= 1
		width >>= 1
		divided++
	}
	if blocks > 1 {
		if s.e != nil {
			s.deinterleave(x, blocks<<uint(joined), long)
		}
		if low != nil {
			s.deinterleave(low, blocks<<uint(joined), long)
		}
	}
	mask := s.partition(x, b, blocks, low, size, gain, fill)
	if s.drop {
		return 0
	}
	if blocks > 1 {
		s.interleave(x, blocks<<uint(joined), long)
	}
	for range divided {
		blocks >>= 1
		mask |= mask >> uint(blocks)
		haar(x, blocks)
	}
	for k := range joined {
		t := [16]uint8{0x00, 0x03, 0x0c, 0x0f, 0x30, 0x33, 0x3c, 0x3f, 0xc0, 0xc3, 0xcc, 0xcf, 0xf0, 0xf3, 0xfc, 0xff}
		mask = int(t[mask&15])
		haar(x, 1<<uint(k))
	}
	blocks <<= uint(joined)
	if out != nil {
		copy(out, x)
		scale(out[:n], root(float32(n)))
	}
	return mask & (1<<uint(blocks) - 1)
}

// sign codes a band with a single coefficient, of which only the sign is not known.
func (s *shapes) sign(x []float32) {
	negative := false
	if s.left >= 1<<3 {
		if s.e != nil {
			negative = x[0] < 0
			s.e.bit(negative)
		} else {
			negative = s.d.bits(1) != 0
		}
		s.left -= 1 << 3
	}
	x[0] = 1
	if negative {
		x[0] = -1
	}
}

func (s *shapes) pair(x, y []float32, b, blocks int, low []float32, size int, out []float32, fill int) int {
	n := len(x)
	if n == 1 {
		s.sign(x)
		s.sign(y)
		if out != nil {
			out[0] = x[0]
		}
		return 1
	}
	all := fill
	h := s.angle(x, y, &b, &fill, blocks, blocks, size, true)
	var mask int
	if n == 2 {
		first, extra := b, 0
		if h.angle != 0 && h.angle != 16384 {
			extra = 1 << 3
		}
		first -= extra
		s.left -= h.used + extra
		u, v := x, y
		if h.angle > 8192 {
			u, v = y, x
		}
		sign := float32(1)
		if extra != 0 {
			negative := false
			if s.e != nil {
				negative = float32(u[0]*v[1])-float32(u[1]*v[0]) < 0
				s.e.bit(negative)
			} else {
				negative = s.d.bits(1) != 0
			}
			if negative {
				sign = -1
			}
		}
		mask = s.channel(u, first, blocks, low, size, out, 1, all)
		if s.drop {
			return 0
		}
		v[0], v[1] = -sign*u[1], sign*u[0]
		for i := range 2 {
			m, d := float32(h.mid*x[i]), float32(h.side*y[i])
			x[i], y[i] = m-d, m+d
		}
	} else {
		first := max(0, min(b, (b-h.delta)/2))
		second := b - first
		s.left -= h.used
		left := s.left
		if first >= second {
			mask = s.channel(x, first, blocks, low, size, out, 1, fill)
			left = first - (left - s.left)
			if left > 3<<3 && h.angle != 0 {
				second += left - 3<<3
			}
			mask |= s.channel(y, second, blocks, nil, size, nil, h.side, fill>>uint(blocks))
		} else {
			mask = s.channel(y, second, blocks, nil, size, nil, h.side, fill>>uint(blocks))
			left = second - (left - s.left)
			if left > 3<<3 && h.angle != 16384 {
				first += left - 3<<3
			}
			mask |= s.channel(x, first, blocks, low, size, out, 1, fill)
		}
		if s.drop {
			return 0
		}
		merge(x, y, h.mid)
	}
	if h.invert {
		for i := range y {
			y[i] = -y[i]
		}
	}
	return mask
}

// merge turns the middle and the side into left and right.
func merge(x, y []float32, mid float32) {
	cross := float32(2 * mid * dot(y, x))
	side := dot(y, y)
	square := float32(mid * mid)
	el := square + side - cross
	er := square + side + cross
	if er < 6e-4 || el < 6e-4 {
		copy(y, x)
		return
	}
	unmix(x, y, mid, 1/root(el), 1/root(er))
}

// run codes the coefficients of all bands from start to end, without their
// energies.
func (s *shapes) run(f *celtFrame, x *[2][maxFrame]float32) {
	m := 1 << uint(f.size)
	blocks := 1
	if f.transient {
		blocks = m
	}
	origin := m * int(bandEdges[f.start])
	balance := f.balance
	total := f.total
	update := true
	from := 0 // the band to repeat from
	dual := f.dual
	s.careful = blocks > 1
	s.intensity, s.spread = f.intensity, f.spread
	for i := f.start; i < f.end; i++ {
		s.band = i
		at := m * int(bandEdges[i])
		n := m*int(bandEdges[i+1]) - at
		var y []float32
		u := x[0][at : at+n]
		if f.channels == 2 {
			y = x[1][at : at+n]
		}
		tell := s.c.tellFine()
		if i != f.start {
			balance -= tell
		}
		s.left = total - tell - 1
		b := 0
		if i < f.coded {
			b = max(0, min(16383, s.left+1, f.pulses[i]+balance/min(3, f.coded-i)))
		}
		if (at-n >= origin || i == f.start+1) && (update || from == 0) {
			from = i
		}
		if i == f.start+1 {
			// The second band may be wider than the first.
			n1 := m * int(bandEdges[f.start+1]-bandEdges[f.start])
			n2 := m * int(bandEdges[f.start+2]-bandEdges[f.start+1])
			copy(s.norm[0][n1:n2], s.norm[0][2*n1-n2:n1])
			if dual {
				copy(s.norm[1][n1:n2], s.norm[1][2*n1-n2:n1])
			}
		}
		s.change = f.resolution[i]
		low := -1
		fillX, fillY := 1<<uint(blocks)-1, 1<<uint(blocks)-1
		if !s.drop && from != 0 && (s.spread != spreadStrong || blocks > 1 || s.change < 0) {
			low = max(0, m*int(bandEdges[from])-origin-n)
			first := from - 1
			for m*int(bandEdges[first]) > low+origin {
				first--
			}
			last := from
			for last < i && m*int(bandEdges[last]) < low+origin+n {
				last++
			}
			fillX, fillY = 0, 0
			for j := first; ; {
				fillX |= int(f.masks[0][j])
				fillY |= int(f.masks[f.channels-1][j])
				if j++; j >= last {
					break
				}
			}
		}
		if dual && i == f.intensity {
			dual = false
			a, b := s.norm[0][:at-origin], s.norm[1][:at-origin]
			for j := range a {
				a[j] = 0.5 * (a[j] + b[j])
			}
		}
		var low0, low1, out0, out1 []float32
		if low >= 0 {
			low0, low1 = s.norm[0][low:low+n], s.norm[1][low:low+n]
		}
		if i != f.end-1 {
			out0, out1 = s.norm[0][at-origin:][:n], s.norm[1][at-origin:][:n]
		}
		switch {
		case dual:
			fillX = s.channel(u, b/2, blocks, low0, f.size, out0, 1, fillX)
			fillY = s.channel(y, b/2, blocks, low1, f.size, out1, 1, fillY)
		case y != nil && s.e != nil && !s.drop && i < f.intensity:
			fillX = s.encodeTwice(u, y, b, blocks, low0, f.size, out0, fillX|fillY)
			fillY = fillX
		case y != nil:
			fillX = s.pair(u, y, b, blocks, low0, f.size, out0, fillX|fillY)
			fillY = fillX
		default:
			fillX = s.channel(u, b, blocks, low0, f.size, out0, 1, fillX|fillY)
			fillY = fillX
		}
		f.masks[0][i] = uint8(fillX)
		f.masks[f.channels-1][i] = uint8(fillY)
		balance += f.pulses[i] + tell
		update = b > n<<3
		s.careful = false
	}
}
