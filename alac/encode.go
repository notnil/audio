package alac

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/lpc"
	"github.com/notnil/audio/internal/par"
)

// Options changes how samples are encoded.
type Options struct {
	// Effort goes from 1, the fastest, to 9, the smallest packets. The default is 5. It does not
	// change the sound, as that is always exact.
	Effort int

	// Workers is the number of packets to encode at once. The default is the number of CPUs. The
	// output does not depend on it.
	Workers int

	// Metadata has the tags to store in a file. CAF has no place for pictures.
	Metadata *audio.Metadata
}

// effort is how much is tried.
type effort struct {
	orders []int  // numbers of coefficients
	shifts []uint // of the coefficients, besides the usual one, with the best order
	rates  []uint // of the mean in the entropy coder, besides the usual one
	mixes  bool   // encode with all mixes, instead of guessing the best one
	low    bool   // find out whether to store lower bits as they are
}

var efforts = [10]effort{
	1: {orders: []int{4}},
	2: {orders: []int{6}},
	3: {orders: []int{8}},
	4: {orders: []int{4, 8}},
	5: {orders: []int{4, 8, 16}},
	6: {orders: []int{4, 8, 16}, rates: []uint{2, 3, 5, 6}},
	7: {orders: []int{4, 8, 16}, shifts: []uint{8, 9, 11, 12}, rates: []uint{2, 3, 5, 6}},
	8: {orders: []int{4, 8, 16, 30}, shifts: []uint{8, 9, 11, 12}, rates: []uint{2, 3, 5, 6}, low: true},
	9: {orders: []int{4, 8, 12, 16, 24, 30}, shifts: []uint{7, 8, 9, 11, 12}, rates: []uint{2, 3, 5, 6}, mixes: true, low: true},
}

const (
	usualShift = 10
	usualRate  = 4
)

// Encoder makes packets.
type Encoder struct {
	config  Config
	format  audio.Format
	effort  effort
	workers int
	pending [][]int32
	ended   bool
	samples int64
	bytes   int64
	spaces  []*work
}

// NewEncoder returns an encoder for samples of 16, 20, 24 or 32 bits with up to 8 channels. Of the
// layouts with four and eight channels, the format knows only those with a BackCenter and with
// FrontLeftOfCenter and FrontRightOfCenter. Use audio.Convert and audio.Remix for others.
func NewEncoder(f audio.Format, o *Options) (*Encoder, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if o == nil {
		o = &Options{}
	}
	e := o.Effort
	if e == 0 {
		e = 5
	}
	switch {
	case e < 1 || e > 9:
		return nil, fmt.Errorf("alac: bad effort %d", e)
	case f.Bits != 16 && f.Bits != 20 && f.Bits != 24 && f.Bits != 32:
		return nil, fmt.Errorf("alac: samples of %d bits are not possible", f.Bits)
	case f.Channels > 8:
		return nil, fmt.Errorf("alac: %d channels are not possible", f.Channels)
	case int64(f.SampleRate) > math.MaxInt32:
		return nil, fmt.Errorf("alac: %d samples per second are not possible", f.SampleRate)
	case !sameSpeakers(f.Speakers(), orders[f.Channels-1].layout):
		return nil, fmt.Errorf("alac: this layout of %d channels is not possible", f.Channels)
	}
	return &Encoder{
		config: Config{
			SampleRate: f.SampleRate, Channels: f.Channels, Bits: f.Bits, PacketSamples: defaultSamples,
			mean: defaultMean, rate: defaultRate, limit: defaultLimit,
		},
		format: f, effort: efforts[e], workers: par.Workers(o.Workers), pending: make([][]int32, f.Channels),
	}, nil
}

// sameSpeakers takes speakers at the side for those at the back.
func sameSpeakers(a, b audio.Layout) bool {
	const side, back = audio.SideLeft | audio.SideRight, audio.BackLeft | audio.BackRight
	if a&(side|back) == back {
		a ^= side | back
	}
	return a == b
}

// Config returns the configuration for the header of the file. The largest size of a packet and the
// bitrate are right when all packets are made.
func (e *Encoder) Config() *Config {
	c := e.config
	if e.samples > 0 {
		c.Bitrate = int(min(float64(e.bytes)*8*float64(c.SampleRate)/float64(e.samples), math.MaxInt32))
	}
	return &c
}

// Encode adds samples and returns the packets that are complete. Each is for 4096 samples.
func (e *Encoder) Encode(b *audio.Buffer) ([][]byte, error) {
	if e.ended {
		return nil, errors.New("alac: Encode after Flush")
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if b.Channels != e.format.Channels || b.SampleRate != e.format.SampleRate || b.Bits != e.format.Bits {
		return nil, fmt.Errorf("alac: %d channels with %d bits at %d Hz for an encoder of %d channels with %d bits at %d Hz",
			b.Channels, b.Bits, b.SampleRate, e.format.Channels, e.format.Bits, e.format.SampleRate)
	}
	lo, hi := int32(-1)<<(b.Bits-1), int32(math.MaxInt32)>>(32-b.Bits)
	for _, s := range b.Int {
		least, most := int32(0), int32(0)
		for _, v := range s {
			least, most = min(least, v), max(most, v)
		}
		if least < lo || most > hi {
			return nil, fmt.Errorf("alac: samples do not fit %d bits", b.Bits)
		}
	}
	var out [][]byte
	for at, n := 0, b.Len(); at < n; {
		// Encode in parts, so that long buffers are not copied as a whole.
		end := min(n, at+8*e.workers*defaultSamples-len(e.pending[0]))
		for c, s := range b.Int {
			e.pending[c] = append(e.pending[c], s[at:end]...)
		}
		at = end
		out = e.packets(out, len(e.pending[0])/defaultSamples)
	}
	return out, nil
}

// Flush returns the last packet, if there are samples for it.
func (e *Encoder) Flush() ([][]byte, error) {
	e.ended = true
	n := len(e.pending[0])
	return e.packets(nil, (n+defaultSamples-1)/defaultSamples), nil
}

func (e *Encoder) packets(out [][]byte, n int) [][]byte {
	if n == 0 {
		return out
	}
	for len(e.spaces) < min(e.workers, n) {
		e.spaces = append(e.spaces, new(work))
	}
	at := len(out)
	out = append(out, make([][]byte, n)...)
	total := len(e.pending[0])
	par.EachWorker(n, e.workers, func(worker, i int) {
		lo, hi := i*defaultSamples, min((i+1)*defaultSamples, total)
		var channels [8][]int32
		for c, s := range e.pending {
			channels[c] = s[lo:hi]
		}
		out[at+i] = e.spaces[worker].packet(channels[:len(e.pending)], &e.config, &e.effort)
	})
	for _, p := range out[at:] {
		e.config.MaxPacket = max(e.config.MaxPacket, len(p))
		e.bytes += int64(len(p))
	}
	done := min(n*defaultSamples, total)
	e.samples += int64(done)
	for c, s := range e.pending {
		e.pending[c] = s[:copy(s, s[done:])]
	}
	return out
}

const maxOrder = 30

// work is the memory for encoding a packet.
type work struct {
	bits  bitWriter
	high  [2][defaultSamples]int32 // samples without their lower bits
	mixed [2][defaultSamples]int32
	res   [2][defaultSamples]int32 // the best residual for each channel
	try   [defaultSamples]int32
	flat  [4 + defaultSamples]float64

	products [maxOrder + 2][maxOrder + 2]float64
	header   [2]choice

	best struct {
		size   int
		low    uint // bits that are stored as they are
		mix    int32
		header [2]choice
		res    [2][defaultSamples]int32
	}
}

// choice is how to predict a channel.
type choice struct {
	order int
	shift uint
	rate  uint      // in quarters of that of the stream
	coefs [31]int32 // at the start, that of the oldest sample first
	size  int       // bits
}

func (w *work) packet(channels [][]int32, c *Config, e *effort) []byte {
	w.bits.reset()
	o := &orders[c.Channels-1]
	ch, single, pairs := 0, 0, 0
	for i, count := range o.elements {
		kind, number := elementPair, pairs
		if count == 1 {
			kind, number = elementSingle, single
			if c.Channels >= 6 && i == len(o.elements)-1 {
				kind, number = elementLow, 0
			} else {
				single++
			}
		} else {
			pairs++
		}
		w.bits.put(uint64(kind), 3)
		w.bits.put(uint64(number), 4)
		x := channels[o.channels[ch]]
		var y []int32
		if count == 2 {
			y = channels[o.channels[ch+1]]
		}
		w.element(x, y, c, e)
		ch += count
	}
	w.bits.put(elementEnd, 3)
	return w.bits.bytes()
}

// element writes one or two channels, the second of which is nil then.
func (w *work) element(x, y []int32, c *Config, e *effort) {
	n := len(x)
	count := 1
	if y != nil {
		count = 2
	}
	partial := uint64(0)
	if n != c.PacketSamples {
		partial = 8
	}
	size := w.plan(x, y, c, e)
	if size < n*count*c.Bits { // else it is better without compression
		w.bits.put(0, 12)
		w.bits.put(partial|uint64(w.best.low/8)<<1, 4)
		if partial != 0 {
			w.bits.put(uint64(n), 32)
		}
		w.write(x, y, c)
		return
	}
	w.bits.put(0, 12)
	w.bits.put(partial|1, 4)
	if partial != 0 {
		w.bits.put(uint64(n), 32)
	}
	mask := uint64(1)<<c.Bits - 1
	for i, v := range x {
		w.bits.put(uint64(v)&mask, uint(c.Bits))
		if y != nil {
			w.bits.put(uint64(y[i])&mask, uint(c.Bits))
		}
	}
}

const mixShift = 2

// plan finds out how to encode, and returns the number of bits.
func (w *work) plan(x, y []int32, c *Config, e *effort) int {
	w.best.size = math.MaxInt
	low := uint(0) // the mean of the entropy coder is limited, so it cannot handle large numbers
	switch c.Bits {
	case 24:
		low = 8
	case 32:
		low = 16
	}
	w.planLow(x, y, low, c, e)
	if low == 8 && e.low {
		w.planLow(x, y, 0, c, e)
	}
	return w.best.size
}

// planLow does so for a number of bits that are stored as they are.
func (w *work) planLow(x, y []int32, low uint, c *Config, e *effort) {
	n := len(x)
	a := w.high[0][:n]
	for i, v := range x {
		a[i] = v >> low
	}
	width := uint(c.Bits) - low
	size := 16 + int(low)*n
	if y == nil {
		w.keep(size+w.search(0, a, width, c, e), low, 0, 1, n)
		return
	}
	width++
	size += int(low) * n
	b := w.high[1][:n]
	for i, v := range y {
		b[i] = v >> low
	}
	from := guessMix(a, b)
	to := from
	if e.mixes {
		from, to = 0, 1<<mixShift
	}
	for m := from; m <= to; m++ {
		u, v := w.mixed[0][:n], w.mixed[1][:n]
		mix(u, v, a, b, m)
		w.keep(size+w.search(0, u, width, c, e)+w.search(1, v, width, c, e), low, m, 2, n)
	}
}

// keep stores what search has found if it is the best so far.
func (w *work) keep(size int, low uint, mix int32, count, n int) {
	if size >= w.best.size {
		return
	}
	w.best.size, w.best.low, w.best.mix = size, low, mix
	for i := range count {
		w.best.header[i] = w.header[i]
		copy(w.best.res[i][:n], w.res[i][:n])
	}
}

func mix(u, v, a, b []int32, m int32) {
	if m == 0 {
		copy(u, a)
		copy(v, b)
		return
	}
	b, u, v = b[:len(a)], u[:len(a)], v[:len(a)]
	for i, l := range a {
		r := b[i]
		u[i] = (m*l + (1<<mixShift-m)*r) >> mixShift
		v[i] = l - r
	}
}

// guessMix returns the weight of the left channel in the sum that is stored with the difference, or
// zero to store both channels as they are.
func guessMix(a, b []int32) int32 {
	b = b[:len(a)]
	var sums [6]uint64 // for the weights 0 to 4, and of the difference
	var l1, l2, r1, r2 int32
	for i, l := range a {
		r := b[i]
		x, y := l-2*l1+l2, r-2*r1+r2
		l2, l1, r2, r1 = l1, l, r1, r
		abs := func(v int32) uint64 { return uint64(uint32(v>>31^v) - uint32(v>>31)) }
		sums[0] += abs(y)
		sums[1] += abs((x + 3*y) >> 2)
		sums[2] += abs((x + y) >> 1)
		sums[3] += abs((3*x + y) >> 2)
		sums[4] += abs(x)
		sums[5] += abs(x - y)
	}
	n := float64(len(a))
	cost := func(i int) float64 { return math.Log2(float64(sums[i])/n + 0.3) }
	best, m := cost(0)+cost(4), int32(0)
	for i := 1; i < 5; i++ {
		if v := cost(i) + cost(5); v < best {
			best, m = v, int32(i)
		}
	}
	return m
}

// search finds the best predictor for a channel, puts the residual into w.res, and returns the
// number of bits.
func (w *work) search(ch int, x []int32, width uint, c *Config, e *effort) int {
	n := len(x)
	best := &w.header[ch]
	best.size = math.MaxInt
	res, try := w.res[ch][:n], w.try[:n]
	cut := (32 - width) & 31

	most := e.orders[len(e.orders)-1]
	w.correlate(x, most+1)
	attempt := func(order int, shift uint) {
		h := choice{order: order, shift: shift, rate: usualRate}
		solve(&h, &w.products)
		coefs := h.coefs
		predict(try, x, &coefs, order, shift, cut)
		h.size = 16 + 16*order + cost(try, width, c, h.rate)
		if h.size < best.size {
			*best = h
			copy(res, try)
		}
	}
	for _, order := range e.orders {
		if order+1 < n {
			attempt(order, usualShift)
		}
	}
	if best.size == math.MaxInt { // only a few samples
		*best = choice{rate: usualRate}
		copy(res, x)
		best.size = 16 + cost(res, width, c, best.rate)
	} else {
		order := best.order
		for _, shift := range e.shifts {
			attempt(order, shift)
		}
	}
	for _, rate := range e.rates {
		if size := 16 + 16*best.order + cost(res, width, c, rate); size < best.size {
			best.size, best.rate = size, rate
		}
	}
	return best.size
}

// correlate sets products[i][j] to the sum of x[t-i]*x[t-j] over all t from most on, for i and j up
// to most. The numbers are small enough for this to be exact.
func (w *work) correlate(x []int32, most int) {
	most = min(most, len(x)-1)
	const lead = 4 // for Correlate
	flat := w.flat[:lead+len(x)]
	for i, v := range x {
		flat[lead+i] = float64(v)
	}
	p := &w.products
	lpc.Correlate(p[0][:most+1], flat, lead+most)
	begin := flat[lead : lead+most]
	end := flat[lead+(len(x)-most)&^3:][:most]
	for i := 1; i <= most; i++ {
		p[i][0] = p[0][i]
		for j := i; j <= most; j++ {
			v := p[i-1][j-1] + float64(begin[most-i]*begin[most-j]) - float64(end[most-i]*end[most-j])
			p[i][j], p[j][i] = v, v
		}
	}
}

// solve finds the coefficients with the least squared error.
func solve(h *choice, p *[maxOrder + 2][maxOrder + 2]float64) {
	n := h.order
	// All samples count from the oldest one, which is n+1 before the next one.
	t := n + 1
	var m [maxOrder][maxOrder + 1]float64
	small := float64(p[0][0]*1e-9) + 1e-3
	for i := range n {
		for j := range i + 1 {
			m[i][j] = p[i+1][j+1] - p[i+1][t] - p[t][j+1] + p[t][t]
		}
		m[i][n] = p[0][i+1] - p[0][t] - p[t][i+1] + p[t][t]
		m[i][i] += small
	}
	// Factorize into a lower triangle and its transpose.
	for i := range n {
		for j := range i + 1 {
			s := m[i][j]
			for k := range j {
				s -= float64(m[i][k] * m[j][k])
			}
			if i > j {
				m[i][j] = s / m[j][j]
			} else {
				m[i][i] = math.Sqrt(max(s, 1e-3))
			}
		}
	}
	for i := range n {
		s := m[i][n]
		for k := range i {
			s -= float64(m[i][k] * m[k][n])
		}
		m[i][n] = s / m[i][i]
	}
	scale := float64(int(1) << h.shift)
	for i := n - 1; i >= 0; i-- {
		s := m[i][n]
		for k := i + 1; k < n; k++ {
			s -= float64(m[k][i] * m[k][n])
		}
		s /= m[i][i]
		m[i][n] = s
		h.coefs[n-1-i] = int32(min(max(math.RoundToEven(s*scale), -32768), 32767))
	}
}

// predict sets out to the residual. The coefficients adapt to the samples.
func predict(out, x []int32, coefs *[31]int32, n int, shift, cut uint) {
	cut &= 31
	out[0] = x[0]
	for i := 1; i <= n; i++ {
		out[i] = (x[i] - x[i-1]) << cut >> cut
	}
	switch n {
	case 4:
		predict4(out, x, coefs, shift, cut)
	case 5:
		predict5(out, x, coefs, shift, cut)
	case 6:
		predict6(out, x, coefs, shift, cut)
	case 8:
		predict8(out, x, coefs, shift, cut)
	default:
		predictAny(out, x, coefs[:n], shift, cut)
	}
}

func predictAny(out, x, coefs []int32, shift, cut uint) {
	shift &= 31
	cut &= 31
	half := int32(1) << shift >> 1
	n := len(coefs)
	out = out[:len(x)]
	for j := n + 1; j < len(x); j++ {
		w := x[j-n-1 : j : j]
		top := w[0]
		w = w[1:]
		w = w[:len(coefs)]
		sum := half
		for i, c := range coefs {
			sum += c * (w[i] - top)
		}
		e := (x[j] - top - sum>>shift) << cut >> cut
		out[j] = e
		adapt(coefs, w, top, e, shift)
	}
}

// write writes what plan has found.
func (w *work) write(x, y []int32, c *Config) {
	n, low := len(x), w.best.low
	count := 1
	if y != nil {
		count = 2
	}
	w.bits.put(mixShift, 8)
	w.bits.put(uint64(w.best.mix), 8)
	for i := range count {
		h := &w.best.header[i]
		w.bits.put(uint64(h.shift), 8)
		w.bits.put(uint64(h.rate<<5|uint(h.order)), 8)
		for j := h.order - 1; j >= 0; j-- {
			w.bits.put(uint64(uint16(h.coefs[j])), 16)
		}
	}
	if low > 0 {
		mask := uint64(1)<<low - 1
		for i, v := range x {
			if y == nil {
				w.bits.put(uint64(v)&mask, low)
			} else {
				w.bits.put((uint64(v)&mask)<<low|uint64(y[i])&mask, 2*low)
			}
		}
	}
	width := uint(c.Bits) - low + uint(count-1)
	for i := range count {
		w.bits.residual(w.best.res[i][:n], width, c, w.best.header[i].rate)
	}
}

// cost returns the number of bits that residual would write.
func cost(x []int32, width uint, c *Config, rate4 uint) int {
	limit := uint(c.limit)
	mean := uint32(c.mean)
	rate := uint32(c.rate) * uint32(rate4) / 4
	run := uint32(0)
	total := 0
	for i := 0; i < len(x); {
		k := min(uint(bits.Len32(mean>>meanShift+3)-1), limit)
		u := uint32(x[i]<<1) ^ uint32(x[i]>>31)
		i++
		v := u - run
		m := uint32(1)<<k - 1
		if v >= maxPrefix*m {
			total += maxPrefix + int(width)
		} else {
			q := v / m
			total += int(q + 1 + uint32(k))
			if v == q*m {
				total--
			}
		}
		mean += rate*u - rate*mean>>meanShift
		if v > maxMean {
			mean = maxMean
		}
		run = 0
		if mean < quietLimit && i < len(x) {
			zeros := 0
			for i < len(x) && x[i] == 0 {
				zeros++
				i++
			}
			_, size := runCode(zeros, mean, limit)
			total += int(size)
			run, mean = 1, 0
		}
	}
	return total
}

// runCode returns the code for a number of zeros. That is less than 65535 as packets are short.
func runCode(zeros int, mean uint32, limit uint) (code uint64, size uint) {
	k := uint(bits.LeadingZeros32(mean)) - 24 + uint(mean+16)>>6
	m := (1<<k - 1) & (1<<limit - 1)
	q := uint(zeros / m)
	if q >= maxPrefix {
		return (1<<maxPrefix-1)<<16 | uint64(zeros), maxPrefix + 16
	}
	rest := uint64(zeros % m)
	if rest == 0 {
		return (1<<q - 1) << k, q + k
	}
	if q+k+1 > maxPrefix+16 {
		return (1<<maxPrefix-1)<<16 | uint64(zeros), maxPrefix + 16
	}
	return (1<<q-1)<<(k+1) | (rest + 1), q + k + 1
}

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

// bytes returns a copy.
func (w *bitWriter) bytes() []byte {
	b := append(make([]byte, 0, len(w.b)+1), w.b...)
	if w.n > 0 {
		b = append(b, byte(w.acc>>56))
	}
	return b
}

// residual writes numbers with a code that depends on the mean of those before.
func (w *bitWriter) residual(x []int32, width uint, c *Config, rate4 uint) {
	limit := uint(c.limit)
	mean := uint32(c.mean)
	rate := uint32(c.rate) * uint32(rate4) / 4
	run := uint32(0)
	for i := 0; i < len(x); {
		k := min(uint(bits.Len32(mean>>meanShift+3)-1), limit)
		u := uint32(x[i]<<1) ^ uint32(x[i]>>31)
		i++
		v := u - run
		m := uint32(1)<<k - 1
		if v >= maxPrefix*m {
			w.put((1<<maxPrefix-1)<<width|uint64(v), maxPrefix+width)
		} else {
			q := v / m
			if rest := v - q*m; rest == 0 {
				w.put((1<<q-1)<<k, uint(q)+k)
			} else {
				w.put((1<<q-1)<<(k+1)|uint64(rest+1), uint(q)+k+1)
			}
		}
		mean += rate*u - rate*mean>>meanShift
		if v > maxMean {
			mean = maxMean
		}
		run = 0
		if mean < quietLimit && i < len(x) {
			zeros := 0
			for i < len(x) && x[i] == 0 {
				zeros++
				i++
			}
			w.put(runCode(zeros, mean, limit))
			run, mean = 1, 0
		}
	}
}
