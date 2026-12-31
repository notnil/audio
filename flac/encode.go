package flac

import (
	"encoding/binary"
	"math"
	"math/bits"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/lpc"
)

// settings is what an effort stands for.
type settings struct {
	order      int  // the largest order of predictors, or 0 for the fixed ones
	windows    int  // how many ways to weigh the samples
	tries      int  // how many orders to try for each window
	partitions int  // the largest order of Rice partitions
	allStereo  bool // compress both forms of stereo instead of estimating
	exactRice  bool // count the bits for each parameter instead of estimating
	precisions bool // try less exact coefficients
	split      bool // choose the size of blocks
}

var efforts = [10]settings{
	1: {partitions: 4},
	2: {partitions: 5, exactRice: true, allStereo: true},
	3: {order: 8, windows: 1, tries: 1, partitions: 5, exactRice: true},
	4: {order: 8, windows: 1, tries: 1, partitions: 6, exactRice: true, allStereo: true},
	5: {order: 12, windows: 1, tries: 1, partitions: 6, exactRice: true, allStereo: true},
	6: {order: 12, windows: 3, tries: 1, partitions: 6, exactRice: true, allStereo: true},
	7: {order: 12, windows: 6, tries: 1, partitions: 8, exactRice: true, allStereo: true},
	8: {order: 12, windows: 6, tries: 2, partitions: 8, exactRice: true, allStereo: true, precisions: true},
	9: {order: 12, windows: 6, tries: 2, partitions: 8, exactRice: true, allStereo: true, precisions: true, split: true},
}

const maxPartitions = 1 << 8

// lead is the number of zeros in front of windowed samples. The vector code reads
// a few more than the largest order.
const lead = maxOrder + 8

// subframe is a way to store the samples of a channel.
type subframe struct {
	kind      int
	order     int
	size      uint // of the samples in bits, without the wasted ones
	wasted    uint
	coefs     [maxOrder]int32
	precision uint
	shift     uint
	rice      ricePlan
	cost      int // bits
	res       []int32
}

// silent takes the place of the parameter for a partition of zeros, which is stored as numbers of no bits.
const silent = 0xff

// ricePlan is how to split a residual into partitions.
type ricePlan struct {
	order  int
	wide   bool // the parameters have five bits
	params [maxPartitions]uint8
	cost   int
}

// signal is a channel to compress, or the sum or difference of two.
type signal struct {
	x        []int32
	shifted  []int32 // memory for x without the wasted bits
	size     uint
	wasted   uint
	constant bool
	tooLarge bool // there are samples that do not fit the size
	best     subframe
	analyzed bool
	done     bool
	orders   int // of the predictors for the first window
	coefs    [maxOrder][maxOrder]float64
	errs     [maxOrder + 1]float64
	fixed    [5]uint64
	estimate float64
	sounding int // samples from the first to the last one that is not zero
}

// encoder compresses blocks. Each goroutine has its own.
type encoder struct {
	settings
	n        int         // the size of the current block
	windows  [][]float64 // for it
	others   map[int][][]float64
	flat     []float64  // windowed samples, behind maxOrder zeros
	signals  [10]signal // the channels, or left, right, middle and side
	try      subframe
	spare    [2][]int32 // for middle and side
	sums     [4][maxPartitions]uint64
	plan     ricePlan
	coefs    [maxOrder][maxOrder]float64
	errs     [maxOrder + 1]float64
	out      bitWriter
	tooLarge bool // a channel had samples that do not fit their size
}

// setSize makes the windows for a block size.
func (e *encoder) setSize(n int) {
	if e.n == n {
		return
	}
	e.n = n
	if k := lead + (n+3)&^3; len(e.flat) < k {
		e.flat = make([]float64, k)
	}
	if w, ok := e.others[n]; ok {
		e.windows = w
		return
	}
	e.windows = nil
	add := func(w []float64) { e.windows = append(e.windows, w) }
	if e.settings.windows > 0 && n >= 32 {
		add(window(n, 0, n, 0.5))
		if e.settings.windows >= 3 {
			// The halves find what only a part of the block has.
			add(window(n, 0, n/2, 0.25))
			add(window(n, n/2, n, 0.25))
		}
		if e.settings.windows >= 6 {
			third := n / 3
			add(window(n, 0, third, 0.2))
			add(window(n, third, 2*third, 0.2))
			add(window(n, 2*third, n, 0.2))
			add(hollow(n, 0, third, 0.2))
			add(hollow(n, third, 2*third, 0.2))
			add(hollow(n, 2*third, n, 0.2))
		}
	}
	if e.others == nil || len(e.others) > 32 {
		e.others = map[int][][]float64{}
	}
	e.others[n] = e.windows
}

// settingsFor returns what an effort stands for at a sample rate.
func settingsFor(effort, rate int) settings {
	s := efforts[effort]
	if rate > 48000 && effort >= 8 {
		// Players must handle such large orders only at high rates.
		s.order = maxOrder
	}
	return s
}

// blockSize returns the number of samples that are compressed together.
func blockSize(effort, rate int) int {
	if efforts[effort].split && rate > 48000 {
		return 16384
	}
	return 4096
}

// smallestBlock is the size below which blocks are not split.
const smallestBlock = 1024

// block compresses a block that starts at a sample. All blocks but the last one
// have the full size.
func (e *encoder) block(g *group, x [][]int32, f *audio.Format, start int64, full int) {
	if !e.split {
		g.add(e.frame(x, f, uint64(start/int64(full)), false), len(x[0]))
		return
	}
	e.halves(g, x, f, start, bits.Len64(uint64(len(x[0])/smallestBlock)))
}

// halves compresses a block as a whole and in two halves, and adds what is
// smaller.
func (e *encoder) halves(g *group, x [][]int32, f *audio.Format, start int64, depth int) {
	n := len(x[0])
	whole := e.frame(x, f, uint64(start), true)
	if n < 2*smallestBlock || depth <= 1 {
		g.add(whole, n)
		return
	}
	whole = slices.Clone(whole)
	before, size := *g, len(g.b)
	var channels [8][]int32
	half := channels[:len(x)]
	for c := range x {
		half[c] = x[c][:n/2]
	}
	e.halves(g, half, f, start, depth-1)
	if len(g.b)-size < len(whole) {
		for c := range x {
			half[c] = x[c][n/2:]
		}
		e.halves(g, half, f, start+int64(n/2), depth-1)
		if len(g.b)-size < len(whole) {
			return
		}
	}
	before.b = g.b[:size]
	*g = before
	g.add(whole, n)
}

// frame compresses a block and returns the frame, which is valid until the next
// call. All channels have the same length. The number is that of the first
// sample if variable is set, and otherwise that of the frame.
func (e *encoder) frame(x [][]int32, f *audio.Format, number uint64, variable bool) []byte {
	mode := e.choose(x, f)
	for c := range x {
		e.tooLarge = e.tooLarge || e.signals[c].tooLarge
	}
	e.write(x, f, number, variable, mode)
	return e.out.b
}

// choose fills the signals with the best way to store each, and returns how the
// channels depend on each other.
func (e *encoder) choose(x [][]int32, f *audio.Format) (mode byte) {
	n := len(x[0])
	e.setSize(n)
	for c := range x {
		e.signals[c].set(x[c], uint(f.Bits))
	}
	if len(x) != 2 || f.Bits > 31 {
		for c := range x {
			e.compress(&e.signals[c])
		}
		return independent
	}
	for i := range e.spare {
		e.spare[i] = slices.Grow(e.spare[i][:0], n)[:n]
	}
	split(e.spare[0], e.spare[1], x[0], x[1])
	e.signals[2].set(e.spare[0], uint(f.Bits))
	e.signals[3].set(e.spare[1], uint(f.Bits)+1)
	var cost [4]float64
	for i := range cost {
		s := &e.signals[i]
		if e.allStereo {
			e.compress(s)
			cost[i] = float64(s.best.cost)
		} else {
			e.analyze(s)
			cost[i] = s.estimate
		}
	}
	sums := [4]float64{
		independent: cost[0] + cost[1],
		leftSide:    cost[0] + cost[3],
		rightSide:   cost[3] + cost[1],
		midSide:     cost[2] + cost[3],
	}
	for m, v := range sums {
		if v < sums[mode] {
			mode = byte(m)
		}
	}
	a, b := e.pair(mode)
	e.compress(a)
	e.compress(b)
	return mode
}

// pair returns the two signals that a mode of stereo stores.
func (e *encoder) pair(mode byte) (a, b *signal) {
	switch mode {
	case leftSide:
		return &e.signals[0], &e.signals[3]
	case rightSide:
		return &e.signals[3], &e.signals[1]
	case midSide:
		return &e.signals[2], &e.signals[3]
	}
	return &e.signals[0], &e.signals[1]
}

func splitGo(mid, side, l, r []int32) {
	mid, side, r = mid[:len(l)], side[:len(l)], r[:len(l)]
	for i, a := range l {
		b := r[i]
		mid[i], side[i] = (a+b)>>1, a-b
	}
}

func (s *signal) set(x []int32, size uint) {
	s.x, s.size, s.wasted, s.done, s.analyzed = x, size, 0, false, false
	all, diff, used := usedBits(x)
	s.tooLarge = bits.Len32(uint32(used)) >= int(size)
	s.constant = diff == 0
	if s.constant || all&1 != 0 {
		return
	}
	// The lower bits are zero in all samples, so leave them out.
	s.wasted = uint(bits.TrailingZeros32(uint32(all)))
	s.size -= min(s.wasted, size-1)
	s.shifted = slices.Grow(s.shifted[:0], len(x))[:len(x)]
	for i, v := range x {
		s.shifted[i] = v >> (s.wasted & 31)
	}
	s.x = s.shifted
}

// usedBitsGo returns which bits occur in the samples, which ones differ from the
// first sample, and which ones the size of a sample takes, without the sign.
func usedBitsGo(x []int32) (all, diff, size int32) {
	for _, v := range x {
		all |= v
		diff |= v ^ x[0]
		size |= v ^ v>>31
	}
	return
}

// analyze estimates the size of a signal.
func (e *encoder) analyze(s *signal) {
	if s.analyzed {
		return
	}
	s.analyzed = true
	n := len(s.x)
	if s.constant {
		s.estimate = float64(s.size)
		return
	}
	from, to := 0, n
	for s.x[from] == 0 {
		from++
	}
	for s.x[to-1] == 0 {
		to--
	}
	n = to - from // zeros at the ends take almost no bits
	s.sounding = n
	s.fixed = fixedSums(s.x, s.size)
	least := math.Inf(1)
	for _, v := range s.fixed {
		// The mean of the absolute values gives the parameter of the codes.
		least = min(least, log2(max(float64(v)*math.Ln2/float64(n), 1./4))*float64(n))
	}
	s.orders = 0
	if len(e.windows) > 0 {
		s.orders = e.predictors(s.x, 0, &s.coefs, &s.errs)
		if o := bestOrder(s); o > 0 {
			least = min(least, expectedBits(s.errs[o], n)+float64(o)*float64(coefBits(s.size, len(s.x))))
		}
	}
	s.estimate = least + 1.5*float64(n)
}

// predictors finds the predictors for a window.
func (e *encoder) predictors(x []int32, w int, coefs *[maxOrder][maxOrder]float64, errs *[maxOrder + 1]float64) int {
	flat := e.flat[:lead+(len(x)+3)&^3]
	clear(flat[lead+len(x):])
	applyWindow(flat[lead:][:len(x)], x, e.windows[w])
	order := min(e.order, len(x)-1)
	var r [maxOrder + 1]float64
	lpc.Correlate(r[:order+1], flat, lead)
	if r[0] == 0 {
		return 0
	}
	// A little noise keeps the predictors stable.
	r[0] += r[0] * 1e-10
	return levinson(r[:order+1], coefs, errs)
}

func bestOrder(s *signal) int {
	return bestOf(&s.errs, s.orders, s.sounding, float64(coefBits(s.size, len(s.x))+s.size), nil)
}

// bestOf returns the order with the smallest expected size. Used orders are left
// out.
func bestOf(errs *[maxOrder + 1]float64, orders, n int, perOrder float64, used *[maxOrder + 1]bool) int {
	best, least := 0, math.Inf(1)
	for o := 1; o <= orders; o++ {
		if used != nil && used[o] {
			continue
		}
		if b := expectedBits(errs[o], max(n-o, 1)) + float64(o)*perOrder; b < least {
			best, least = o, b
		}
	}
	return best
}

// compress finds the best way to store a signal.
func (e *encoder) compress(s *signal) {
	if s.done {
		return
	}
	s.done = true
	n := len(s.x)
	b := &s.best
	head := 8 + int(s.wasted)
	b.size, b.wasted = s.size, s.wasted
	if s.constant {
		b.kind, b.order, b.wasted, b.cost = kindConstant, 0, 0, 8+int(s.size)
		return
	}
	b.kind, b.order, b.cost = kindVerbatim, 0, head+n*int(s.size)
	if n < 8 {
		return
	}
	e.analyze(s)
	e.tryFixed(s)
	if len(e.windows) == 0 {
		return
	}
	precision := coefBits(s.size, n)
	for w := range e.windows {
		coefs, errs, orders := &s.coefs, &s.errs, s.orders
		if w > 0 {
			coefs, errs = &e.coefs, &e.errs
			orders = e.predictors(s.x, w, coefs, errs)
		}
		var used [maxOrder + 1]bool
		for range e.tries {
			o := bestOf(errs, orders, s.sounding, float64(precision+s.size), &used)
			if o == 0 {
				break
			}
			used[o] = true
			c := coefs[o-1][:o]
			e.tryLPC(s, c, raise(c, precision, errs[0], errs[o], s.sounding))
		}
	}
	if e.precisions && b.kind == kindLPC {
		e.tryPrecisions(s)
	}
}

// keep makes the way that was tried the best one if it is smaller.
func (e *encoder) keep(s *signal) bool {
	t, b := &e.try, &s.best
	t.size, t.wasted = s.size, s.wasted
	t.cost = 8 + int(s.wasted) + t.order*int(s.size) + 6 + t.rice.cost
	if t.kind == kindLPC {
		t.cost += 9 + t.order*int(t.precision)
	}
	if t.cost < b.cost {
		*t, *b = *b, *t
		return true
	}
	return false
}

func (e *encoder) residual(s *signal) []int32 {
	n := len(s.x)
	if cap(e.try.res) < n {
		e.try.res = make([]int32, n)
	}
	e.try.res = e.try.res[:n]
	return e.try.res
}

func (e *encoder) tryFixed(s *signal) {
	order := 0
	for i, v := range s.fixed {
		if v < s.fixed[order] {
			order = i
		}
	}
	n := s.sounding
	if len(e.windows) > 0 {
		// Skip it if another predictor will be much better.
		if o := bestOrder(s); o > 0 {
			m := float64(s.fixed[order]) * math.Ln2 / float64(n)
			if log2(max(m, 1./4))*float64(n) > 1.03*expectedBits(s.errs[o], n)+float64(o)*float64(coefBits(s.size, len(s.x)))+200 {
				return
			}
		}
	}
	res := e.residual(s)
	t := &e.try
	t.kind, t.order = kindFixed, order
	if order == 0 {
		copy(res, s.x)
	} else if s.size+uint(order) <= 31 {
		predict(res, s.x, fixedCoefs[order][:order], 0, s.size)
	} else if !predictChecked(res, s.x, fixedCoefs[order][:order], 0) {
		return
	}
	e.plan1(res, order)
	e.keep(s)
}

func (e *encoder) tryLPC(s *signal, c []float64, precision uint) bool {
	t := &e.try
	res := e.residual(s)
	shift, ok := quantize(t.coefs[:len(c)], c, precision)
	if !ok {
		return false
	}
	t.kind, t.order, t.precision, t.shift = kindLPC, len(c), precision, shift
	if ok, _ := fits(t.coefs[:len(c)], shift, s.size); ok {
		predict(res, s.x, t.coefs[:len(c)], shift, s.size)
	} else if !predictChecked(res, s.x, t.coefs[:len(c)], shift) {
		return false
	}
	e.plan1(res, len(c))
	return e.keep(s)
}

// tryPrecisions stores the coefficients of the best predictor with fewer bits as
// long as that helps.
func (e *encoder) tryPrecisions(s *signal) {
	var c [maxOrder]float64
	b := &s.best
	order := b.order
	for i, v := range b.coefs[:order] {
		c[i] = float64(v) / float64(uint32(1)<<b.shift)
	}
	worse := 0
	for p := b.precision - 1; p >= 5 && worse < 2; p-- {
		if e.tryLPC(s, c[:order], p) {
			worse = 0
		} else {
			worse++
		}
	}
}

// plan1 finds the best partitions for a residual.
func (e *encoder) plan1(res []int32, order int) {
	n := len(res)
	most := min(e.partitions, bits.TrailingZeros(uint(n)))
	for most > 0 && n>>most <= order {
		most--
	}
	count := 1 << most
	foldSums(e.sums[0][:count], res, n>>most, order)
	best := &e.try.rice
	best.cost = math.MaxInt

	// With exact sums for the parameters around the best one of the whole block,
	// those of the others are still estimated.
	first, exact := uint(0), 0
	if e.exactRice {
		var total uint64
		for _, v := range e.sums[0][:count] {
			total += v
		}
		k := riceParam(total, n-order)
		first, exact = max(k, 2)-1, len(e.sums)-1
		for i := range exact {
			foldShiftSums(e.sums[i+1][:count], res, n>>most, order, first+uint(i))
		}
	}
	for p := most; ; p-- {
		plan := &e.plan
		plan.order, plan.wide, plan.cost = p, false, 0
		size := n >> p
		for i := range 1 << p {
			m := size
			if i == 0 {
				m -= order
			}
			sum := e.sums[0][i]
			k := riceParam(sum, m)
			cost := riceCost(sum, m, k)
			if exact > 0 {
				k, cost = e.bestParam(i, m, first, exact, k, cost)
			}
			if k > 14 {
				plan.wide = true
			}
			if sum == 0 && m > 5 {
				k, cost = silent, 5
			}
			plan.params[i] = uint8(k)
			plan.cost += cost + 4
		}
		if plan.wide {
			plan.cost += 1 << p
		}
		if plan.cost < best.cost {
			*best, *plan = *plan, *best
		}
		if p == 0 {
			break
		}
		for s := range e.sums[:exact+1] {
			t := &e.sums[s]
			for i := range 1 << (p - 1) {
				t[i] = t[2*i] + t[2*i+1]
			}
		}
	}
}

// bestParam compares the parameters whose sums are exact with the estimate k,
// which counts only if it is not one of them.
func (e *encoder) bestParam(i, m int, first uint, exact int, k uint, cost int) (uint, int) {
	last := first + uint(exact) - 1
	if k >= first && k <= last {
		cost = math.MaxInt
	}
	if k == 0 {
		cost = m + int(e.sums[0][i])
	}
	for j := range exact {
		if c := m*int(first+uint(j)+1) + int(e.sums[j+1][i]); c < cost {
			k, cost = first+uint(j), c
		}
	}
	return k, cost
}

// riceParam returns the best parameter for n values with a sum.
func riceParam(sum uint64, n int) uint {
	if n <= 0 || sum <= uint64(n) {
		return 0
	}
	// Half of the numbers should have only the one that ends the zeros.
	mean := sum * 45 / (uint64(n) << 6)
	k := uint(bits.Len64(mean))
	return min(k, 30)
}

// riceCost estimates the bits that codes with a parameter take.
func riceCost(sum uint64, n int, k uint) int {
	if k == 0 {
		return n + int(sum)
	}
	// The lower bits that the codes store as they are have a mean of half their
	// range.
	lower := uint64(n) * (1<<k - 1) >> 1
	if sum > lower {
		return n*int(k+1) + int((sum-lower)>>k)
	}
	return n * int(k+1)
}

// write makes a frame of the signals.
func (e *encoder) write(x [][]int32, f *audio.Format, number uint64, variable bool, mode byte) {
	w := &e.out
	w.reset()
	w.b = appendHeader(w.b, f, len(x[0]), number, variable, mode)
	if mode == independent {
		for c := range x {
			e.writeSignal(&e.signals[c])
		}
	} else {
		a, b := e.pair(mode)
		e.writeSignal(a)
		e.writeSignal(b)
	}
	w.flush()
	w.b = binary.BigEndian.AppendUint16(w.b, crc16(0, w.b))
}

// appendHeader writes the header of a frame.
func appendHeader(b []byte, f *audio.Format, n int, number uint64, variable bool, mode byte) []byte {
	start := len(b)
	b = append(b, 0xff, 0xf8, 0, 0)
	if variable {
		b[start+1] = 0xf9
	}
	// The number in an extended form of UTF-8.
	if number < 0x80 {
		b = append(b, byte(number))
	} else {
		more := 1
		for number>>(6*more+6-more) != 0 {
			more++
		}
		b = append(b, byte(uint(0xff00)>>(more+1))|byte(number>>(6*more)))
		for i := more - 1; i >= 0; i-- {
			b = append(b, byte(number>>(6*i))&0x3f|0x80)
		}
	}
	size := byte(0)
	switch {
	case n == 192:
		size = 1
	case n >= 256 && n <= 32768 && n&(n-1) == 0:
		size = byte(bits.Len(uint(n))) - 1
	case n >= 576 && n <= 4608 && n%576 == 0 && n/576&(n/576-1) == 0:
		size = byte(bits.Len(uint(n/576))) + 1
	case n <= 256:
		size = 6
		b = append(b, byte(n-1))
	default:
		size = 7
		b = binary.BigEndian.AppendUint16(b, uint16(n-1))
	}
	rate := byte(0)
	if i := slices.Index(sampleRates[1:], f.SampleRate); i >= 0 {
		rate = byte(i + 1)
	} else if f.SampleRate%1000 == 0 && f.SampleRate < 256000 {
		rate = 12
		b = append(b, byte(f.SampleRate/1000))
	} else if f.SampleRate < 1<<16 {
		rate = 13
		b = binary.BigEndian.AppendUint16(b, uint16(f.SampleRate))
	} else if f.SampleRate%10 == 0 && f.SampleRate < 10<<16 {
		rate = 14
		b = binary.BigEndian.AppendUint16(b, uint16(f.SampleRate/10))
	}
	b[start+2] = size<<4 | rate
	channels := byte(f.Channels - 1)
	if mode != independent {
		channels = mode + 7
	}
	b[start+3] = channels << 4
	if i := slices.Index(sampleSizes[1:], f.Bits); i >= 0 {
		b[start+3] |= byte(i+1) << 1
	}
	return append(b, crc8(b[start:]))
}

func (e *encoder) writeSignal(s *signal) {
	w, b := &e.out, &s.best
	kind := b.kind
	switch kind {
	case kindFixed:
		kind += b.order
	case kindLPC:
		kind += b.order - 1
	}
	if b.wasted > 0 {
		w.put(uint64(kind)<<1|1, 8)
		w.put(1, b.wasted)
	} else {
		w.put(uint64(kind)<<1, 8)
	}
	mask := uint64(1)<<b.size - 1
	switch b.kind {
	case kindConstant:
		w.put(uint64(s.x[0])&mask, b.size)
		return
	case kindVerbatim:
		for _, v := range s.x {
			w.put(uint64(v)&mask, b.size)
		}
		return
	}
	for _, v := range s.x[:b.order] {
		w.put(uint64(v)&mask, b.size)
	}
	if b.kind == kindLPC {
		w.put(uint64(b.precision-1), 4)
		w.put(uint64(b.shift), 5)
		for _, c := range b.coefs[:b.order] {
			w.put(uint64(c)&(1<<b.precision-1), b.precision)
		}
	}
	r := &b.rice
	size := uint(4)
	if r.wide {
		size = 5
	}
	w.put(uint64(size-4), 2)
	w.put(uint64(r.order), 4)
	lo := b.order
	part := len(s.x) >> r.order
	for i, k := range r.params[:1<<r.order] {
		hi := (i + 1) * part
		if k == silent {
			w.put(1<<size-1, size)
			w.put(0, 5)
		} else {
			w.put(uint64(k), size)
			w.rice(b.res[lo:hi], uint(k))
		}
		lo = hi
	}
}
