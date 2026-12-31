package opus

import (
	"math"

	"github.com/notnil/audio/internal/dct"
)

const (
	history   = 2048 // samples before a frame that concealment and the pitch filter use
	room      = 4 * history
	minPeriod = 15
)

var plans = [4]*dct.Plan{dct.New(shortBlock), dct.New(2 * shortBlock), dct.New(4 * shortBlock), dct.New(8 * shortBlock)}

var (
	threeModel  = [3]uint8{2, 1, 0}
	spreadModel = [4]uint8{25, 23, 2, 0}
	trimModel   = [11]uint8{126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0}
)

// celtFrame has what a frame says beside its coefficients.
type celtFrame struct {
	size       int // of the frame: shortBlock<<size
	start, end int // bands
	channels   int
	transient  bool

	resolution [bandCount]int
	spread     int
	coded      int // bands that have bits
	pulses     [bandCount]int
	fine       [bandCount]int
	late       [bandCount]bool // gets its next bit of energy last
	intensity  int
	dual       bool
	balance    int
	total      int // bits in 1/8
	wish       wishes

	masks [2][bandCount]uint8 // the short blocks that are not empty
}

type pitchFilter struct {
	period int
	gain   float32
	taps   int
}

// Kinds of frames, to go on from.
const (
	frameNone = iota
	frameNormal
	frameNoise
	framePeriodic
)

// celtState is what a frame needs from those before, besides the samples.
type celtState struct {
	seed       uint32
	energy     [2][bandCount]float32 // logarithms of base 2
	energy1    [2][bandCount]float32 // of the frame before
	energy2    [2][bandCount]float32
	background [2][bandCount]float32

	low [2]float32

	filter, filterBefore pitchFilter

	lost      int // short blocks in a row that were lost
	concealed int // the same, for the kind of concealment
	kind      int // of the last frame
	noPitch   bool
	unfold    bool
	period    int
	decay     [2]float32
	predictor [2][predictorOrder]float32
}

// celtDecoder decodes the frames of the transform codec, and the upper bands of frames
// that share the work with the speech codec.
type celtDecoder struct {
	channels int // of the output
	coded    int // channels of the stream
	start    int
	end      int

	celtState
	mem [2][]float32
	at  int // where the next frame starts in mem

	recording bool
	rises     []float32 // what each frame added to background, if recording

	shapes shapes
	x      [2][maxFrame]float32
	freq   [2][maxFrame]float32
	time   [maxFrame]float32
	tmp    [2 * maxFrame]float32
}

func newCELT(channels int) *celtDecoder {
	c := &celtDecoder{channels: channels, coded: channels, end: bandCount}
	for i := range channels {
		c.mem[i] = make([]float32, room+shortBlock)
	}
	c.shapes.same = channels == 1
	c.reset()
	return c
}

const silent = -28 // energy

func (c *celtDecoder) reset() {
	c.seed, c.recording = 0, false
	c.energy, c.background = [2][bandCount]float32{}, [2][bandCount]float32{}
	for i := range 2 {
		for j := range bandCount {
			c.energy1[i][j], c.energy2[i][j] = silent, silent
		}
		clear(c.mem[i])
	}
	c.at = history
	c.low = [2]float32{}
	c.filter, c.filterBefore = pitchFilter{}, pitchFilter{}
	c.lost, c.concealed, c.kind, c.noPitch, c.unfold = 0, 0, frameNone, true, false
	c.period, c.decay, c.predictor = 0, [2]float32{}, [2][predictorOrder]float32{}
}

// record starts to track how the background changes, without knowing what it is. It is the
// only part of the state that remembers more than a second.
func (c *celtDecoder) record() {
	c.recording, c.rises = true, c.rises[:0]
	for j := range c.background {
		for i := range c.background[j] {
			c.background[j][i] = float32(math.Inf(1))
		}
	}
}

// settle ends that, given what the background was at the start.
func (c *celtDecoder) settle(background *[2][bandCount]float32) {
	for j := range c.background {
		for i, v := range background[j] {
			for _, rise := range c.rises {
				v += rise
			}
			c.background[j][i] = min(v, c.background[j][i])
		}
	}
	c.recording = false
}

// advance makes room for a frame and returns where it starts in mem.
func (c *celtDecoder) advance(n int) int {
	at := c.at
	if at+n > room {
		for i := range c.channels {
			copy(c.mem[i], c.mem[i][at-history:at+shortBlock])
		}
		at = history
	}
	c.at = at + n
	return at
}

// decode adds a frame of n samples to out, or sets it. Without data it makes one up. D
// is nil if the frame is alone in data.
func (c *celtDecoder) decode(out [][]float32, n int, data []byte, d *rangeDecoder, add bool) error {
	size := 0
	for shortBlock<<uint(size) < n {
		size++
	}
	if len(data) <= 1 {
		at := c.conceal(n, size)
		c.finish(out, at, n, add)
		return nil
	}
	if c.lost == 0 {
		c.noPitch = false
	}
	if d == nil {
		d = new(rangeDecoder)
		d.init(data)
	}
	f := &celtFrame{size: size, start: c.start, end: c.end, channels: c.coded}
	c.shapes.d, c.shapes.c = d, &d.coder

	if c.coded == 1 {
		for i := range c.energy[0] {
			c.energy[0][i] = max(c.energy[0][i], c.energy[1][i])
		}
	}
	all := len(data) * 8
	tell := d.tell()
	silence := tell >= all || tell == 1 && d.flag(15)
	if silence {
		d.used += all - d.tell()
	}
	var filter pitchFilter
	if f.start == 0 && d.tell()+16 <= all && d.flag(1) {
		octave := d.uniform(6)
		filter.period = 16<<octave + int(d.bits(4+int(octave))) - 1
		filter.gain = 0.09375 * float32(d.bits(3)+1)
		if d.tell()+2 <= all {
			filter.taps = d.symbol(threeModel[:], 2)
		}
	}
	if size > 0 && d.tell()+3 <= all {
		f.transient = d.flag(3)
	}
	alone := d.tell()+3 <= all && d.flag(3)
	if !alone && c.lost != 0 {
		c.guessEnergy(f)
	}
	c.coarse(d, f, alone, all)
	f.readResolution(d, all)
	f.spread = spreadNormal
	if d.tell()+4 <= all {
		f.spread = d.symbol(spreadModel[:], 5)
	}
	reserved := f.allocate(d, all)
	for i := f.start; i < f.end; i++ {
		if b := f.fine[i]; b > 0 && d.tell()+f.channels*b <= all {
			for j := range f.channels {
				c.energy[j][i] += (float32(d.bits(b))+0.5)*float32(int(1)<<uint(14-b))/16384 - 0.5
			}
		}
	}
	f.total = all<<3 - reserved
	c.shapes.seed = c.seed
	c.shapes.run(f, &c.x)
	c.seed = c.shapes.seed
	fillIn := reserved > 0 && d.bits(1) != 0
	left := all - d.tell()
	for _, late := range []bool{false, true} {
		for i := f.start; i < f.end && left >= f.channels; i++ {
			if f.fine[i] >= 8 || f.late[i] != late {
				continue
			}
			for j := range f.channels {
				v := float32(int(1)<<uint(13-f.fine[i])) / 16384
				if d.bits(1) != 0 {
					c.energy[j][i] += 0.5 * v
				} else {
					c.energy[j][i] -= 0.5 * v
				}
				left--
			}
		}
	}
	if fillIn {
		c.fillBlocks(f)
	}
	if silence {
		for j := range f.channels {
			for i := range c.energy[j] {
				c.energy[j][i] = silent
			}
		}
	}

	at := c.advance(n)
	if c.unfold {
		c.fold(at)
	}
	c.synthesize(f, at, silence)
	for j := range c.channels {
		c.applyFilter(j, at, n, filter)
	}
	c.filterBefore, c.filter = c.filter, filter
	if size != 0 {
		c.filterBefore = filter
	}

	if f.channels == 1 {
		c.energy[1] = c.energy[0]
	}
	rise := float32(min(160, c.lost+1<<uint(size))) * 0.001
	if c.recording {
		c.rises = append(c.rises, rise)
	}
	for j := range 2 {
		if f.transient {
			for i := range c.energy1[j] {
				c.energy1[j][i] = min(c.energy1[j][i], c.energy[j][i])
			}
		} else {
			c.energy2[j] = c.energy1[j]
			c.energy1[j] = c.energy[j]
		}
		for i := range c.background[j] {
			c.background[j][i] = min(c.background[j][i]+rise, c.energy[j][i])
		}
		for i := range c.energy[j] {
			if i < f.start || i >= f.end {
				c.energy[j][i] = 0
				c.energy1[j][i], c.energy2[j][i] = silent, silent
			}
		}
	}
	c.seed = d.size
	c.finish(out, at, n, add)
	c.lost, c.concealed, c.kind, c.unfold = 0, 0, frameNormal, false
	if d.tell() > all {
		return errDamaged
	}
	return nil
}

// guessEnergy lowers the energies after a loss, so that a wrong guess is not too loud.
func (c *celtDecoder) guessEnergy(f *celtFrame) {
	missing := min(10, c.lost>>uint(f.size))
	safety := float32(0)
	switch f.size {
	case 0:
		safety = 1.5
	case 1:
		safety = 0.5
	}
	for j := range 2 {
		for i := f.start; i < f.end; i++ {
			e, e1, e2 := c.energy[j][i], c.energy1[j][i], c.energy2[j][i]
			if e < max(e1, e2) {
				slope := min(max(e1-e, 0.5*(e2-e)), 2)
				e = max(-20, e-max(0, float32(float32(1+missing)*slope)))
			} else {
				e = min(e, e1, e2)
			}
			c.energy[j][i] = e - safety
		}
	}
}

// How much of the energies before in time and frequency predicts one.
var (
	timeWeights = [4]float32{29440. / 32768, 26112. / 32768, 21248. / 32768, 16384. / 32768}
	bandWeights = [4]float32{30147. / 32768, 22282. / 32768, 12124. / 32768, 6554. / 32768}
)

const aloneWeight = 4915. / 32768

// coarse reads the energies in steps of 6 dB.
func (c *celtDecoder) coarse(d *rangeDecoder, f *celtFrame, alone bool, all int) {
	model := &energyModel[f.size][0]
	time, band := timeWeights[f.size], bandWeights[f.size]
	if alone {
		model, time, band = &energyModel[f.size][1], 0, aloneWeight
	}
	var before [2]float32
	for i := f.start; i < f.end; i++ {
		for j := range f.channels {
			v := int32(-1)
			switch left := all - d.tell(); {
			case left >= 15:
				k := 2 * min(i, 20)
				v = d.laplace(uint32(model[k])<<7, int32(model[k+1])<<6)
			case left >= 2:
				k := int32(d.symbol(threeModel[:], 2))
				v = k>>1 ^ -(k & 1)
			case left >= 1:
				if !d.flag(1) {
					v = 0
				}
			}
			q := float32(v)
			c.energy[j][i] = float32(time*max(-9, c.energy[j][i])) + before[j] + q
			before[j] += q - float32(band*q)
		}
	}
}

// resolutions says how the choices of time against frequency resolution of a frame
// change that of its bands.
var resolutions = [4][8]int8{
	{0, -1, 0, -1, 0, -1, 0, -1},
	{0, -1, 0, -2, 1, 0, 1, -1},
	{0, -2, 0, -3, 2, 0, 1, -1},
	{0, -2, 0, -3, 3, 0, 1, -1},
}

func (f *celtFrame) readResolution(d *rangeDecoder, all int) {
	log, next, table := uint(4), uint(5), 0
	if f.transient {
		log, next, table = 2, 4, 4
	}
	choice := f.size > 0 && d.tell()+int(log)+1 <= all
	if choice {
		all--
	}
	now, changed := 0, 0
	for i := f.start; i < f.end; i++ {
		if d.tell()+int(log) <= all {
			if d.flag(log) {
				now ^= 1
			}
			changed |= now
		}
		f.resolution[i] = now
		log = next
	}
	t := resolutions[f.size][table:]
	if choice && t[changed] != t[2+changed] && d.flag(1) {
		t = t[2:]
	}
	for i := f.start; i < f.end; i++ {
		f.resolution[i] = int(t[f.resolution[i]])
	}
}

// fillBlocks puts noise into the short blocks that are empty.
func (c *celtDecoder) fillBlocks(f *celtFrame) {
	seed := c.seed
	for i := f.start; i < f.end; i++ {
		width := int(bandEdges[i+1] - bandEdges[i])
		depth := (1 + f.pulses[i]) / width >> uint(f.size)
		limit := 0.5 * exp2(-0.125*float32(depth))
		norm := 1 / root(float32(width<<uint(f.size)))
		for j := range f.channels {
			e1, e2 := c.energy1[j][i], c.energy2[j][i]
			if f.channels == 1 {
				e1, e2 = max(e1, c.energy1[1][i]), max(e2, c.energy2[1][i])
			}
			change := max(0, c.energy[j][i]-min(e1, e2))
			r := 2 * exp2(-change)
			if f.size == 3 {
				r *= 1.41421356
			}
			r = min(limit, r) * norm
			x := c.x[j][int(bandEdges[i])<<uint(f.size):][:width<<uint(f.size)]
			changed := false
			for k := range 1 << uint(f.size) {
				if f.masks[j][i]>>uint(k)&1 != 0 {
					continue
				}
				for l := k; l < len(x); l += 1 << uint(f.size) {
					seed = random(seed)
					x[l] = r
					if seed&0x8000 == 0 {
						x[l] = -r
					}
				}
				changed = true
			}
			if changed {
				renormalize(x, 1)
			}
		}
	}
}

// synthesize turns the coefficients into samples.
func (c *celtDecoder) synthesize(f *celtFrame, at int, silence bool) {
	n := shortBlock << uint(f.size)
	for j := range f.channels {
		freq := c.freq[j][:n]
		if silence {
			clear(freq)
			continue
		}
		clear(freq[:int(bandEdges[f.start])<<uint(f.size)])
		clear(freq[int(bandEdges[f.end])<<uint(f.size):])
		for i := f.start; i < f.end; i++ {
			lo, hi := int(bandEdges[i])<<uint(f.size), int(bandEdges[i+1])<<uint(f.size)
			gain := exp2(min(32, c.energy[j][i]+energyMeans[i]))
			scaleTo(freq[lo:hi], c.x[j][lo:hi], -gain) // the transform turns the sign
		}
	}
	if f.channels == 2 && c.channels == 1 {
		for i := range n {
			c.freq[0][i] = 0.5 * (c.freq[0][i] + c.freq[1][i])
		}
	}
	for j := range c.channels {
		if j == 1 && f.channels == 1 {
			// The same samples follow, but the frame before may differ.
			c.transform(1, 0, f, at)
			continue
		}
		c.transform(j, j, f, at)
	}
}

func (c *celtDecoder) transform(to, from int, f *celtFrame, at int) {
	mem := c.mem[to]
	freq := &c.freq[from]
	if !f.transient {
		n := shortBlock << uint(f.size)
		plans[f.size].Transform(c.time[:n], freq[:n], c.tmp[:2*n])
		join(mem[at:], c.time[:n])
		return
	}
	blocks := 1 << uint(f.size)
	var block [shortBlock]float32
	for b := range blocks {
		for i := range block {
			block[i] = freq[(b+i*blocks)%maxFrame]
		}
		plans[0].Transform(c.time[:shortBlock], block[:], c.tmp[:2*shortBlock])
		join(mem[at+b*shortBlock:], c.time[:shortBlock])
	}
}

// join puts a block at the start of mem, where the end of the one before is. The
// samples of the block come in reverse.
func join(mem, block []float32) {
	const half = shortBlock / 2
	n := len(block)
	tail := (*[half]float32)(mem)
	last := (*[half]float32)(block[n-half:])
	next := (*[half]float32)(mem[half:])
	for i := range half {
		u, v := tail[i], last[i]
		a, b := window[i], window[shortBlock-1-i]
		tail[i] = float32(u*b) - float32(v*a)
		next[half-1-i] = float32(u*a) + float32(v*b)
	}
	reverse(mem[shortBlock:n+half], block[:n-half])
}

var filterTaps = [3][3]float32{
	{0.3066406250, 0.2170410156, 0.1296386719},
	{0.4638671875, 0.2680664062, 0},
	{0.7998046875, 0.1000976562, 0},
}

func (p pitchFilter) weights() [3]float32 {
	t := filterTaps[p.taps]
	return [3]float32{p.gain * t[0], p.gain * t[1], p.gain * t[2]}
}

// applyFilter raises the harmonics of the pitch, with a smooth change to a new filter
// after the first short block.
func (c *celtDecoder) applyFilter(j, at, n int, next pitchFilter) {
	c.filter.period = max(c.filter.period, minPeriod)
	c.filterBefore.period = max(c.filterBefore.period, minPeriod)
	comb(c.mem[j], c.mem[j], at, at, shortBlock, c.filterBefore, c.filter, true)
	if n > shortBlock {
		comb(c.mem[j], c.mem[j], at+shortBlock, at+shortBlock, n-shortBlock, c.filter, next, true)
	}
}

// comb filters n samples of src from position at. With smooth it goes from the filter
// before to the next one within a short block.
func comb(dst, src []float32, to, at, n int, before, next pitchFilter, smooth bool) {
	if before.gain == 0 && next.gain == 0 {
		if &dst[to] != &src[at] {
			copy(dst[to:to+n], src[at:at+n])
		}
		return
	}
	p0, p1 := max(before.period, minPeriod), max(next.period, minPeriod)
	a, b := before.weights(), next.weights()
	i := 0
	if smooth && (before.gain != next.gain || p0 != p1 || before.taps != next.taps) {
		for ; i < shortBlock; i++ {
			f := float32(window[i] * window[i])
			g := 1 - f
			u, v := src[at+i-p0-2:][:5], src[at+i-p1-2:][:5]
			dst[to+i] = src[at+i] +
				float32(float32(g*a[0])*u[2]) + float32(float32(g*a[1])*(u[3]+u[1])) + float32(float32(g*a[2])*(u[4]+u[0])) +
				float32(float32(f*b[0])*v[2]) + float32(float32(f*b[1])*(v[3]+v[1])) + float32(float32(f*b[2])*(v[4]+v[0]))
		}
	}
	if next.gain == 0 {
		if &dst[to] != &src[at] {
			copy(dst[to+i:to+n], src[at+i:at+n])
		}
		return
	}
	combSteady(dst[to+i:to+n], src[at+i-p1-2:at+n], p1, &b)
}

func combSteadyGo(dst, src []float32, period int, w *[3]float32, i int) {
	for ; i < len(dst); i++ {
		v := src[i:][:5]
		dst[i] = src[i+period+2] + float32(w[0]*v[2]) + float32(w[1]*(v[3]+v[1])) + float32(w[2]*(v[4]+v[0]))
	}
}

// finish undoes the emphasis of high frequencies.
func (c *celtDecoder) finish(out [][]float32, at, n int, add bool) {
	var dst [2][]float32
	for j := range c.channels {
		dst[j] = out[j][:n]
		if add {
			dst[j] = c.tmp[j*n:][:n]
		}
	}
	if c.channels == 1 {
		lower(dst[0], c.mem[0][at:], &c.low)
	} else {
		lowerPair(dst[0], dst[1], c.mem[0][at:], c.mem[1][at:], &c.low)
	}
	if add {
		for j := range c.channels {
			addTo(out[j][:n], dst[j])
		}
	}
}

const (
	emphasis = 0.85000610
	tiny     = 1e-30 // keeps silence from becoming denormal numbers, which are slow
)

func lower(dst, src []float32, low *[2]float32) {
	m := low[0]
	src = src[:len(dst)]
	for i, v := range src {
		v = v + tiny + m
		m = float32(emphasis * v)
		dst[i] = v * (1. / 32768)
	}
	low[0] = m
}

// lowerPair does both channels at once, since each value has to wait for the one before.
func lowerPair(dst0, dst1, src0, src1 []float32, low *[2]float32) {
	n := len(dst0)
	dst1, src0, src1 = dst1[:n], src0[:n], src1[:n]
	m0, m1 := low[0], low[1]
	for i := range dst0 {
		v0, v1 := src0[i]+tiny+m0, src1[i]+tiny+m1
		m0, m1 = float32(emphasis*v0), float32(emphasis*v1)
		dst0[i], dst1[i] = v0*(1./32768), v1*(1./32768)
	}
	low[0], low[1] = m0, m1
}

// exp2 returns 2 to the power of x, the same on all processors.
func exp2(x float32) float32 {
	k := math.Floor(float64(x) + 0.5)
	f := float64((float64(x) - k) * math.Ln2)
	v := 1. / 40320
	for _, w := range [...]float64{1. / 5040, 1. / 720, 1. / 120, 1. / 24, 1. / 6, 1. / 2, 1, 1} {
		v = float64(v*f) + w
	}
	return float32(v * math.Float64frombits(uint64(1023+int64(max(-1000, k)))<<52))
}
