package opus

import "math"

// detector tells speech from noise, by how much louder than the background each of four
// bands is.
type detector struct {
	bands    [3][2]int32
	last     int32
	energies [4]int32
	ratios   [4]int32 // smoothed
	noise    [4]int32
	inverse  [4]int32 // of noise
	frames   int32
}

func (d *detector) reset() {
	*d = detector{frames: 15}
	for i := range d.noise {
		d.noise[i] = 100 * noiseBias(i)
		d.inverse[i] = math.MaxInt32 / d.noise[i]
		d.ratios[i] = 100 * 256
	}
}

func noiseBias(band int) int32 { return 50 / int32(band+1) }

// splitBand splits x into the lower and the upper half of the band.
func splitBand(low, high, x []int16, state *[2]int32) {
	s0, s1 := state[0], state[1]
	for i := range len(x) / 2 {
		v := int32(x[2*i]) << 10
		y := v - s0
		y += mulWB(y, -24290)
		a := s0 + y
		s0 = v + y
		v = int32(x[2*i+1]) << 10
		y = mulWB(v-s1, 5394<<1)
		b := s1 + y
		s1 = v + y
		low[i] = int16(clamp16(round(b+a, 11)))
		high[i] = int16(clamp16(round(b-a, 11)))
	}
	state[0], state[1] = s0, s1
}

// listen sets activity, tilt and quality of a frame.
func (v *voiceEncoder) listen(in []int16) {
	d := &v.detector
	n := len(in)
	var x [maxSpeech / 2]int16
	var bands [4][]int16
	var space [maxSpeech]int16
	bands[3] = space[:n/2]
	bands[2] = space[n/2:][:n/4]
	bands[1] = space[n/2+n/4:][:n/8]
	splitBand(x[:], bands[3], in, &d.bands[0])
	splitBand(x[:], bands[2], x[:n/2], &d.bands[1])
	splitBand(x[:], bands[1], x[:n/4], &d.bands[2])
	bands[0] = x[:n/8]
	last := d.last
	for i, s := range bands[0] {
		s >>= 1
		bands[0][i] = s - int16(last)
		last = int32(s)
	}
	d.last = last

	var energies [4]int32
	for b, x := range bands {
		energies[b] = d.energies[b]
		n := len(x) / 4
		sum := int32(0)
		for i := range 4 {
			sum = 0
			for _, s := range x[i*n:][:n] {
				s := int32(s >> 3)
				sum += s * s
			}
			if i < 3 {
				energies[b] = addPositive(energies[b], sum)
			} else {
				energies[b] = addPositive(energies[b], sum>>1)
			}
		}
		d.energies[b] = sum
	}
	d.follow(&energies)

	var ratios [4]int32
	sum, tilt := int32(0), int32(0)
	for b, e := range energies {
		speech := e - d.noise[b]
		if speech <= 0 {
			ratios[b] = 256
			continue
		}
		if uint32(e)&0xff800000 == 0 {
			ratios[b] = e << 8 / (d.noise[b] + 1)
		} else {
			ratios[b] = e / (d.noise[b]>>8 + 1)
		}
		r := logarithm(ratios[b]) - 8*128
		sum += mulBB(r, r)
		if speech < 1<<20 {
			r = mulWB(roughRoot(speech)<<6, r)
		}
		tilt += mulWB([4]int32{30000, 6000, -12000, -12000}[b], r)
	}
	level := int32(int16(3 * roughRoot(sum/4)))
	activity := sigmoid(mulWB(45000, level) - 128)
	v.tilt = (sigmoid(tilt) - 16384) << 1

	speech := int32(0)
	for b, e := range energies {
		speech += int32(b+1) * ((e - d.noise[b]) >> 4)
	}
	if n == 20*v.rate {
		speech >>= 1
	}
	if speech <= 0 {
		activity >>= 1
	} else if speech < 16384 {
		activity = mulWB(32768+roughRoot(speech<<16), activity)
	}
	v.activity = min(activity>>7, 255)

	smooth := mulWB(4096, mulWB(activity, activity))
	if n == 10*v.rate {
		smooth >>= 1
	}
	for b := range ratios {
		d.ratios[b] += mulWB(ratios[b]-d.ratios[b], smooth)
		r := 3 * (logarithm(d.ratios[b]) - 8*128)
		v.quality[b] = sigmoid((r - 16*128) >> 4)
	}
}

// follow updates the level of the background noise.
func (d *detector) follow(energies *[4]int32) {
	least := int32(0)
	if d.frames < 1000 {
		least = 32767 / (d.frames>>4 + 1)
		d.frames++
	}
	for b, e := range energies {
		noise := d.noise[b]
		e = addPositive(e, noiseBias(b))
		inv := math.MaxInt32 / e
		weight := int32(1024)
		if e > noise<<3 {
			weight >>= 3
		} else if e >= noise {
			weight = mulWB(mulWW(inv, noise), weight<<1)
		}
		weight = max(weight, least)
		d.inverse[b] += mulWB(inv-d.inverse[b], weight)
		d.noise[b] = min(math.MaxInt32/d.inverse[b], 1<<24-1)
	}
}

// lowpass takes the high frequencies away step by step before the sampling rate changes,
// and gives them back afterwards.
type lowpass struct {
	state [2]int32
	frame int32 // of the change
	mode  int32 // 0 if off
	rate  int   // from before a reset
}

const changeFrames = 256

func (l *lowpass) run(x []int16) {
	if l.mode == 0 {
		return
	}
	b := [5][3]int32{{250767114, 501534038, 250767114}, {209867381, 419732057, 209867381},
		{170987846, 341967853, 170987846}, {131531482, 263046905, 131531482}, {89306658, 178584282, 89306658}}
	a := [5][2]int32{{506393414, 239854379}, {411067935, 169683996}, {306733530, 116694253},
		{185807084, 77959395}, {35497197, 57401098}}
	f := (changeFrames - l.frame) << 10
	k := f >> 16
	f -= k << 16
	bk, ak := b[k], a[k]
	if k < 4 && f > 0 {
		between := func(x, y int32) int32 {
			if f < 32768 {
				return x + mulWB(y-x, f)
			}
			return y + mulWB(y-x, f-65536)
		}
		for i, v := range b[k+1] {
			bk[i] = between(bk[i], v)
		}
		for i, v := range a[k+1] {
			ak[i] = between(ak[i], v)
		}
	}
	l.frame = min(max(l.frame+l.mode, 0), changeFrames)

	low0, high0 := -ak[0]&0x3fff, -ak[0]>>14
	low1, high1 := -ak[1]&0x3fff, -ak[1]>>14
	s := &l.state
	for i, v := range x {
		v := int32(v)
		out := (s[0] + mulWB(bk[0], v)) << 2
		s[0] = s[1] + round(mulWB(out, low0), 14) + mulWB(out, high0) + mulWB(bk[1], v)
		s[1] = round(mulWB(out, low1), 14) + mulWB(out, high1) + mulWB(bk[2], v)
		x[i] = int16(clamp16((out + 1<<14 - 1) >> 14))
	}
}

// downsampler turns samples at 48 kHz into speech.
type downsampler struct {
	rate   int
	low    [2]int32
	last   [36]int32
	before [18]int16
}

func (d *downsampler) init(rate int) { *d = downsampler{rate: rate} }

func (d *downsampler) run(out, in []int16) {
	delay := [...]int{8: 18, 12: 10, 16: 12}[d.rate]
	step := 48 / d.rate
	c := &downFilters[min(step-3, 2)]
	for len(in) > 0 {
		n := min(len(in), 480)
		var x [480 + 36]int32
		copy(x[:], d.last[:])
		s0, s1 := d.low[0], d.low[1]
		add := func(x []int32, in []int16) {
			for i, v := range in {
				y := s0 + int32(v)<<8
				x[i] = y
				y <<= 2
				s0 = s1 + mulWB(y, c[0])
				s1 = mulWB(y, c[1])
			}
		}
		add(x[36:], d.before[:delay])
		add(x[36+delay:], in[:n-delay])
		copy(d.before[:], in[n-delay:n])
		d.low = [2]int32{s0, s1}
		for i := range n / step {
			p := (*[36]int32)(x[i*step:])
			sum := int32(0)
			for j, w := range c[2:] {
				sum += mulWB(p[j]+p[35-j], w)
			}
			out[i] = int16(clamp16(round(sum, 6)))
		}
		copy(d.last[:], x[n:])
		in, out = in[n:], out[n/step:]
	}
}

var downFilters = [3][20]int32{
	{16102, -15162, -13, 0, 20, 26, 5, -31, -43, -4, 65, 90, 7, -157, -248, -44, 593, 1583, 2612, 3271},
	{22500, -15099, 3, -14, -20, -15, 2, 25, 37, 25, -16, -71, -107, -79, 50, 292, 623, 982, 1288, 1464},
	{27540, -15257, 17, 12, 8, 1, -10, -22, -30, -32, -22, 3, 44, 100, 168, 243, 317, 381, 429, 455},
}

// splitter turns left and right into their middle and what is left of the side after
// the middle predicts it.
type splitter struct {
	mid, side [2]int16
	weights   [2]int32
	width     int32 // of the last frame
	smooth    int32 // width
	levels    [2][2]int32
	quiet     int // samples without a side

	symbols [3][2][3]int
	noSide  [3]bool
}

func (s *splitter) reset() {
	s.weights, s.side = [2]int32{}, [2]int16{}
	s.levels = [2][2]int32{{0, 1}, {0, 1}}
	s.width, s.smooth = 0, 1<<14
}

// predict returns the weight of x in y, and how loud the rest is.
func (s *splitter) predict(x, y []int16, level *[2]int32, smooth int32) (weight, ratio int32) {
	ex, sx := loudness(x)
	ey, sy := loudness(y)
	shift := max(sx, sy)
	shift += shift & 1
	ey >>= uint(shift - sy)
	ex = max(ex>>uint(shift-sx), 1)
	corr := int32(0)
	for i, v := range x {
		corr += int32(v) * int32(y[i]) >> uint(shift)
	}
	weight = min(max(divide(corr, ex, 13), -1<<14), 1<<14)
	square := mulWB(weight, weight)
	smooth = max(smooth, abs(square))
	level[0] += mulWB(roughRoot(ex)<<uint(shift/2)-level[0], smooth)
	ey -= mulWB(corr, weight) << 4
	ey += mulWB(ex, square) << 6
	level[1] += mulWB(roughRoot(ey)<<uint(shift/2)-level[1], smooth)
	return weight, min(max(divide(level[1], max(level[0], 1), 14), 0), 32767)
}

// quantize returns the symbols of the weights, and the weights as they are decoded.
func quantizeWeights(w [2]int32) (symbols [2][3]int, out [2]int32) {
	for i, v := range w {
		least := int32(math.MaxInt32)
	search:
		for k, low := range stereoWeights[:15] {
			step := mulWB(stereoWeights[k+1]-low, 6554)
			for j := range 5 {
				level := low + step*int32(2*j+1)
				e := abs(v - level)
				if e >= least {
					break search
				}
				least = e
				symbols[i] = [3]int{k % 3, j, k / 3}
				out[i] = level
			}
		}
	}
	out[0] -= out[1]
	return symbols, out
}

// split changes left and right, whose first two samples are those of the frame before.
// The output is one sample late. It returns the bitrates of both.
func (s *splitter) split(left, right []int16, frame int, total, activity int32, toMono bool, rate int) (rates [2]int32) {
	n := len(left) - 2
	mid := left
	var side [maxSpeech + 2]int16
	for i := range mid {
		a, b := int32(left[i]), int32(right[i])
		mid[i] = int16(round(a+b, 1))
		side[i] = int16(clamp16(round(a-b, 1)))
	}
	copy(mid, s.mid[:])
	copy(side[:], s.side[:])
	copy(s.mid[:], mid[n:])
	copy(s.side[:], side[n:n+2])

	filter := func(low, high, x []int16) {
		for i := range low {
			v := round(int32(x[i])+int32(x[i+2])+int32(x[i+1])<<1, 2)
			low[i] = int16(v)
			high[i] = x[i+1] - int16(v)
		}
	}
	var lowMid, highMid, lowSide, highSide [maxSpeech]int16
	filter(lowMid[:n], highMid[:n], mid)
	filter(lowSide[:n], highSide[:n], side[:])

	short := n == 10*rate
	smooth := int32(655)
	total -= 600
	if short {
		smooth = 328
		total -= 600
	}
	total = max(total, 1)
	smooth = mulWB(mulBB(activity, activity), smooth)
	var w [2]int32
	var low, high int32
	w[0], low = s.predict(lowMid[:n], lowSide[:n], &s.levels[0], smooth)
	w[1], high = s.predict(highMid[:n], highSide[:n], &s.levels[1], smooth)
	rest := min(high+mulBB(low, 3), 1<<16)

	least := int32(2000 + 600*rate)
	width := int32(1 << 14)
	rates[0] = divide(total, 13<<16+3*rest, 19)
	if rates[0] < least {
		rates[0] = least
		rates[1] = total - least
		width = divide(rates[1]<<1-least, mulWB(1<<16+3*rest, least), 16)
		width = min(max(width, 0), 1<<14)
	} else {
		rates[1] = total - rates[0]
	}
	s.smooth = int32(int16(s.smooth + mulWB(width-s.smooth, smooth)))

	narrow := func() {
		w[0] = mulBB(s.smooth, w[0]) >> 14
		w[1] = mulBB(s.smooth, w[1]) >> 14
	}
	symbols := &s.symbols[frame]
	noSide := false
	switch loud := mulWB(rest, s.smooth); {
	case toMono:
		width = 0
		*symbols, _ = quantizeWeights([2]int32{})
		w = [2]int32{}
	case s.width == 0 && (8*total < 13*least || loud < 819):
		narrow()
		*symbols, _ = quantizeWeights(w)
		width, w = 0, [2]int32{}
		rates = [2]int32{total, 0}
		noSide = true
	case s.width != 0 && (8*total < 11*least || loud < 328):
		narrow()
		*symbols, _ = quantizeWeights(w)
		width, w = 0, [2]int32{}
	case s.smooth > 15565:
		*symbols, w = quantizeWeights(w)
		width = 1 << 14
	default:
		narrow()
		*symbols, w = quantizeWeights(w)
		width = s.smooth
	}
	steps := 8 * rate
	if noSide {
		// The end of the side must have been sent.
		if s.quiet += n - steps; s.quiet < 5*rate {
			noSide = false
		} else {
			s.quiet = 10000
		}
	} else {
		s.quiet = 0
	}
	s.noSide[frame] = noSide
	if !noSide && rates[1] < 1 {
		rates = [2]int32{max(1, total-1), 1}
	}

	scale := int32(1<<16) / int32(steps)
	p0, p1, z := -s.weights[0], -s.weights[1], s.width<<10
	d0 := -round(mulBB(w[0]-s.weights[0], scale), 16)
	d1 := -round(mulBB(w[1]-s.weights[1], scale), 16)
	dz := mulWB(width-s.width, scale) << 10
	for i := range n {
		if i < steps {
			p0 += d0
			p1 += d1
			z += dz
		} else if i == steps {
			p0, p1, z = -w[0], -w[1], width<<10
		}
		v := (int32(mid[i]) + int32(mid[i+2]) + int32(mid[i+1])<<1) << 9
		v = mulWB(z, int32(side[i+1])) + mulWB(v, p0) + mulWB(int32(mid[i+1])<<11, p1)
		right[i+1] = int16(clamp16(round(v, 8)))
	}
	s.weights, s.width = w, width
	return rates
}

func writeWeights(e *rangeEncoder, s *[2][3]int) {
	e.symbol(5*s[0][2]+s[1][2], stereoModel[:], 8)
	for _, v := range s {
		e.symbol(v[0], uniform3, 8)
		e.symbol(v[1], uniform5, 8)
	}
}
