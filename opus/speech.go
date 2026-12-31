package opus

// Kinds of speech.
const (
	silenceOrNoise = iota
	unvoiced
	voiced
)

// How values of a frame depend on the frame before.
const (
	coded = iota
	codedNoScale
	codedDelta
)

const (
	maxSpeech = 320 // samples of a frame of 20 ms at 16 kHz
	maxOrder  = 16
	taps      = 5 // of the pitch filter
)

// codebook has the tables for the spectra at one sampling rate.
type codebook struct {
	order    int
	step     int32
	first    [32][]uint8 // the rough spectra, and what belongs to each
	weights  [32][]int16
	choices  [32][]uint8
	model    *[2][32]uint8
	residual []uint8
	predict  []uint8
	distance []int16
	costs    []uint8 // of the residual
	inverse  int32   // of the step
}

var narrowBook, wideBook = func() (n, w *codebook) {
	n = &codebook{order: 10, step: 11796, model: &spectrumModelNarrow, residual: residualModelNarrow[:],
		predict: spectrumPredictNarrow[:], distance: spectrumDistanceNarrow[:],
		costs: residualCostsNarrow[:], inverse: 356}
	w = &codebook{order: 16, step: 9830, model: &spectrumModelWide, residual: residualModelWide[:],
		predict: spectrumPredictWide[:], distance: spectrumDistanceWide[:],
		costs: residualCostsWide[:], inverse: 427}
	for i := range 32 {
		n.first[i], n.weights[i], n.choices[i] = spectrumNarrow[i][:], spectrumWeightsNarrow[i][:], spectrumSelectNarrow[i][:]
		w.first[i], w.weights[i], w.choices[i] = spectrumWide[i][:], spectrumWeightsWide[i][:], spectrumSelectWide[i][:]
	}
	return n, w
}()

// speechSymbols are the values of a frame as they are coded.
type speechSymbols struct {
	kind    int
	offset  int
	gains   [4]int32
	shape   [maxOrder + 1]int8
	blend   int32 // of this spectrum with the one before, in quarters
	lag     int32
	contour int
	filter  int // the table of pitch filters
	filters [4]int
	scale   int
	seed    int32
}

// speechControl has the values that they stand for.
type speechControl struct {
	lags    [4]int
	gains   [4]int32
	predict [2][maxOrder]int16
	pitch   [4][taps]int16
	scale   int32
}

// voice decodes one channel of the speech codec.
type voice struct {
	rate      int // kHz
	parts     int // of 5 ms in a frame
	part      int // samples
	size      int // of a frame
	memory    int // samples of the last 20 ms
	book      *codebook
	perPacket int
	decoded   int // frames of the packet
	active    [3]bool
	redundant [3]bool // frames that the packet has once more

	symbols  speechSymbols
	lastKind int // for symbols
	lastLag  int32

	gain         int32 // of the last part
	gainIndex    int32
	excitation   [maxSpeech]int32
	state        [maxOrder]int32
	out          [maxSpeech + maxSpeech/2]int16
	lag          int
	spectrum     [maxOrder]int16
	fresh        bool // after a reset
	lost         int  // frames in a row
	previousKind int
	conceal      concealer
	comfort      comfort

	resampler resampler
}

func (v *voice) reset() {
	*v = voice{}
	v.fresh = true
	v.gain = 1 << 16
}

// setRate prepares for frames of some parts at a rate in kHz.
func (v *voice) setRate(rate, parts int) {
	v.parts = parts
	v.part = 5 * rate
	v.size = parts * v.part
	if v.rate == rate {
		return
	}
	v.resampler.init(rate)
	v.rate = rate
	v.memory = 20 * rate
	v.book = narrowBook
	if rate == 16 {
		v.book = wideBook
	}
	v.fresh = true
	v.lag = 100
	v.gainIndex = 10
	v.previousKind = silenceOrNoise
	clear(v.out[:])
	clear(v.state[:])
}

func (v *voice) readSymbols(d *rangeDecoder, frame int, redundant bool, how int) {
	s := &v.symbols
	k := 0
	if redundant || v.active[frame] {
		k = d.symbol([]uint8{232, 158, 10, 0}, 8) + 2
	} else {
		k = d.symbol([]uint8{230, 0}, 8)
	}
	s.kind, s.offset = k>>1, k&1

	if how == codedDelta {
		s.gains[0] = int32(d.symbol(gainDeltaModel[:], 8))
	} else {
		s.gains[0] = int32(d.symbol(gainModel[s.kind][:], 8)) << 3
		s.gains[0] += int32(d.symbol(uniform8, 8))
	}
	for i := 1; i < v.parts; i++ {
		s.gains[i] = int32(d.symbol(gainDeltaModel[:], 8))
	}

	b := v.book
	first := d.symbol(b.model[s.kind>>1][:], 8)
	s.shape[0] = int8(first)
	for i := range b.order {
		k := d.symbol(b.residual[b.entropy(int8(first), i):][:9], 8)
		if k == 0 {
			k -= d.symbol([]uint8{100, 40, 16, 7, 3, 1, 0}, 8)
		} else if k == 8 {
			k += d.symbol([]uint8{100, 40, 16, 7, 3, 1, 0}, 8)
		}
		s.shape[i+1] = int8(k - 4)
	}
	s.blend = 4
	if v.parts == 4 {
		s.blend = int32(d.symbol([]uint8{243, 221, 192, 181, 0}, 8))
	}

	if s.kind == voiced {
		delta := 0
		if how == codedDelta && v.lastKind == voiced {
			delta = d.symbol(lagDeltaModel[:], 8)
		}
		if delta > 0 {
			s.lag = int32(int16(v.lastLag + int32(delta-9)))
		} else {
			s.lag = int32(d.symbol(lagModel[:], 8) * (v.rate >> 1))
			s.lag += int32(d.symbol(lagLowModel(v.rate), 8))
		}
		v.lastLag = s.lag
		s.contour = d.symbol(contourSymbols(v.rate, v.parts), 8)
		s.filter = d.symbol(filterChoiceModel[:], 8)
		model := [][]uint8{filterModel0[:], filterModel1[:], filterModel2[:]}[s.filter]
		for i := range v.parts {
			s.filters[i] = d.symbol(model, 8)
		}
		s.scale = 0
		if how == coded {
			s.scale = d.symbol([]uint8{128, 64, 0}, 8)
		}
	}
	v.lastKind = s.kind
	s.seed = int32(d.symbol(uniform4, 8))
}

// entropy returns where the model of a value of a spectrum is in residual.
func (b *codebook) entropy(first int8, i int) int {
	return int(b.choices[first][i/2]>>uint(i&1*4+1)&7) * 9
}

func lagLowModel(rate int) []uint8 {
	switch rate {
	case 12:
		return uniform6
	case 8:
		return uniform4
	}
	return uniform8
}

func contourSymbols(rate, parts int) []uint8 {
	switch {
	case rate == 8 && parts == 4:
		return contourModelNarrow[:]
	case rate == 8:
		return contourModelNarrow10[:]
	case parts == 4:
		return contourModel[:]
	}
	return contourModel10[:]
}

// contour returns what to add to the pitch period for part i.
func contour(rate, parts, i, k int) int {
	switch {
	case rate == 8 && parts == 4:
		return int(contoursNarrow[i][k])
	case rate == 8:
		return int(contoursNarrow10[i][k])
	case parts == 4:
		return int(contours[i][k])
	}
	return int(contours10[i][k])
}

var (
	uniform3 = []uint8{171, 85, 0}
	uniform4 = []uint8{192, 128, 64, 0}
	uniform5 = []uint8{205, 154, 102, 51, 0}
	uniform6 = []uint8{213, 171, 128, 85, 43, 0}
	uniform8 = []uint8{224, 192, 160, 128, 96, 64, 32, 0}
)

// readPulses reads the excitation in blocks of 16 samples.
func readPulses(d *rangeDecoder, x *[maxSpeech]int16, kind, offset, size int) {
	rate := d.symbol(ratesModel[kind>>1][:], 8)
	blocks := (size + 15) >> 4
	var sums, shifts [maxSpeech / 16]int
	for i := range blocks {
		n := d.symbol(pulsesModel[rate][:], 8)
		for n == 17 {
			shifts[i]++
			model := pulsesModel[9][:]
			if shifts[i] == 10 {
				model = model[1:]
			}
			n = d.symbol(model, 8)
		}
		sums[i] = n
	}
	for i := range blocks {
		b := (*[16]int16)(x[16*i:])
		if sums[i] == 0 {
			*b = [16]int16{}
			continue
		}
		readBlock(d, b, sums[i])
	}
	for i := range blocks {
		if shifts[i] == 0 {
			continue
		}
		for j, v := range x[16*i:][:16] {
			for range shifts[i] {
				v = v<<1 + int16(d.symbol([]uint8{120, 0}, 8))
			}
			x[16*i+j] = v
		}
	}
	signs := signModel[7*(offset+kind<<1):][:7]
	for i := range blocks {
		if sums[i] == 0 && shifts[i] == 0 {
			continue
		}
		p := sums[i]&31 | shifts[i]<<5
		model := [2]uint8{signs[min(p&31, 6)]}
		for j, v := range x[16*i:][:16] {
			if v > 0 && d.symbol(model[:], 8) == 0 {
				x[16*i+j] = -v
			}
		}
	}
}

// readBlock splits a number of pulses into halves again and again.
func readBlock(d *rangeDecoder, x *[16]int16, n int) {
	half := func(n int, model *[152]uint8) (int, int) {
		if n <= 0 {
			return 0, 0
		}
		a := d.symbol(model[shellOffsets[n]:], 8)
		return a, n - a
	}
	var p8 [2]int
	p8[0], p8[1] = half(n, &shellModel3)
	for i, n := range p8 {
		if n == 0 {
			clear(x[8*i:][:8])
			continue
		}
		var p4 [2]int
		p4[0], p4[1] = half(n, &shellModel2)
		for j, n := range p4 {
			a, b := half(n, &shellModel1)
			a0, a1 := half(a, &shellModel0)
			b0, b1 := half(b, &shellModel0)
			at := (*[4]int16)(x[8*i+4*j:])
			*at = [4]int16{int16(a0), int16(a1), int16(b0), int16(b1)}
		}
	}
}

// readControl turns symbols into the values that they stand for.
func (v *voice) readControl(c *speechControl, how int) {
	s := &v.symbols
	expandGains(&c.gains, &s.gains, &v.gainIndex, how == codedDelta, v.parts)

	order := v.book.order
	var now, blended [maxOrder]int16
	v.book.spectrum(now[:order], &s.shape)
	spectrumToFilter(c.predict[1][:order], now[:order])
	if v.fresh {
		s.blend = 4
	}
	if s.blend < 4 {
		for i := range order {
			p := int32(v.spectrum[i])
			blended[i] = int16(p + s.blend*(int32(now[i])-p)>>2)
		}
		spectrumToFilter(c.predict[0][:order], blended[:order])
	} else {
		c.predict[0] = c.predict[1]
	}
	v.spectrum = now
	if v.lost != 0 {
		widen(c.predict[0][:order], 63570)
		widen(c.predict[1][:order], 63570)
	}

	if s.kind == voiced {
		v.readLags(c)
		for i := range v.parts {
			var f *[taps]int8
			switch s.filter {
			case 0:
				f = &filters0[s.filters[i]]
			case 1:
				f = &filters1[s.filters[i]]
			default:
				f = &filters2[s.filters[i]]
			}
			for j, w := range f {
				c.pitch[i][j] = int16(w) << 7
			}
		}
		c.scale = [3]int32{15565, 12288, 8192}[s.scale]
	} else {
		c.lags, c.pitch, c.scale = [4]int{}, [4][taps]int16{}, 0
		s.filter = 0
	}
}

func (v *voice) readLags(c *speechControl) {
	lo, hi := 2*v.rate, 18*v.rate
	for i := range v.parts {
		d := contour(v.rate, v.parts, i, v.symbols.contour)
		c.lags[i] = min(max(lo+int(v.symbols.lag)+d, lo), hi)
	}
}

// synthesize decodes a frame into out.
func (v *voice) synthesize(c *speechControl, out []int16, pulses *[maxSpeech]int16) {
	s := &v.symbols
	offset := [2][2]int32{{100, 240}, {32, 100}}[s.kind>>1][s.offset] << 4
	seed := s.seed
	excitation := v.excitation[:v.size]
	for i := range excitation {
		seed = randomLinear(seed)
		p := int32(pulses[i])
		e := p << 14
		if e > 0 {
			e -= 80 << 4
		} else if e < 0 {
			e += 80 << 4
		}
		e += offset
		if seed < 0 {
			e = -e
		}
		excitation[i] = e
		seed += p
	}

	var past [2 * maxSpeech]int32 // what the pitch filter repeats
	at := v.memory
	var state [maxOrder + maxSpeech/4]int32
	copy(state[:], v.state[:])
	order := v.book.order
	for k := range v.parts {
		predictor := c.predict[k>>1][:order]
		kind := s.kind
		gain := c.gains[k]
		inv := inverse(gain, 47)
		adjust := int32(1 << 16)
		if gain != v.gain {
			adjust = divide(v.gain, gain, 16)
			for i := range maxOrder {
				state[i] = mulWW(adjust, state[i])
			}
		}
		v.gain = gain
		filter := &c.pitch[k]
		if v.lost != 0 && v.previousKind == voiced && s.kind != voiced && k < 2 {
			// Let the pitch of the made up frames die away.
			*filter = [taps]int16{2: 4096}
			kind = voiced
			c.lags[k] = v.lag
		}
		residual := excitation[k*v.part:][:v.part]
		if kind == voiced {
			lag := c.lags[k]
			if k == 0 || k == 2 && s.blend < 4 {
				// Go back from the samples to the excitation, with the new predictor.
				start := v.memory - lag - order - taps/2
				if k == 2 {
					copy(v.out[v.memory:], out[:2*v.part])
				}
				var white [maxSpeech]int16
				whiten(white[start:v.memory], v.out[start+k*v.part:], predictor)
				if k == 0 {
					inv = mulWB(inv, c.scale) << 2
				}
				for i := 1; i <= lag+taps/2; i++ {
					past[at-i] = mulWB(inv, int32(white[v.memory-i]))
				}
			} else if adjust != 1<<16 {
				for i := 1; i <= lag+taps/2; i++ {
					past[at-i] = mulWW(adjust, past[at-i])
				}
			}
			var sum [maxSpeech / 4]int32
			repeat(sum[:v.part], residual, &past, at, lag, filter)
			at += v.part
			residual = sum[:v.part]
		}
		speak(out[k*v.part:][:v.part], residual, &state, predictor, gain>>6)
		copy(state[:maxOrder], state[v.part:])
	}
	copy(v.state[:], state[:])
}

// repeat adds the filtered excitation of a pitch period ago to x.
func repeat(dst, x []int32, past *[2 * maxSpeech]int32, at, lag int, f *[taps]int16) {
	f0, f1, f2, f3, f4 := int64(f[0]), int64(f[1]), int64(f[2]), int64(f[3]), int64(f[4])
	for i := range dst {
		p := past[at+i-lag-2:][:taps]
		v := 2 + int32(int64(p[4])*f0>>16) + int32(int64(p[3])*f1>>16) + int32(int64(p[2])*f2>>16) +
			int32(int64(p[1])*f3>>16) + int32(int64(p[0])*f4>>16)
		v = x[i] + v<<1
		dst[i] = v
		past[at+i] = v << 1
	}
}

// speak runs the excitation through the filter that shapes the spectrum. The last 16
// values of the filter are at the start of state.
func speak(out []int16, x []int32, state *[maxOrder + maxSpeech/4]int32, p []int16, gain int32) {
	var w [maxOrder]int64
	for i, v := range p {
		w[maxOrder-1-i] = int64(v)
	}
	if len(p) == maxOrder {
		for i, u := range x[:len(out)] {
			h := (*[maxOrder]int32)(state[i:])
			sum := int32(maxOrder >> 1)
			for j := 0; j < maxOrder; j += 4 {
				sum += int32(int64(h[j])*w[j]>>16) + int32(int64(h[j+1])*w[j+1]>>16) +
					int32(int64(h[j+2])*w[j+2]>>16) + int32(int64(h[j+3])*w[j+3]>>16)
			}
			v := addSat(u, shiftSat(sum, 4))
			state[maxOrder+i] = v
			out[i] = int16(clamp16(round(mulWW(v, gain), 8)))
		}
		return
	}
	for i := range out {
		h := state[i:][:maxOrder]
		sum := int32(len(p) >> 1)
		for j := maxOrder - len(p); j < maxOrder; j++ {
			sum += int32(int64(h[j]) * w[j&15] >> 16)
		}
		v := addSat(x[i], shiftSat(sum, 4))
		state[maxOrder+i] = v
		out[i] = int16(clamp16(round(mulWW(v, gain), 8)))
	}
}

// whiten undoes the shaping of the spectrum of x. The first len(p) values are zero.
func whiten(dst, x, p []int16) {
	clear(dst[:len(p)])
	for i := len(p); i < len(dst); i++ {
		h := x[i-len(p):][:len(p)+1]
		sum := int32(h[len(p)]) << 12
		for j, w := range p {
			sum -= int32(h[len(p)-1-j]) * int32(w)
		}
		dst[i] = int16(clamp16(round(sum, 12)))
	}
}

// decode decodes a frame, or makes one up without a decoder.
func (v *voice) decode(d *rangeDecoder, out []int16, redundant bool, how int) {
	var c speechControl
	if d != nil {
		var pulses [maxSpeech]int16
		v.readSymbols(d, v.decoded, redundant, how)
		readPulses(d, &pulses, v.symbols.kind, v.symbols.offset, v.size)
		v.readControl(&c, how)
		v.synthesize(&c, out, &pulses)
		v.remember(out)
		v.conceal.update(v, &c)
		v.lost = 0
		v.previousKind = v.symbols.kind
		v.fresh = false
	} else {
		v.makeUp(&c, out)
		v.lost++
		v.remember(out)
	}
	v.addComfort(&c, out)
	v.conceal.glue(out, v.lost != 0)
	v.lag = c.lags[v.parts-1]
}

func (v *voice) remember(out []int16) {
	copy(v.out[:], v.out[v.size:v.memory])
	copy(v.out[v.memory-v.size:], out)
}
