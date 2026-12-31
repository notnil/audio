package opus

import "math"

const (
	shapeOrder = 24 // at most
	shapeAhead = 5  // ms
)

// voiceEncoder encodes one channel of the speech codec.
type voiceEncoder struct {
	rate      int // kHz
	parts     int // of 5 ms in a frame
	part      int // samples
	size      int // of a frame
	memory    int // samples of the last 20 ms
	book      *codebook
	ms        int // of a packet
	perPacket int
	encoded   int // frames of the packet
	number    int32

	voiceEffort
	constant bool  // bitrate
	loss     int32 // percent
	copies   bool  // of frames, in the next packet
	louder   int32 // steps that the gains of copies are greater by
	dtx      bool
	target   int32 // signal to noise ratio

	input       [2 + maxSpeech]int16 // begins with the end of the last frame
	downsampler downsampler
	detector    detector
	lowpass     lowpass
	activity    int32 // 0 to 255
	tilt        int32
	quality     [4]int32
	silent      int // frames in a row
	resting     bool
	cutoff      int32 // logarithm of the frequency below which there is no speech
	cutoffSlow  int32

	past         [2*maxSpeech + 5*16]float32
	symbols      speechSymbols
	pulses       [maxSpeech]int8
	lastKind     int // for symbols
	lastLag      int32
	previousKind int
	previousLag  int
	periodic     float32 // correlation
	pitchGain    int32   // logarithm, over all parts
	spectrum     [maxOrder]int16
	gainIndex    int32
	harmonic     float32
	slope        float32
	shaper       shaper
	fresh        bool // after a reset

	active     [3]bool
	redundant  [3]bool // frames that have a copy
	hasCopies  bool    // this packet has copies of the last
	again      [3]speechSymbols
	againBits  [3][maxSpeech]int8
	againGains int32
}

// voiceEffort is how much is tried.
type voiceEffort struct {
	pitch       int
	pitchLimit  float32
	pitchOrder  int
	shapeOrder  int
	shapeAhead  int // samples
	states      int
	interpolate bool
	survivors   int
	warp        int32
}

func (v *voiceEncoder) setEffort(effort int) {
	ms := shapeAhead * v.rate
	warp := int32(v.rate) * 983
	switch {
	case effort < 1:
		v.voiceEffort = voiceEffort{0, 0.8, 6, 12, 3 * v.rate, 1, false, 2, 0}
	case effort < 2:
		v.voiceEffort = voiceEffort{1, 0.76, 8, 14, ms, 1, false, 3, 0}
	case effort < 3:
		v.voiceEffort = voiceEffort{0, 0.8, 6, 12, 3 * v.rate, 2, false, 2, 0}
	case effort < 4:
		v.voiceEffort = voiceEffort{1, 0.76, 8, 14, ms, 2, false, 4, 0}
	case effort < 6:
		v.voiceEffort = voiceEffort{1, 0.74, 10, 16, ms, 2, true, 6, warp}
	case effort < 8:
		v.voiceEffort = voiceEffort{1, 0.72, 12, 20, ms, 3, true, 8, warp}
	default:
		v.voiceEffort = voiceEffort{2, 0.7, 16, 24, ms, 4, true, 16, warp}
	}
	v.pitchOrder = min(v.pitchOrder, v.book.order)
	v.pitchLimit = float32(int32(v.pitchLimit*65536+0.5)) / 65536
}

func (v *voiceEncoder) reset() {
	*v = voiceEncoder{fresh: true}
	v.cutoff = (logarithm(60<<16) - 16<<7) << 8
	v.cutoffSlow = v.cutoff
	v.detector.reset()
}

// setRate prepares for packets of some milliseconds at a rate in kHz.
func (v *voiceEncoder) setRate(rate, ms int) {
	if v.rate != rate {
		v.convert(rate)
	}
	if ms != v.ms {
		v.perPacket, v.parts = max(ms/20, 1), min(ms/5, 4)
		v.ms = ms
	}
	if v.rate != rate {
		v.forget()
		v.lowpass.state = [2]int32{}
		v.rate = rate
		v.book = narrowBook
		if rate == 16 {
			v.book = wideBook
		}
	}
	v.part = 5 * rate
	v.size = v.parts * v.part
	v.memory = 20 * rate
}

// forget prepares for a frame that does not depend on those before.
func (v *voiceEncoder) forget() {
	v.harmonic, v.slope = 0, 0
	v.shaper = shaper{lag: 100, gain: 1 << 16}
	v.spectrum = [maxOrder]int16{}
	v.lowpass.state = [2]int32{}
	v.previousLag = 100
	v.gainIndex = 10
	v.previousKind = silenceOrNoise
	v.fresh = true
}

// convert brings the samples of the past to a new rate.
func (v *voiceEncoder) convert(rate int) {
	if v.rate == 0 {
		v.downsampler.init(rate)
		return
	}
	ms := v.parts*10 + shapeAhead
	var x [45 * 16]int16
	var high [45 * 48]int16
	n := ms * v.rate
	for i := range n {
		x[i] = nearest16(v.past[i])
	}
	var up resampler
	up.init(v.rate)
	for at := 0; at < n; at += 5 * v.rate {
		var out [240]float32
		up.run(out[:], x[at:][:5*v.rate])
		for i, s := range out {
			high[at/v.rate*48+i] = int16(s * 32768)
		}
	}
	v.downsampler.init(rate)
	v.downsampler.run(x[:ms*rate], high[:ms*48])
	for i := range ms * rate {
		v.past[i] = float32(x[i])
	}
}

// setTarget sets the signal to noise ratio for a bitrate.
func (v *voiceEncoder) setTarget(bits int32) {
	if v.parts == 2 {
		bits -= 2000 + int32(v.rate/16)
	}
	table := signalToNoiseNarrow[:]
	switch v.rate {
	case 12:
		table = signalToNoiseMedium[:]
	case 16:
		table = signalToNoiseWide[:]
	}
	v.target = 0
	if k := min(int(bits+200)/400-10, len(table)-1); k > 0 {
		v.target = int32(table[k]) * 21
	}
}

// followPitch moves the frequency below which there is no speech.
func (v *voiceEncoder) followPitch() {
	if v.previousKind != voiced {
		return
	}
	f := logarithm(int32(v.rate*1000)<<16/int32(v.previousLag)) - 16<<7
	q := v.quality[0]
	f += mulWB(mulWB(-q<<2, q), f-(logarithm(60<<16)-16<<7))
	d := f - v.cutoff>>8
	if d < 0 {
		d *= 3
	}
	d = min(max(d, -51), 51)
	v.cutoff += mulWB(mulBB(v.activity, d), 6554)
	v.cutoff = min(max(v.cutoff, logarithm(60)<<8), logarithm(100)<<8)
}

// What is known from outside about a frame.
const (
	silence = iota
	sounding
	unknown
)

// detect decides if a frame has speech.
func (v *voiceEncoder) detect(known int) {
	v.listen(v.input[1:][:v.size])
	const least = 13
	if known == silence && v.activity >= least {
		v.activity = least - 1
	}
	if v.activity >= least {
		v.silent = 0
		v.resting = false
		v.symbols.kind = unvoiced
		v.active[v.encoded] = true
		return
	}
	v.symbols.kind = silenceOrNoise
	v.silent++
	if v.silent <= 10 {
		v.resting = false
	} else if v.silent > 30 {
		v.silent = 10
		v.resting = false
	}
	v.active[v.encoded] = false
}

// speechFrame is what the analysis finds out about a frame.
type speechFrame struct {
	speechControl
	predictFloat [2][maxOrder]float32
	pitchFloat   [4][taps]float32
	gain         [4]float32
	wanted       [4]int32 // gains before they are quantized
	shape        [4][shapeOrder]float32
	bassMA       [4]float32
	bassAR       [4]float32
	slope        [4]float32
	harmonic     [4]float32
	rate         float32 // the weight of the bits
	lastGain     int32

	predictGain float32
	pitchGain   float32 // dB
	inQuality   float32
	outQuality  float32
	energies    [4]float32
}

// encode encodes a frame, in about max bits at most. If constant is set, it comes close
// to max. It returns the number of bytes so far.
func (v *voiceEncoder) encode(e *rangeEncoder, how, most int, constant, coding bool) int {
	s := &v.symbols
	s.seed = v.number & 3
	v.number++
	frame := v.past[v.memory:]
	in := v.input[1:][:v.size]
	v.lowpass.run(in)
	ahead := frame[shapeAhead*v.rate:]
	for i, x := range in {
		ahead[i] = float32(x)
	}
	for i := range 8 {
		ahead[i*v.size/8] += float32(1-i&2) * 1e-6
	}
	defer func() { copy(v.past[:], v.past[v.size:][:v.memory+shapeAhead*v.rate]) }()
	if !coding {
		return 0
	}

	var c speechFrame
	var residual [2*maxSpeech + 32]float32
	v.findPitch(&c, residual[:])
	v.findShape(&c, residual[v.memory:])
	v.findPredictors(&c, residual[:], how)
	v.findGains(&c, how)
	v.keepCopy(&c, how)

	const tries = 6
	margin := most / 4
	if constant {
		margin = 5
	}
	type state struct {
		coder    rangeEncoder
		shaper   shaper
		gain     int32
		lastLag  int32
		lastKind int
	}
	id := func() (n int32) {
		for _, g := range s.gains[:v.parts] {
			n = n<<8 + g
		}
		return n
	}
	seed := s.seed
	start := state{*e, v.shaper, 0, v.lastLag, v.lastKind}
	var good state
	var goodData [maxBytes]byte
	var locked [4]bool
	var bestScale, bestSum [4]int32
	scale := int32(256)
	low, high := false, false
	lowID, highID := int32(-1), int32(-1)
	var bits, lowBits, highBits int
	var lowScale, highScale int32
	now := id()
	for try := 0; ; try++ {
		if now == lowID {
			bits = lowBits
		} else if now == highID {
			bits = highBits
		} else {
			if try > 0 {
				*e, v.shaper = start.coder, start.shaper
				v.lastLag, v.lastKind = start.lastLag, start.lastKind
				s.seed = seed
			}
			v.quantize(&c, s, &v.shaper, &v.pulses, frame)
			if try == tries && !low {
				good.coder = *e
			}
			v.writeSymbols(e, s, false, how)
			writePulses(e, &v.pulses, s.kind, s.offset, v.size)
			bits = e.tell()
			if try == tries && !low && bits > most {
				// Give up: a frame without pulses.
				*e = good.coder
				v.gainIndex = c.lastGain
				s.gains = [4]int32{4, 4, 4, 4}
				if how != codedDelta {
					s.gains[0] = c.lastGain
				}
				v.lastLag, v.lastKind = start.lastLag, start.lastKind
				v.pulses = [maxSpeech]int8{}
				v.writeSymbols(e, s, false, how)
				writePulses(e, &v.pulses, s.kind, s.offset, v.size)
				bits = e.tell()
			}
			if !constant && try == 0 && bits <= most {
				break
			}
		}
		if try == tries {
			if low && (now == lowID || bits > most) {
				*e = good.coder
				copy(e.data, goodData[:e.off])
				v.shaper, v.gainIndex = good.shaper, good.gain
			}
			break
		}
		if bits > most {
			if !low && try >= 2 {
				// Save bits in other ways.
				c.rate = max(c.rate*1.5, 1.5)
				s.offset = 0
				high = false
				highID = -1
			} else {
				high = true
				highBits, highScale, highID = bits, scale, now
			}
		} else if bits < most-margin {
			low = true
			lowBits, lowScale = bits, scale
			if now != lowID {
				lowID = now
				good.coder, good.shaper, good.gain = *e, v.shaper, v.gainIndex
				copy(goodData[:], e.data[:e.off])
			}
		} else {
			break
		}
		if !low && bits > most {
			for i := range v.parts {
				sum := int32(0)
				for _, p := range v.pulses[i*v.part:][:v.part] {
					sum += abs(int32(p))
				}
				if try == 0 || sum < bestSum[i] && !locked[i] {
					bestSum[i], bestScale[i] = sum, scale
				} else {
					locked[i] = true
				}
			}
		}
		if low && high {
			d := highScale - lowScale
			scale = lowScale + d*int32(most-lowBits)/int32(highBits-lowBits)
			if a, b := lowScale+d>>2, highScale-d>>2; scale > a {
				scale = a
			} else if scale < b {
				scale = b
			}
		} else if bits > most {
			scale = min(1024, scale*3/2)
		} else {
			scale = max(64, scale*4/5)
		}
		var gains [4]int32
		for i := range v.parts {
			f := scale
			if locked[i] {
				f = bestScale[i]
			}
			gains[i] = shiftSat(mulWB(c.wanted[i], f), 8)
		}
		v.gainIndex = c.lastGain
		quantizeGains(&s.gains, &gains, &v.gainIndex, how == codedDelta, v.parts)
		now = id()
		for i, g := range gains {
			c.gain[i] = float32(g) / 65536
		}
	}
	v.previousLag = c.lags[v.parts-1]
	v.previousKind = s.kind
	v.fresh = false
	return (e.tell() + 7) >> 3
}

// keepCopy encodes the frame once more, for the next packet, with fewer bits.
func (v *voiceEncoder) keepCopy(c *speechFrame, how int) {
	if !v.copies || v.activity <= 77 {
		return
	}
	n := v.encoded
	v.redundant[n] = true
	s := &v.again[n]
	*s = v.symbols
	shaper := v.shaper
	keep := c.gain
	if n == 0 || !v.redundant[n-1] {
		v.againGains = v.gainIndex
		s.gains[0] = min(s.gains[0]+v.louder, 63)
	}
	var gains [4]int32
	expandGains(&gains, &s.gains, &v.againGains, how == codedDelta, v.parts)
	for i, g := range gains {
		c.gain[i] = float32(g) * (1. / 65536)
	}
	v.quantize(c, s, &shaper, &v.againBits[n], v.past[v.memory:])
	c.gain = keep
}

// quantizeGains changes the gains to what the symbols stand for.
func quantizeGains(symbols, gains *[4]int32, last *int32, delta bool, parts int) {
	for i := range parts {
		k := mulWB(2251, logarithm(gains[i])-2090)
		if k < *last {
			k++
		}
		k = min(max(k, 0), 63)
		if i == 0 && !delta {
			k = min(max(k, *last-4), 63)
			*last = k
		} else {
			k -= *last
			double := 8 + *last
			if k > double {
				k = double + (k-double+1)>>1
			}
			k = min(max(k, -4), 36)
			if k > double {
				*last = min(*last+k<<1-double, 63)
			} else {
				*last += k
			}
			k += 4
		}
		symbols[i] = k
		gains[i] = gainOf(*last)
	}
}

func gainOf(index int32) int32 { return power(min(mulWB(1907825, index)+2090, 3967)) }

// expandGains sets the gains to what the symbols stand for.
func expandGains(gains, symbols *[4]int32, last *int32, delta bool, parts int) {
	for i := range parts {
		k := *last
		if g := symbols[i]; i == 0 && !delta {
			k = max(g, k-16)
		} else {
			g -= 4
			if double := 8 + k; g > double {
				k += g<<1 - double
			} else {
				k += g
			}
		}
		*last = min(max(k, 0), 63)
		gains[i] = gainOf(*last)
	}
}

// findGains adds what cannot be predicted to the gains, and quantizes them.
func (v *voiceEncoder) findGains(c *speechFrame, how int) {
	s := &v.symbols
	if s.kind == voiced {
		f := 1 - 0.5*logistic(0.25*(c.pitchGain-12))
		for i := range c.gain {
			c.gain[i] *= f
		}
	}
	noise := float32(math.Pow(2, float64(0.33*(21-float32(v.target)*(1./128)))) / float64(v.part))
	var gains [4]int32
	for i, g := range c.gain[:v.parts] {
		g = float32(math.Sqrt(float64(g*g + c.energies[i]*noise)))
		gains[i] = int32(min(g, 32767) * 65536)
	}
	c.wanted = gains
	c.lastGain = v.gainIndex
	quantizeGains(&s.gains, &gains, &v.gainIndex, how == codedDelta, v.parts)
	for i, g := range gains {
		c.gain[i] = float32(g) / 65536
	}
	if s.kind == voiced {
		s.offset = 1
		if c.pitchGain+float32(v.tilt)*(1./32768) > 1 {
			s.offset = 0
		}
	}
	offset := float32(offsetOf(s)) / 1024
	c.rate = 1.2 + -0.05*float32(v.states) + -0.2*float32(v.activity)*(1./256) +
		-0.1*c.inQuality + -0.2*c.outQuality + 0.8*offset
}

func offsetOf(s *speechSymbols) int32 {
	return [2][2]int32{{100, 240}, {32, 100}}[s.kind>>1][s.offset]
}

func logistic(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

func logarithm2(x float64) float32 { return float32(3.32192809488736 * math.Log10(x)) }

func power2(x float32) float32 { return float32(math.Pow(2, float64(x))) }
