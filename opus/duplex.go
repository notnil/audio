package opus

// speechDecoder decodes the frames of the speech codec, with one or two channels.
type speechDecoder struct {
	voices   [2]voice
	channels int // in the stream
	noSide   bool

	mid, side [2]int16 // the last samples
	weights   [2]int32 // for the middle in the side
	mono      bool     // output
}

func (s *speechDecoder) reset() {
	*s = speechDecoder{mono: s.mono, channels: s.channels}
	s.voices[0].reset()
	s.voices[1].reset()
}

// What is known about a frame.
const (
	present   = iota
	missing   // nothing
	redundant // the packet after it has a copy
)

// decode decodes one frame of at most 20 ms and sets out to the samples at 48 kHz. It
// returns how many there are. At the start of a packet of ms milliseconds, first is
// set.
func (s *speechDecoder) decode(d *rangeDecoder, out [][]float32, what int, first bool, channels, rate, ms int) int {
	v := &s.voices
	if what == missing {
		// Go on as before.
		channels = max(s.channels, 1)
		if rate = v[0].rate; rate == 0 {
			rate = 16
		}
	}
	if first {
		v[0].decoded, v[1].decoded = 0, 0
	}
	if channels > s.channels {
		v[1].reset()
	}
	toMono := channels == 1 && s.channels == 2 && rate == v[0].rate
	if v[0].decoded == 0 {
		for i := range channels {
			v[i].perPacket = max(1, ms/20)
			parts := 4
			if ms <= 10 {
				parts = 2
			}
			v[i].setRate(rate, parts)
		}
	}
	if !s.mono && channels == 2 && s.channels != 2 {
		s.weights, s.side = [2]int32{}, [2]int16{}
		v[1].resampler = v[0].resampler
	}
	s.channels = channels

	noSide := false
	weights := s.weights
	if what != missing && v[0].decoded == 0 {
		s.readFlags(d, what, channels, &noSide, &weights)
	}
	frame := v[0].decoded
	if channels == 2 {
		if what == present || what == redundant && v[0].redundant[frame] {
			weights = readWeights(d)
			noSide = false
			if what == present && !v[1].active[frame] || what == redundant && !v[1].redundant[frame] {
				noSide = d.symbol([]uint8{64, 0}, 8) != 0
			}
		} else {
			weights = s.weights
		}
		if !noSide && s.noSide {
			clear(v[1].out[:])
			clear(v[1].state[:])
			v[1].lag = 100
			v[1].gainIndex = 10
			v[1].previousKind = silenceOrNoise
			v[1].fresh = true
		}
	}

	hasSide := !noSide
	if what != present {
		hasSide = !s.noSide || channels == 2 && what == redundant && v[1].redundant[v[1].decoded]
	}
	var x [2][maxSpeech + 2]int16
	n := v[0].size
	for i := range channels {
		if i == 0 || hasSide {
			at := v[0].decoded - i
			how := codedDelta
			switch {
			case at <= 0:
				how = coded
			case what == redundant:
				if !v[i].redundant[at-1] {
					how = coded
				}
			case i > 0 && s.noSide:
				how = codedNoScale
			}
			from := d
			if what == missing || what == redundant && !v[i].redundant[v[i].decoded] {
				from = nil
			}
			v[i].decode(from, x[i][2:][:n], what == redundant, how)
		}
		v[i].decoded++
	}

	if !s.mono && channels == 2 {
		s.join(&x, weights, v[0].rate, n)
	} else {
		copy(x[0][:2], s.mid[:])
		copy(s.mid[:], x[0][n:])
	}
	count := n * 48 / v[0].rate
	outputs := 1
	if !s.mono {
		outputs = channels
	}
	for i := range outputs {
		v[i].resampler.run(out[i][:count], x[i][1:][:n])
	}
	if !s.mono && channels == 1 {
		if toMono {
			v[1].resampler.run(out[1][:count], x[0][1:][:n])
		} else {
			copy(out[1][:count], out[0])
		}
	}
	if what == missing {
		v[0].gainIndex, v[1].gainIndex = 10, 10
	} else {
		s.noSide = noSide
	}
	return count
}

// readFlags reads the start of a packet, and skips the copies of the frames before it.
func (s *speechDecoder) readFlags(d *rangeDecoder, what, channels int, noSide *bool, weights *[2]int32) {
	v := &s.voices
	var copies [2]bool
	for i := range channels {
		for j := range v[i].perPacket {
			v[i].active[j] = d.flag(1)
		}
		copies[i] = d.flag(1)
	}
	for i := range channels {
		v[i].redundant = [3]bool{}
		if !copies[i] {
			continue
		}
		mask := 1
		switch v[i].perPacket {
		case 2:
			mask = d.symbol([]uint8{203, 150, 0}, 8) + 1
		case 3:
			mask = d.symbol([]uint8{215, 195, 166, 125, 110, 82, 0}, 8) + 1
		}
		for j := range v[i].perPacket {
			v[i].redundant[j] = mask>>uint(j)&1 != 0
		}
	}
	if what != present {
		return
	}
	for j := range v[0].perPacket {
		for i := range channels {
			if !v[i].redundant[j] {
				continue
			}
			if channels == 2 && i == 0 {
				*weights = readWeights(d)
				if !v[1].redundant[j] {
					*noSide = d.symbol([]uint8{64, 0}, 8) != 0
				}
			}
			how := coded
			if j > 0 && v[i].redundant[j-1] {
				how = codedDelta
			}
			var pulses [maxSpeech]int16
			v[i].readSymbols(d, j, true, how)
			readPulses(d, &pulses, v[i].symbols.kind, v[i].symbols.offset, v[i].size)
		}
	}
}

func readWeights(d *rangeDecoder) (w [2]int32) {
	n := d.symbol(stereoModel[:], 8)
	high := [2]int{n / 5, n % 5}
	for i := range w {
		k := d.symbol(uniform3, 8) + 3*high[i]
		fine := int32(d.symbol(uniform5, 8))
		low := stereoWeights[k]
		w[i] = low + mulWB(stereoWeights[k+1]-low, 6554)*(2*fine+1)
	}
	w[0] -= w[1]
	return w
}

// join turns the middle and the side into left and right. The first two samples of x
// are those of the frame before.
func (s *speechDecoder) join(x *[2][maxSpeech + 2]int16, weights [2]int32, rate, n int) {
	m, r := x[0][:n+2], x[1][:n+2]
	copy(m, s.mid[:])
	copy(r, s.side[:])
	copy(s.mid[:], m[n:])
	copy(s.side[:], r[n:])
	w := s.weights
	steps := 8 * rate
	scale := int32(1<<16) / int32(steps)
	d0 := round(mulBB(weights[0]-w[0], scale), 16)
	d1 := round(mulBB(weights[1]-w[1], scale), 16)
	for i := range n {
		if i < steps {
			w[0] += d0
			w[1] += d1
		} else if i == steps {
			w = weights
		}
		smooth := (int32(m[i]) + int32(m[i+2]) + int32(m[i+1])<<1) << 9
		sum := int32(r[i+1])<<8 + mulWB(smooth, w[0]) + mulWB(int32(m[i+1])<<11, w[1])
		r[i+1] = int16(clamp16(round(sum, 8)))
	}
	s.weights = weights
	for i := 1; i <= n; i++ {
		a, b := int32(m[i]), int32(r[i])
		m[i], r[i] = int16(clamp16(a+b)), int16(clamp16(a-b))
	}
}

// resampler turns speech into samples at 48 kHz: first at twice the rate, with two
// filters that let everything pass but shift the phases, then with a short filter.
type resampler struct {
	rate   int
	state  [2][3]int32
	delay  int
	before [12]int16
	last   [8]int16 // at twice the rate
}

func (r *resampler) init(rate int) {
	*r = resampler{rate: rate, delay: [...]int{8: 0, 12: 4, 16: 7}[rate]}
}

func (r *resampler) run(out []float32, in []int16) {
	var x [8 + 2*maxSpeech]int16
	copy(x[:], r.last[:])
	double := x[8:]
	r.double(double, r.before[:r.delay])
	keep := len(in) - r.delay
	r.double(double[2*r.delay:], in[:keep])
	copy(r.before[:], in[keep:])
	copy(r.last[:], double[2*len(in)-8:])
	switch r.rate {
	case 16:
		done := resampleWide(out, x[:])
		upsample(out[done:], x[done/3*2:], 4)
	case 12:
		upsample(out, x[:], 3)
	default:
		upsample(out, x[:], 2)
	}
}

// resample sets each output to what is step/6 samples after the one before.
func upsample(out []float32, x []int16, step int) {
	at, phase := 0, 0
	for i := range out {
		p := x[at:][:8]
		a, b := &resampleFilter[2*phase], &resampleFilter[11-2*phase]
		v := int32(p[0])*a[0] + int32(p[1])*a[1] + int32(p[2])*a[2] + int32(p[3])*a[3] +
			int32(p[4])*b[3] + int32(p[5])*b[2] + int32(p[6])*b[1] + int32(p[7])*b[0]
		out[i] = float32(clamp16(round(v, 15))) * (1. / 32768)
		if phase += step; phase >= 6 {
			phase -= 6
			at++
		}
	}
}

func (r *resampler) double(out, in []int16) {
	s, t := r.state[0], r.state[1]
	for i, v := range in {
		x := int32(v) << 10
		// The first filters of each chain have a pole at c, the last ones at c-1.
		d := mulWB(x-s[0], 1746)
		y := s[0] + d
		s[0] = x + d
		d = mulWB(y-s[1], 14986)
		z := s[1] + d
		s[1] = y + d
		d = z - s[2]
		d += mulWB(d, 39083-65536)
		out[2*i] = int16(clamp16(round(s[2]+d, 10)))
		s[2] = z + d

		d = mulWB(x-t[0], 6854)
		y = t[0] + d
		t[0] = x + d
		d = mulWB(y-t[1], 25769)
		z = t[1] + d
		t[1] = y + d
		d = z - t[2]
		d += mulWB(d, 55542-65536)
		out[2*i+1] = int16(clamp16(round(t[2]+d, 10)))
		t[2] = z + d
	}
	r.state[0], r.state[1] = s, t
}
