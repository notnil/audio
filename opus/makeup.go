package opus

import "slices"

// concealer makes up frames of speech that were lost.
type concealer struct {
	rate    int
	period  int32 // with 8 bits behind the point
	pitch   [taps]int16
	predict [maxOrder]int16
	scale   int32
	gains   [2]int32
	parts   int
	part    int

	seed   int32
	noise  int16 // its part in the excitation
	lost   bool
	energy int32 // of the frame that was made up
	shift  int
}

func (p *concealer) prepare(v *voice) {
	if p.rate != v.rate {
		p.period = int32(v.size) << 7
		p.gains = [2]int32{1 << 16, 1 << 16}
		p.part, p.parts = 20, 2
		p.rate = v.rate
	}
}

// update remembers what is needed when the next frame is lost.
func (p *concealer) update(v *voice, c *speechControl) {
	p.prepare(v)
	p.pitch = [taps]int16{}
	if v.symbols.kind == voiced {
		best := int32(0)
		for j := 0; j < v.parts && j*v.part < c.lags[v.parts-1]; j++ {
			sum := int32(0)
			for _, w := range c.pitch[v.parts-1-j] {
				sum += int32(w)
			}
			if sum > best {
				best = sum
				p.period = int32(c.lags[v.parts-1-j]) << 8
			}
		}
		w := int32(int16(best))
		if best < 11469 {
			w = mulBB(w, 11469<<10/max(best, 1)) >> 10
		} else if best > 15565 {
			w = mulBB(w, 15565<<14/best) >> 14
		}
		p.pitch[taps/2] = int16(w)
	} else {
		p.period = int32(v.rate) * 18 << 8
	}
	p.predict = c.predict[1]
	p.scale = c.scale
	p.gains = [2]int32(c.gains[v.parts-2:])
	p.part, p.parts = v.part, v.parts
}

// makeUp makes a frame from the pitch of the last one and pieces of its excitation.
func (v *voice) makeUp(c *speechControl, out []int16) {
	p := &v.conceal
	p.prepare(v)
	order := v.book.order
	gain := [2]int32{p.gains[0] >> 6, p.gains[1] >> 6}
	if v.fresh {
		p.predict = [maxOrder]int16{}
	}
	// Take the noise from the quieter one of the last two parts.
	var parts [2][maxSpeech / 4]int16
	for k := range parts {
		for i, e := range v.excitation[(k+v.parts-2)*v.part:][:v.part] {
			parts[k][i] = int16(clamp16(mulWW(e, gain[k]) >> 8))
		}
	}
	e1, s1 := loudness(parts[0][:v.part])
	e2, s2 := loudness(parts[1][:v.part])
	from := p.parts
	if e1>>uint(s2) < e2>>uint(s1) {
		from--
	}
	noise := v.excitation[max(0, from*p.part-128):][:128]

	often := min(1, v.lost)
	decay := [2]int32{32440, 31130}[often]
	quieter := [2]int32{32440, 29491}[often]
	if v.previousKind == voiced {
		quieter = [2]int32{31130, 26214}[often]
	}
	predictor := p.predict[:order]
	widen(predictor, 64881)
	weight := p.noise
	if v.lost == 0 {
		weight = 1 << 14
		if v.previousKind == voiced {
			for _, w := range p.pitch {
				weight -= w
			}
			weight = max(3277, weight)
			weight = int16(mulBB(int32(weight), p.scale) >> 14)
		} else {
			g := min(1<<30>>3, inverseGain(predictor))
			g = max(1<<30>>8, g) << 3
			quieter = mulWB(g, quieter) >> 14
		}
	}

	seed := p.seed
	lag := int(round(p.period, 8))
	start := v.memory - lag - order - taps/2
	var white [maxSpeech]int16
	whiten(white[start:v.memory], v.out[start:], predictor)
	inv := min(inverse(p.gains[1], 46), (1<<31-1)>>1)
	var past [2 * maxSpeech]int32
	for i := start + order; i < v.memory; i++ {
		past[i] = mulWB(inv, int32(white[i]))
	}
	at := v.memory
	for range v.parts {
		for range v.part {
			x := past[at-lag-2:][:taps]
			sum := int32(2)
			for j, w := range p.pitch {
				sum += mulWB(x[4-j], int32(w))
			}
			seed = randomLinear(seed)
			past[at] = (sum + mulWB(noise[seed>>25&127], int32(weight))) << 2
			at++
		}
		for j, w := range p.pitch {
			p.pitch[j] = int16(mulBB(decay, int32(w)) >> 15)
		}
		weight = int16(mulBB(int32(weight), quieter) >> 15)
		p.period += mulWB(p.period, 655)
		p.period = min(p.period, int32(v.rate)*18<<8)
		lag = int(round(p.period, 8))
	}

	var state [maxOrder + maxSpeech/4]int32
	copy(state[:], v.state[:])
	for k := range v.parts {
		speak(out[k*v.part:][:v.part], past[v.memory+k*v.part:], &state, predictor, gain[1])
		copy(state[:maxOrder], state[v.part:])
	}
	copy(v.state[:], state[:])
	p.seed, p.noise = seed, weight
	for i := range c.lags {
		c.lags[i] = lag
	}
}

// glue lets a frame after a lost one start as quietly.
func (p *concealer) glue(out []int16, lost bool) {
	if lost {
		p.energy, p.shift = loudness(out)
		p.lost = true
		return
	}
	if !p.lost {
		return
	}
	p.lost = false
	energy, shift := loudness(out)
	if shift > p.shift {
		p.energy >>= uint(shift - p.shift)
	} else {
		energy >>= uint(p.shift - shift)
	}
	if energy <= p.energy {
		return
	}
	lz := zeros(p.energy) - 1
	p.energy <<= uint(lz)
	energy >>= uint(max(24-lz, 0))
	gain := roughRoot(p.energy/max(energy, 1)) << 4
	slope := (1<<16 - gain) / int32(len(out)) << 2
	for i, v := range out {
		out[i] = int16(mulWB(gain, int32(v)))
		if gain += slope; gain > 1<<16 {
			break
		}
	}
}

// comfort fills lost frames with noise like that of the pauses before.
type comfort struct {
	rate       int
	excitation [maxSpeech]int32
	spectrum   [maxOrder]int16
	gain       int32
	state      [maxOrder]int32
	seed       int32
}

func (v *voice) addComfort(c *speechControl, out []int16) {
	n := &v.comfort
	order := v.book.order
	if n.rate != v.rate {
		step := (1<<15 - 1) / int32(order+1)
		for i := range order {
			n.spectrum[i] = int16(int32(i+1) * step)
		}
		n.gain, n.seed, n.rate = 0, 3176576, v.rate
	}
	if v.lost == 0 {
		if v.previousKind == silenceOrNoise {
			for i := range order {
				n.spectrum[i] += int16(mulWB(int32(v.spectrum[i])-int32(n.spectrum[i]), 16348))
			}
			gains := c.gains[:v.parts]
			loudest := slices.Index(gains, slices.Max(gains))
			copy(n.excitation[v.part:], n.excitation[:(v.parts-1)*v.part])
			copy(n.excitation[:], v.excitation[loudest*v.part:][:v.part])
			for _, g := range gains {
				n.gain += mulWB(g-n.gain, 4634)
				if mulWW(n.gain, 46396) > g {
					n.gain = g
				}
			}
		}
		clear(n.state[:order]) // not all for order 10, like the reference decoder
		return
	}
	gain := mulWW(int32(v.conceal.noise), v.conceal.gains[1])
	if gain >= 1<<21 || n.gain > 1<<23 {
		gain = mulTT(n.gain, n.gain) - mulTT(gain, gain)<<5
		gain = roughRoot(gain) << 16
	} else {
		gain = mulWW(n.gain, n.gain) - mulWW(gain, gain)<<5
		gain = roughRoot(gain) << 8
	}
	mask := int32(255)
	for int(mask) > len(out) {
		mask >>= 1
	}
	var excitation [maxSpeech]int32
	for i := range out {
		n.seed = randomLinear(n.seed)
		excitation[i] = n.excitation[n.seed>>24&mask]
	}
	var predictor [maxOrder]int16
	spectrumToFilter(predictor[:order], n.spectrum[:order])
	var state [maxOrder + maxSpeech/4]int32
	copy(state[:], n.state[:])
	var part [maxSpeech / 4]int16
	for at := 0; at < len(out); at += v.part {
		speak(part[:v.part], excitation[at:], &state, predictor[:order], gain>>6)
		for i, x := range part[:v.part] {
			out[at+i] = int16(clamp16(int32(out[at+i]) + int32(x)))
		}
		copy(state[:maxOrder], state[v.part:])
	}
	copy(n.state[:], state[:])
}
