package opus

import "math"

// shaper is what the quantizer of the excitation remembers. It shapes the noise so
// that the speech covers it.
type shaper struct {
	out    [2 * maxSpeech]int16 // as decoded
	shaped [2 * maxSpeech]int32 // the error, for the noise between the harmonics
	state  [maxOrder]int32
	warped [shapeOrder]int32
	bass   int32
	error  int32
	lag    int
	gain   int32
}

const delay = 40 // samples until a decision is made, at most

// path is one of the ways to round the samples so far.
type path struct {
	state  [maxOrder + maxSpeech/4]int32
	warped [shapeOrder]int32
	past   [delay]pathSample
	bass   int32
	error  int32
	seed   int32
	first  int32 // the seed at the start
	cost   int32
}

type pathSample struct {
	seed, pulse, out, excitation, shaped int32
}

// step is one of two ways to go on.
type step struct {
	pulse, cost, out, bass, error, shaped, excitation int32
}

func subSat(a, b int32) int32 { return clamp32(int64(a) - int64(b)) }

// quantize finds the pulses of a frame. It changes the seed of s.
func (v *voiceEncoder) quantize(c *speechFrame, s *speechSymbols, m *shaper, pulses *[maxSpeech]int8, x []float32) {
	states := v.states
	var paths [4]path
	order := v.book.order
	for k := range states {
		p := &paths[k]
		p.seed = (int32(k) + s.seed) & 3
		p.first = p.seed
		p.bass, p.error = m.bass, m.error
		p.past[0].shaped = m.shaped[v.memory-1]
		copy(p.state[:], m.state[:])
		p.warped = m.warped
	}
	var q quantizer
	q.voiced = s.kind == voiced
	q.offset = offsetOf(s)
	q.lambda = nearest(c.rate * 1024)
	q.warp = v.warp
	q.predict = c.predict[1]
	q.order = order
	q.delay = min(delay, v.part)
	if q.voiced {
		for _, lag := range c.lags[:v.parts] {
			q.delay = min(q.delay, lag-taps/2-1)
		}
	} else if m.lag > 0 {
		q.delay = min(q.delay, m.lag-taps/2-1)
	}

	var gains [4]int32
	for k := range v.parts {
		gains[k] = nearest(c.gain[k] * 65536)
	}
	var past [2 * maxSpeech]int32 // excitation, for the pitch filter
	lag := m.lag
	newest := 0
	at := v.memory // in past
	for k := range v.parts {
		if s.blend < 4 {
			q.predict = c.predict[k>>1]
		}
		for i, f := range c.pitch[k] {
			q.pitch[i] = int32(f)
		}
		q.shape = [shapeOrder]int32{}
		for i, f := range c.shape[k][:v.shapeOrder] {
			q.shape[i] = nearest(f * 8192)
		}
		q.shapeOrder = v.shapeOrder
		harmonic := nearest(c.harmonic[k] * 16384)
		q.harmonicSide, q.harmonicMid = harmonic>>2, harmonic>>1
		q.slope = nearest(c.slope[k] * 16384)
		q.bassMA = int32(int16(nearest(c.bassMA[k] * 16384)))
		q.bassAR = int32(int16(nearest(c.bassAR[k] * 16384)))

		start := v.memory + k*v.part
		gain := gains[k]
		inv := inverse(max(gain, 1), 47)
		scale := round(inv, 5)
		var in [maxSpeech / 4]int32
		for i, y := range x[k*v.part:][:v.part] {
			in[i] = mulWW(int32(int16(nearest(y))), scale)
		}
		whitened := false
		if q.voiced {
			lag = c.lags[k]
			if k == 0 || k == 2 && s.blend < 4 {
				if k == 2 {
					// Decide for the first half.
					p := &paths[bestPath(paths[:states])]
					for i := range paths[:states] {
						if &paths[i] != p {
							paths[i].cost += math.MaxInt32 >> 4
						}
					}
					m.decide(p, pulses, start, v.memory, q.delay, newest, gains[1], 14)
				}
				from := v.memory - lag - order - taps/2
				var white [maxSpeech]int16
				whiten(white[from:v.memory], m.out[from+k*v.part:], q.predict[:order])
				whitened = true
				at = v.memory
				if k == 0 {
					inv = mulWB(inv, c.scale) << 2
				}
				for i := at - lag - taps/2; i < at; i++ {
					past[i] = mulWB(inv, int32(white[i]))
				}
			}
		}
		if gain != m.gain {
			f := divide(m.gain, gain, 16)
			for i := start - v.memory; i < start; i++ {
				m.shaped[i] = mulWW(f, m.shaped[i])
			}
			if q.voiced && !whitened {
				for i := at - lag - taps/2; i < at-q.delay; i++ {
					past[i] = mulWW(f, past[i])
				}
			}
			for i := range paths[:states] {
				paths[i].rescale(f)
			}
			m.gain = gain
		}
		q.gain = gain >> 6
		q.lag = lag
		q.quantize(paths[:states], m, in[:v.part], past[:], at, start, pulses[:], start-v.memory, k > 0 && !(k == 2 && whitened), &newest)
		at += v.part
	}
	p := &paths[bestPath(paths[:states])]
	s.seed = p.first
	m.decide(p, pulses, v.memory+v.size, v.memory, q.delay, newest, gains[v.parts-1]>>6, 8)
	copy(m.state[:], p.state[:])
	m.warped = p.warped
	m.bass, m.error = p.bass, p.error
	m.lag = c.lags[v.parts-1]
	copy(m.out[:v.memory], m.out[v.size:])
	copy(m.shaped[:v.memory], m.shaped[v.size:])
}

func bestPath(paths []path) int {
	best := 0
	for i := range paths {
		if paths[i].cost < paths[best].cost {
			best = i
		}
	}
	return best
}

func (p *path) rescale(f int32) {
	p.bass = mulWW(f, p.bass)
	p.error = mulWW(f, p.error)
	for i := range maxOrder {
		p.state[i] = mulWW(f, p.state[i])
	}
	for i := range p.warped {
		p.warped[i] = mulWW(f, p.warped[i])
	}
	for i := range p.past {
		p.past[i].excitation = mulWW(f, p.past[i].excitation)
		p.past[i].shaped = mulWW(f, p.past[i].shaped)
	}
}

// decide takes over the last samples of a path, which end at a place in m. The
// gain has shift+2 bits behind the point.
func (m *shaper) decide(p *path, pulses *[maxSpeech]int8, end, memory, n, newest int, gain int32, shift uint) {
	k := newest + n
	for i := end - n; i < end; i++ {
		k--
		o := &p.past[k%delay]
		pulses[i-memory] = int8(round(o.pulse, 10))
		m.out[i] = int16(clamp16(round(mulWW(o.out, gain), shift)))
		m.shaped[i] = o.shaped
	}
}

// quantizer has the filters for one part.
type quantizer struct {
	voiced       bool
	order        int
	shapeOrder   int
	delay        int
	lag          int
	offset       int32
	lambda       int32
	warp         int32
	predict      [maxOrder]int16
	pitch        [taps]int32
	shape        [shapeOrder]int32
	harmonicSide int32
	harmonicMid  int32
	slope        int32
	bassMA       int32
	bassAR       int32
	gain         int32
	gains        [delay]int32
}

// choose returns the two best ways to round r.
func (q *quantizer) choose(r int32) (a, b, costA, costB int32) {
	r = min(max(r, -31<<10), 30<<10)
	d := r - q.offset
	k := d >> 10
	if q.lambda > 2048 {
		// Prefer small values.
		less := q.lambda/2 - 512
		switch {
		case d > less:
			k = (d - less) >> 10
		case d < -less:
			k = (d + less) >> 10
		case d < 0:
			k = -1
		default:
			k = 0
		}
	}
	const adjust = 80
	switch {
	case k > 0:
		a = k<<10 - adjust + q.offset
		b = a + 1024
	case k == 0:
		a = q.offset
		b = a + 1024 - adjust
	case k == -1:
		b = q.offset
		a = b - (1024 - adjust)
	default:
		a = k<<10 + adjust + q.offset
		b = a + 1024
	}
	costA, costB = mulBB(abs(a), q.lambda), mulBB(abs(b), q.lambda)
	d = r - a
	costA = (costA + mulBB(d, d)) >> 10
	d = r - b
	costB = (costB + mulBB(d, d)) >> 10
	if costA < costB {
		return a, b, costA, costB
	}
	return b, a, costB, costA
}

func (q *quantizer) quantize(paths []path, m *shaper, in, past []int32, at, start int, pulses []int8, first int, early bool, newest *int) {
	var steps [4][2]step
	slot := *newest
	for i, x := range in {
		pitch, harmonic := int32(0), int32(0)
		if q.voiced {
			p := (*[taps]int32)(past[at+i-q.lag-2:])
			pitch = 2 + mulWB(p[4], q.pitch[0]) + mulWB(p[3], q.pitch[1]) + mulWB(p[2], q.pitch[2]) +
				mulWB(p[1], q.pitch[3]) + mulWB(p[0], q.pitch[4])
			pitch <<= 1
		}
		if q.lag > 0 {
			p := (*[3]int32)(m.shaped[start+i-q.lag-1:])
			harmonic = mulWB(addSat(p[2], p[0]), q.harmonicSide) + mulWB(p[1], q.harmonicMid)
			harmonic = pitch - harmonic<<2
		}
		for k := range paths {
			p := &paths[k]
			p.seed = randomLinear(p.seed)
			guess := int32(q.order >> 1)
			state := (*[maxOrder]int32)(p.state[i:])
			for j, f := range q.predict[:q.order] {
				guess += mulWB(state[15-j], int32(f))
			}
			guess <<= 4

			w := &p.warped
			b := p.error + mulWB(w[0], q.warp)
			a := w[0] + mulWB(w[1]-b, q.warp)
			w[0] = b
			noise := int32(q.shapeOrder>>1) + mulWB(b, q.shape[0])
			for j := 2; j < q.shapeOrder; j += 2 {
				b = w[j-1] + mulWB(w[j]-a, q.warp)
				w[j-1] = a
				noise += mulWB(a, q.shape[j-1])
				a = w[j] + mulWB(w[j+1]-b, q.warp)
				w[j] = b
				noise += mulWB(b, q.shape[j])
			}
			w[q.shapeOrder-1] = a
			noise += mulWB(a, q.shape[q.shapeOrder-1])
			noise = (noise<<1 + mulWB(p.bass, q.slope)) << 2
			bass := (mulWB(p.past[slot].shaped, q.bassMA) + mulWB(p.bass, q.bassAR)) << 2

			r := round(subSat(harmonic+guess, addSat(noise, bass)), 4)
			r = x - r
			if p.seed < 0 {
				r = -r
			}
			s := &steps[k]
			s[0].pulse, s[1].pulse, s[0].cost, s[1].cost = q.choose(r)
			for j := range s {
				s := &s[j]
				s.cost += p.cost
				e := s.pulse << 4
				if p.seed < 0 {
					e = -e
				}
				s.excitation = e + pitch
				s.out = s.excitation + guess
				s.error = s.out - x<<4
				s.bass = s.error - noise
				s.shaped = subSat(s.bass, bass)
			}
		}

		if slot--; slot < 0 {
			slot = delay - 1
		}
		oldest := (slot + q.delay) % delay
		best := 0
		for k := range paths {
			if steps[k][0].cost < steps[best][0].cost {
				best = k
			}
		}
		// Paths that began in another way cannot go on.
		seed := paths[best].past[oldest].seed
		for k := range paths {
			if paths[k].past[oldest].seed != seed {
				steps[k][0].cost += math.MaxInt32 >> 4
				steps[k][1].cost += math.MaxInt32 >> 4
			}
		}
		// The best second way replaces the worst first one.
		worst, second := 0, 0
		for k := range paths {
			if steps[k][0].cost > steps[worst][0].cost {
				worst = k
			}
			if steps[k][1].cost < steps[second][1].cost {
				second = k
			}
		}
		if steps[second][1].cost < steps[worst][0].cost {
			if worst != second {
				from, to := &paths[second], &paths[worst]
				copy(to.state[i:][:maxOrder], from.state[i:][:maxOrder])
				to.warped, to.past = from.warped, from.past
				to.seed, to.first = from.seed, from.first
			}
			steps[worst][0] = steps[second][1]
		}
		if early || i >= q.delay {
			o := &paths[best].past[oldest]
			j := i - q.delay
			pulses[first+j] = int8(round(o.pulse, 10))
			m.out[start+j] = int16(clamp16(round(mulWW(o.out, q.gains[oldest]), 8)))
			m.shaped[start+j] = o.shaped
			past[at+j] = o.excitation
		}
		for k := range paths {
			p, s := &paths[k], &steps[k][0]
			p.bass, p.error, p.cost = s.bass, s.error, s.cost
			p.state[maxOrder+i] = s.out
			p.seed += round(s.pulse, 10)
			p.past[slot] = pathSample{p.seed, s.pulse, s.out, s.excitation << 1, s.shaped}
		}
		q.gains[slot] = q.gain
	}
	for k := range paths {
		copy(paths[k].state[:maxOrder], paths[k].state[len(in):])
	}
	*newest = slot
}
