package opus

const predictorOrder = 24

// conceal makes up a frame from what came before it. It returns where it is in mem.
func (c *celtDecoder) conceal(n, size int) int {
	var at int
	if c.concealed >= 40 || c.start != 0 || c.noPitch {
		at = c.concealNoise(n, size)
	} else {
		at = c.concealPitch(n)
		c.unfold = true
	}
	c.lost = min(10000, c.lost+1<<uint(size))
	c.concealed = min(10000, c.concealed+1<<uint(size))
	return at
}

// concealNoise fills the bands with noise that fades to that of the background.
func (c *celtDecoder) concealNoise(n, size int) int {
	at := c.advance(n)
	if c.unfold {
		c.fold(at)
	}
	decay := 0.0625 * float32(int(1)<<uint(size))
	if c.kind != frameNoise {
		decay += max(1, float32(min(160, c.lost))*0.0625)
	}
	f := &celtFrame{size: size, start: c.start, end: max(c.start, c.end), channels: c.channels}
	seed := c.seed
	for j := range c.channels {
		for i := c.start; i < c.end; i++ {
			c.energy[j][i] = max(c.background[j][i], c.energy[j][i]-decay)
			x := c.x[j][int(bandEdges[i])<<uint(size) : int(bandEdges[i+1])<<uint(size)]
			for k := range x {
				seed = random(seed)
				x[k] = float32(int32(seed) >> 20)
			}
			renormalize(x, 1)
		}
	}
	c.seed = seed
	c.synthesize(f, at, false)
	for j := range c.channels {
		c.applyFilter(j, at, n, c.filter)
	}
	c.filterBefore = c.filter
	c.unfold, c.noPitch = false, true
	c.kind = frameNoise
	return at
}

// concealPitch repeats the last period of the signal.
func (c *celtDecoder) concealPitch(n int) int {
	const half = shortBlock / 2
	fresh := c.kind != framePeriodic
	fade := float32(1)
	if fresh {
		c.period = c.findPeriod()
	} else if c.concealed*shortBlock >= c.period {
		fade = 0.8
	}
	size := max(1024, 2*c.period)
	end := c.at
	var signal [predictorOrder + 1440]float32
	var excitation [1440]float32
	var tails [2][half]float32
	for j := range c.channels {
		copy(tails[j][:], c.mem[j][end:])
	}
	at := c.advance(n)
	length := n + shortBlock
	for j := range c.channels {
		buf := c.mem[j]
		period := c.period
		copy(signal[:], buf[at-size-predictorOrder:at])
		sig := signal[predictorOrder:][:size]
		exc := excitation[:size]
		p := &c.predictor[j]
		if fresh {
			var ac [predictorOrder + 1]float32
			correlate(ac[:], sig[size-1024:], true)
			ac[0] *= 1.0001
			for i := 1; i < len(ac); i++ {
				ac[i] -= float32(float32(ac[i]*(0.008*0.008)*float32(i)) * float32(i))
			}
			predict(p[:], ac[:])
		}
		// Signal has the samples before sig as well.
		for i := range exc {
			v := sig[i]
			for k, w := range p {
				v += float32(w * signal[predictorOrder+i-1-k])
			}
			exc[i] = v
		}
		energy := func(from int) float32 {
			e := float32(1)
			for _, v := range exc[from : from+period] {
				e += float32(v * v)
			}
			return e
		}
		if fresh {
			e1, e2 := energy(size-period), energy(size-2*period)
			c.decay[j] = root(min(e1, e2) / e2)
		}
		decay := c.decay[j]
		// Repeat several periods if they are as loud.
		e0 := energy(size - period)
		k := 2
		for ; k <= size/period; k++ {
			e := energy(size - k*period)
			if e < 0.25*e0 || e0 < 0.25*e {
				break
			}
		}
		period *= k - 1

		weight := fade * decay
		before := float32(0)
		dst := buf[at:][:length]
		for i, l := 0, 0; i < length; i, l = i+1, l+1 {
			if l >= period {
				l -= period
				weight *= decay
			}
			dst[i] = weight * exc[size-period+l]
			v := weight * sig[size-period+l]
			before += float32(v * v)
		}
		var state [predictorOrder]float32 // the output, last first
		for i := range state {
			state[i] = buf[at-1-i]
		}
		after := float32(0)
		for i := range dst {
			v := dst[i]
			for k, w := range p {
				v -= float32(w * state[k])
			}
			copy(state[1:], state[:predictorOrder-1])
			state[0] = v
			dst[i] = v
			after += float32(v * v)
		}
		if !(before > 0.2*after) {
			// It got much louder, so something is wrong.
			clear(dst)
		} else if before < after {
			ratio := root((before + 1) / (after + 1))
			for i := range shortBlock {
				dst[i] *= 1 - float32(window[i]*(1-ratio))
			}
			for i := shortBlock; i < length; i++ {
				dst[i] *= ratio
			}
		}
		if c.kind == frameNormal {
			// Mix in the end of the last good frame.
			var tmp [shortBlock]float32
			filter := c.filterBefore
			inverse := filter
			inverse.gain = -filter.gain
			comb(tmp[:], buf, 0, at, shortBlock, inverse, inverse, false)
			for i := range half {
				w1, w2 := window[i], window[shortBlock-1-i]
				x2 := tails[j][i]
				x1 := float32(w2*tmp[shortBlock-1-i]) - float32(w1*tmp[i])
				dst[i] = float32(w2*x2) - float32(w1*x1)
				dst[shortBlock-1-i] = float32(w1*x2) + float32(w2*x1)
			}
			comb(buf, buf, at, at, shortBlock, filter, filter, false)
		}
	}
	c.kind = framePeriodic
	return at
}

// fold prepares the end of a made up frame for a frame that follows, as if it was cut
// off in the middle of a window.
func (c *celtDecoder) fold(at int) {
	for j := range c.channels {
		var tmp [shortBlock]float32
		before, next := c.filterBefore, c.filter
		before.gain, next.gain = -before.gain, -next.gain
		comb(tmp[:], c.mem[j], 0, at, shortBlock, before, next, false)
		for i := range shortBlock / 2 {
			c.mem[j][at+i] = float32(window[i]*tmp[shortBlock-1-i]) + float32(window[shortBlock-1-i]*tmp[i])
		}
	}
}

// correlate sets ac[i] to the product of x with itself i samples later. The ends of x
// can be faded.
func correlate(ac, x []float32, faded bool) {
	var tmp [1024]float32
	if faded {
		x = tmp[:copy(tmp[:], x)]
		for i, w := range window {
			x[i] *= w
			x[len(x)-1-i] *= w
		}
	}
	for i := range ac {
		ac[i] = dot(x[i:], x[:len(x)-i])
	}
}

// predict finds the best linear predictor by the algorithm of Levinson and Durbin.
func predict(p, ac []float32) {
	clear(p)
	if ac[0] <= 1e-10 {
		return
	}
	left := ac[0]
	for i := range p {
		r := ac[i+1]
		for j := range i {
			r += float32(p[j] * ac[i-j])
		}
		r = -r / left
		p[i] = r
		for j := range (i + 1) >> 1 {
			a, b := p[j], p[i-1-j]
			p[j] = a + float32(r*b)
			p[i-1-j] = b + float32(r*a)
		}
		left -= float32(float32(r*r) * left)
		if left <= 0.001*ac[0] {
			break
		}
	}
}

// findPeriod returns the most likely period of the signal, from 100 to 720 samples.
func (c *celtDecoder) findPeriod() int {
	const (
		longest  = 720
		shortest = 100
		n        = history / 2
	)
	var x [n]float32
	for j := range c.channels {
		halve(x[:], c.mem[j][c.at-history:c.at])
	}
	flatten(x[:])
	return longest - searchPeriod(x[longest/2:], x[:], history-longest, longest-shortest)
}

// halve adds x at half its rate to dst.
func halve(dst, x []float32) {
	dst[0] += float32(0.25*x[1]) + float32(0.5*x[0])
	addHalves(dst[1:], x[1:])
}

// addHalvesGo adds the weighted means of three numbers, of which the last one is also the first of the
// next three.
func addHalvesGo(dst, x []float32) {
	for i := range dst {
		v := x[2*i:][:3]
		dst[i] += float32(0.25*(v[0]+v[2])) + float32(0.5*v[1])
	}
}

// products sets each number of out to the product of x and y from that place on.
func products(out, x, y []float32) {
	i := 0
	for ; i+3 <= len(out); i += 3 {
		out[i], out[i+1], out[i+2] = dots(x, y[i:], y[i+1:], y[i+2:])
	}
	for ; i < len(out); i++ {
		out[i] = dot(x, y[i:])
	}
}

// flatten makes the spectrum of x flat.
func flatten(x []float32) {
	var ac [5]float32
	correlate(ac[:], x, false)
	ac[0] *= 1.0001
	for i := 1; i < len(ac); i++ {
		v := 0.008 * float32(i)
		ac[i] -= float32(float32(ac[i]*v) * v)
	}
	var p [4]float32
	predict(p[:], ac[:])
	w := float32(1)
	for i := range p {
		w *= 0.9
		p[i] *= w
	}
	q := [5]float32{p[0] + 0.8, p[1] + 0.8*p[0], p[2] + 0.8*p[1], p[3] + 0.8*p[2], 0.8 * p[3]}
	filterFive(x, &q)
}

// searchPeriod finds where x, of n/2 values, is most like y, among most/2 places.
func searchPeriod(x, y []float32, n, most int) int {
	var xs, ys, matches [512]float32
	x4, y4, match := xs[:n/4], ys[:(n+most)/4], matches[:most/2]
	for i := range x4 {
		x4[i] = x[2*i]
	}
	for i := range y4 {
		y4[i] = y[2*i]
	}
	products(match[:most/4], x4, y4)
	a, b := bestPeriods(match[:most/4], y4, n/4)
	for i := range match {
		match[i] = 0
		if d := i - 2*a; d < -2 || d > 2 {
			if d := i - 2*b; d < -2 || d > 2 {
				continue
			}
		}
		match[i] = max(-1, dot(x[:n/2], y[i:]))
	}
	a, _ = bestPeriods(match, y, n/2)
	shift := 0
	if a > 0 && a < most/2-1 {
		u, v, w := match[a-1], match[a], match[a+1]
		if w-u > 0.7*(v-u) {
			shift = 1
		} else if u-w > 0.7*(v-w) {
			shift = -1
		}
	}
	return 2*a - shift
}

func bestPeriods(match, y []float32, n int) (first, second int) {
	second = 1
	num := [2]float32{-1, -1}
	den := [2]float32{}
	energy := 1 + dot(y[:n], y[:n])
	for i, m := range match {
		if m > 0 {
			v := m * 1e-12
			v *= v
			if v*den[1] > num[1]*energy {
				if v*den[0] > num[0]*energy {
					num[1], den[1], second = num[0], den[0], first
					num[0], den[0], first = v, energy, i
				} else {
					num[1], den[1], second = v, energy, i
				}
			}
		}
		if i+n < len(y) {
			energy = max(1, energy+float32(y[i+n]*y[i+n])-float32(y[i]*y[i]))
		}
	}
	return first, second
}
