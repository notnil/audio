package opus

import "math"

// This file has what the encoder looks at in a frame of music to make its choices.
// They follow those of libopus, whose constants were found by listening.

func log2(x float32) float32 { return float32(math.Log2(float64(x))) }

func floor(x float32) int { return int(math.Floor(float64(x))) }

func clamp(x, low, high float32) float32 { return max(low, min(x, high)) }

// smear has 6·64/x.
var smear = [128]uint8{
	255, 255, 156, 110, 86, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
	23, 22, 21, 20, 19, 18, 17, 16, 16, 15, 15, 14, 13, 13, 12, 12,
	12, 12, 11, 11, 11, 10, 10, 10, 9, 9, 9, 9, 9, 9, 8, 8,
	8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6,
	6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5,
	5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
	4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3,
	3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2,
}

// attack looks for sudden sounds that short blocks are better for. Strength is up to 1.
// With weak, it reports those that are not too sudden separately.
func (c *celtEncoder) attack(n int, tone, purity float32, weak bool) (found, foundWeak bool, strength float32, channel int) {
	decay := float32(0.0625) // after a loud sound, 6.7 dB for each ms
	if weak {
		decay = 0.03125
	}
	most := 0
	tmp := c.scratch[:n]
	half := n / 2
	for j := range c.channels {
		// Without low frequencies.
		in := c.in[j][:n]
		var m0, m1 float32
		for i, x := range in {
			tmp[i] = m0 + x
			m := m0
			m0 = m0 - x + float32(0.5*m1)
			m1 = x - m
		}
		clear(tmp[:12])
		var mean, m, peak float32
		for i := range half {
			a, b := tmp[2*i], tmp[2*i+1]
			e := float32(a*a) + float32(b*b)
			mean += e
			m = e + float32((1-decay)*m)
			tmp[i] = decay * m
		}
		m = 0
		for i := half - 1; i >= 0; i-- {
			// Before a loud sound, 13.9 dB for each ms.
			m = tmp[i] + float32(0.875*m)
			tmp[i] = 0.125 * m
			peak = max(peak, tmp[i])
		}
		// Compare the energy with its harmonic mean.
		mean = root(mean * peak * 0.5 * float32(half))
		norm := 64 * float32(half) / (1e-15 + mean)
		sum := 0
		for i := 12; i < half-5; i += 4 {
			sum += int(smear[int(clamp(norm*(tmp[i]+1e-15), 0, 127))])
		}
		if sum = 64 * sum * 4 / (6 * (half - 17)); sum > most {
			most, channel = sum, j
		}
	}
	found = most > 200
	if purity > 0.98 && tone < 0.026 {
		// Part of a period of a very low tone.
		found, most = false, 0
	}
	if weak && found && most < 600 {
		found, foundWeak = false, true
	}
	t := min(163, max(0, root(float32(27*most))-42))
	return found, foundWeak, root(max(0, float32(0.0069*t)-0.139)), channel
}

// rises tells if there is much more energy than in the frame before.
func (c *celtEncoder) rises(f *celtFrame, energy *[2][bandCount]float32) bool {
	var old [bandCount]float32
	for i := f.start; i < f.end; i++ {
		old[i] = c.energy[0][i]
		if f.channels == 2 {
			old[i] = max(old[i], c.energy[1][i])
		}
		if i > f.start {
			old[i] = max(old[i], old[i-1]-1)
		}
	}
	for i := f.end - 2; i >= f.start; i-- {
		old[i] = max(old[i], old[i+1]-1)
	}
	sum := float32(0)
	from := max(2, f.start)
	for j := range f.channels {
		for i := from; i < f.end-1; i++ {
			sum += max(0, max(0, energy[j][i])-max(0, old[i]))
		}
	}
	return sum/float32(f.channels*(f.end-1-from)) > 1
}

// findTone looks for a single tone. It returns its frequency, in radians for each
// sample, or -1, and how pure it is.
func (c *celtEncoder) findTone(n int) (frequency, purity float32) {
	x := c.scratch[:n]
	copy(x, c.in[0][:n])
	if c.channels == 2 {
		addTo(x, c.in[1][:n])
	}
	delay := 1
	a, b, ok := resonance(x, delay)
	for delay <= 16 && (!ok || a > 1 && b < 0) {
		delay *= 2
		a, b, ok = resonance(x, delay)
	}
	if ok && float32(a*a)+float32(3.999999*b) < 0 {
		return float32(math.Acos(float64(0.5*a))) / float32(delay), -b
	}
	return -1, 0
}

// resonance predicts samples from the two before, that are delay apart.
func resonance(x []float32, delay int) (a, b float32, ok bool) {
	n := len(x)
	m := n - 2*delay
	r00 := dot(x[:m], x[:m])
	r01 := dot(x[:m], x[delay:])
	r02 := dot(x[:m], x[2*delay:])
	edge := func(p, q int) (sum float32) {
		for i := range delay {
			sum += float32(x[n+i-p]*x[n+i-q]) - float32(x[2*delay-p+i]*x[2*delay-q+i])
		}
		return sum
	}
	r11 := r00 + edge(2*delay, 2*delay)
	r22 := r11 + edge(delay, delay)
	r12 := r01 + edge(2*delay, delay)
	r00, r01, r11, r02, r12 = r00+r22, r01+r12, 2*r11, 2*r02, r12+r01
	den := float32(r00*r11) - float32(r01*r01)
	if den < 0.001*float32(r00*r11) {
		return 0, 0, false
	}
	b = clamp((float32(r02*r11)-float32(r01*r12))/den, -1, 1)
	a = clamp((float32(r00*r12)-float32(r02*r01))/den, -1.999999, 1.999999)
	return a, b, true
}

// findPitch looks for the period of the sound, in mem that has n new samples at its end.
func (c *celtEncoder) findPitch(n int) (period int, gain float32) {
	x := c.scratch[:(longestPeriod+n)/2]
	clear(x)
	for j := range c.channels {
		halve(x, c.mem[j][:longestPeriod+n])
	}
	flatten(x)
	period = longestPeriod - searchPeriod(x[longestPeriod/2:], x, n, longestPeriod-3*minPeriod)
	return shorterPeriod(x, n/2, period, c.filter)
}

// shorterPeriod checks if a fraction of the period is right too. N samples at the end of
// x, which has half the rate, are the new ones.
func shorterPeriod(x []float32, n, period int, before pitchFilter) (int, float32) {
	const longest, shortest = longestPeriod / 2, minPeriod / 2
	at := len(x) - n
	now := x[at:]
	match := func(t int) float32 { return dot(now, x[at-t:]) }
	first := min(period/2, longest-1)
	last := before.period / 2
	var energies [longest + 1]float32
	energy := dot(now, now)
	energies[0] = energy
	e := energy
	for i := 1; i <= longest; i++ {
		u, v := x[at-i], x[at+n-i]
		e = e + float32(u*u) - float32(v*v)
		energies[i] = max(0, e)
	}
	strength := func(xy, yy float32) float32 { return xy / root(1+float32(energy*yy)) }
	bestXY, bestYY := match(first), energies[first]
	g0 := strength(bestXY, bestYY)
	best, g := first, g0
	for k := 2; k <= 15; k++ {
		t := (2*first + k) / (2 * k)
		if t < shortest {
			break
		}
		// Another multiple must match as well.
		other := (2*[16]int{0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2}[k]*first + k) / (2 * k)
		if k == 2 {
			if other = first; t+first <= longest {
				other = first + t
			}
		}
		xy := 0.5 * (match(t) + match(other))
		yy := 0.5 * (energies[t] + energies[other])
		g1 := strength(xy, yy)
		bonus := float32(0)
		switch d := t - last; {
		case d >= -1 && d <= 1:
			bonus = before.gain
		case d >= -2 && d <= 2 && 5*k*k < first:
			bonus = 0.5 * before.gain
		}
		border := max(0.3, float32(0.7*g0)-bonus)
		if t < 3*shortest {
			border = max(0.4, float32(0.85*g0)-bonus)
		}
		if g1 > border {
			bestXY, bestYY, best, g = xy, yy, t, g1
		}
	}
	if best < 2*shortest {
		// Not if shorter ones match too: that is only a low sound.
		t1, t2 := best*5/8, best*6/8
		if strength(match(t1), energies[t1]) >= g || strength(match(t2), energies[t2]) >= g {
			g = 0
		}
	}
	gain := float32(1)
	if bestXY = max(0, bestXY); bestYY > bestXY {
		gain = bestXY / (bestYY + 1)
	}
	u, v, w := match(best-1), match(best), match(best+1)
	shift := 0
	if w-u > 0.7*(v-u) {
		shift = 1
	} else if u-w > 0.7*(v-w) {
		shift = -1
	}
	return max(2*best+shift, minPeriod), min(gain, g)
}

// chooseFilter finds a filter that removes the harmonics of the pitch and applies it. It
// returns the code for the gain. The new samples are after shortBlock older ones in c.in.
func (c *celtEncoder) chooseFilter(n int, enabled bool, room int, strength, tone, purity float32) (filter pitchFilter, code int) {
	period, gain := minPeriod, float32(0)
	switch {
	case enabled && purity > 0.99:
		if tone >= 3.1416 {
			tone = 3.141593 - tone
		}
		multiple := float32(1)
		for tone >= multiple*0.39 {
			multiple++
		}
		if tone > 0.006148 {
			period = min(floor(0.5+2*math.Pi*multiple/tone), longestPeriod-2)
		}
		gain = 0.75
	case enabled && c.effort >= 5:
		period, gain = c.findPitch(n)
		period = min(period, longestPeriod-2)
		gain *= 0.7
		switch {
		case c.losses > 8:
			gain = 0
		case c.losses > 4:
			gain *= 0.25
		case c.losses > 2:
			gain *= 0.5
		}
	}
	if c.sound.valid {
		gain *= c.sound.pitch
	}
	least := float32(0.2)
	if d := (period - c.filter.period) * 10; d > period || -d > period {
		least += 0.2
		if strength > 0.98 {
			gain = 0
		}
	}
	if room < 25 {
		least += 0.1
	}
	if room < 35 {
		least += 0.1
	}
	if c.filter.gain > 0.4 {
		least -= 0.1
	}
	if c.filter.gain > 0.55 {
		least -= 0.1
	}
	if gain < max(least, 0.2) {
		gain = 0
	} else {
		if d := gain - c.filter.gain; d < 0.1 && d > -0.1 {
			gain = c.filter.gain
		}
		code = max(0, min(7, floor(0.5+gain*32/3)-1))
		gain = 0.09375 * float32(code+1)
	}
	filter = pitchFilter{period: period, gain: gain, taps: c.taps}

	c.filter.period = max(c.filter.period, minPeriod)
	before, after := c.filter, filter
	before.gain, after.gain = -before.gain, -after.gain
	var sums [2][2]float32
	for j := range c.channels {
		in, mem := c.in[j], c.mem[j]
		copy(in[:shortBlock], c.tail[j][:])
		sums[j][0] = sumAbs(mem[longestPeriod : longestPeriod+n])
		comb(in, mem, shortBlock, longestPeriod, n, before, after, true)
		sums[j][1] = sumAbs(in[shortBlock : shortBlock+n])
	}
	undo := sums[0][1] > sums[0][0]
	if c.channels == 2 {
		a, b := sums[0][0], sums[1][0]
		u := float32(float32(0.25*gain)*a) + float32(0.01*b)
		v := float32(float32(0.25*gain)*b) + float32(0.01*a)
		worse := sums[0][1]-a > u || sums[1][1]-b > v
		undo = worse || a-sums[0][1] < u && b-sums[1][1] < v
	}
	if undo {
		filter.gain, after.gain, code = 0, 0, 0
		for j := range c.channels {
			comb(c.in[j], c.mem[j], shortBlock, longestPeriod, n, before, after, true)
		}
	}
	for j := range c.channels {
		copy(c.tail[j][:], c.in[j][n:])
		copy(c.mem[j], c.mem[j][n:][:longestPeriod])
	}
	return filter, code
}

func sumAbs(x []float32) float32 {
	var t [8]float32
	for ; len(x) >= 8; x = x[8:] {
		for i := range t {
			t[i] += absolute(x[i])
		}
	}
	return ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
}

// boost is what weighBands finds.
type boost struct {
	steps      [bandCount]int // more bits for bands
	total      int
	importance [bandCount]int
	weight     [bandCount]int // for the choice of the spreading
	depth      float32        // from the loudest band to noise that nobody hears
}

// weighBands finds bands that stand out from those beside them.
func (c *celtEncoder) weighBands(f *celtFrame, energy, long *[2][bandCount]float32, room int, tone, purity float32) (b boost) {
	var noise [bandCount]float32
	b.depth = -31.9
	for i := range f.end {
		noise[i] = float32(0.0625*float32(logWidth[i])) + 0.5 + float32(9-c.depth) - energyMeans[i] + float32(0.0062*float32((i+5)*(i+5)))
		for j := range f.channels {
			b.depth = max(b.depth, energy[j][i]-noise[i])
		}
	}
	var mask, signal [bandCount]float32
	for i := range f.end {
		mask[i] = energy[0][i] - noise[i]
		if f.channels == 2 {
			mask[i] = max(mask[i], energy[1][i]-noise[i])
		}
	}
	signal = mask
	for i := 1; i < f.end; i++ {
		mask[i] = max(mask[i], mask[i-1]-2)
	}
	for i := f.end - 2; i >= 0; i-- {
		mask[i] = max(mask[i], mask[i+1]-3)
	}
	for i := range f.end {
		ratio := signal[i] - max(0, b.depth-12, mask[i])
		b.weight[i] = 32 >> uint(min(5, max(0, -floor(0.5+ratio))))
	}
	if room < 30+5*f.size {
		for i := range b.importance {
			b.importance[i] = 13
		}
		return b
	}
	var follow [2][bandCount]float32
	last := 0
	for j := range f.channels {
		e := long[j]
		if f.size == 0 {
			for i := range min(8, f.end) {
				e[i] = max(e[i], c.energy[j][i])
			}
		}
		g := follow[j][:f.end]
		g[0] = e[0]
		for i := 1; i < len(g); i++ {
			if e[i] > e[i-1]+0.5 {
				last = i
			}
			g[i] = min(g[i-1]+1.5, e[i])
		}
		for i := last - 1; i >= 0; i-- {
			g[i] = min(g[i], g[i+1]+2, e[i])
		}
		for i := 2; i < len(g)-2; i++ {
			g[i] = max(g[i], median(e[i-2:i+3])-1)
		}
		m := median(e[:3]) - 1
		g[0], g[1] = max(g[0], m), max(g[1], m)
		m = median(e[f.end-3:f.end]) - 1
		g[f.end-2], g[f.end-1] = max(g[f.end-2], m), max(g[f.end-1], m)
		for i := range g {
			g[i] = max(g[i], noise[i])
		}
	}
	above := &follow[0]
	for i := f.start; i < f.end; i++ {
		if f.channels == 2 {
			follow[1][i] = max(follow[1][i], follow[0][i]-4)
			follow[0][i] = max(follow[0][i], follow[1][i]-4)
			above[i] = 0.5 * (max(0, energy[0][i]-follow[0][i]) + max(0, energy[1][i]-follow[1][i]))
		} else {
			above[i] = max(0, energy[0][i]-follow[0][i])
		}
		b.importance[i] = floor(0.5 + 13*exp2(min(above[i], 4)))
		if (!c.variable || c.constrained) && !f.transient {
			above[i] *= 0.5
		}
		if i < 8 {
			above[i] *= 2
		}
		if i >= 12 {
			above[i] *= 0.5
		}
	}
	if purity > 0.98 {
		at := floor(0.5 + tone*120/math.Pi)
		for i := f.start; i < f.end; i++ {
			lo, hi := int(bandEdges[i]), int(bandEdges[i+1])
			for k, v := range [4]float32{2, 1, 1, 0.5} {
				if at >= lo-k && at <= hi+k {
					above[i] += v
				}
			}
		}
		if at >= int(bandEdges[f.end]) {
			above[f.end-1] += 2
			above[f.end-2]++
		}
	}
	if c.sound.valid {
		for i := f.start; i < min(len(c.sound.leak), f.end); i++ {
			above[i] += c.sound.leak[i]
		}
	}
	if room > 320 {
		above[0] += min(1.5, 1e-3*float32(room-320))
	}
	for i := f.start; i < f.end; i++ {
		v := min(above[i], 4)
		width := f.channels * bandWidth(i) << uint(f.size)
		var steps, bits int
		switch {
		case width < 6:
			steps = int(v)
			bits = steps * width << 3
		case width > 48:
			steps = int(v * 8)
			bits = steps * width << 3 / 8
		default:
			steps = int(v * float32(width) / 6)
			bits = steps * 6 << 3
		}
		if most := 2 * room / 3; (!c.variable || c.constrained && !f.transient) && (b.total+bits)>>6 > most {
			b.steps[i] = most<<6 - b.total
			b.total = most << 6
			break
		}
		b.steps[i] = steps
		b.total += bits
	}
	return b
}

func median(x []float32) float32 {
	var t [5]float32
	n := copy(t[:], x)
	for i := 1; i < n; i++ {
		for k := i; k > 0 && t[k] < t[k-1]; k-- {
			t[k], t[k-1] = t[k-1], t[k]
		}
	}
	return t[n/2]
}

// chooseResolution decides for each band if it is better to have more resolution in time
// or in frequency.
func (c *celtEncoder) chooseResolution(f *celtFrame, x []float32, b *boost, room int, strength float32) (selected int) {
	bias := 0.04 * max(-0.25, 0.5-strength)
	var metric [bandCount]int // in steps of 1/2
	var tmp, other [176]float32
	cost := func(x []float32, level int) float32 {
		sum := sumAbs(x)
		for _, v := range x[len(x)&^7:] {
			sum += absolute(v)
		}
		return sum + float32(float32(float32(level)*bias)*sum)
	}
	size := uint(f.size)
	for i := range f.end {
		narrow := bandWidth(i) == 1
		t := tmp[:bandWidth(i)<<size]
		copy(t, x[int(bandEdges[i])<<size:])
		level := 0
		if f.transient {
			level = f.size
		}
		least, best := cost(t, level), 0
		if f.transient && !narrow {
			u := other[:len(t)]
			copy(u, t)
			haar(u, 1<<size)
			if v := cost(u, f.size+1); v < least {
				least, best = v, -1
			}
		}
		steps := f.size
		if !f.transient && !narrow {
			steps++
		}
		for k := range steps {
			haar(t, 1<<uint(k))
			level := k + 1
			if f.transient {
				level = f.size - k - 1
			}
			if v := cost(t, level); v < least {
				least, best = v, k+1
			}
		}
		metric[i] = 2 * best
		if !f.transient {
			metric[i] = -2 * best
		}
		if narrow && (metric[i] == 0 || metric[i] == -2*f.size) {
			metric[i]--
		}
	}
	change := max(80, 20480/room+2)
	first := change
	table := resolutions[f.size][:4]
	if f.transient {
		first, table = 0, resolutions[f.size][4:]
	}
	var from [bandCount][2]uint8
	search := func(selected int) (int, int) {
		price := func(i, v int) int {
			d := metric[i] - 2*int(table[2*selected+v])
			return b.importance[i] * max(d, -d)
		}
		c0, c1 := price(0, 0), price(0, 1)+first
		for i := 1; i < f.end; i++ {
			a0, a1 := c0, c1
			from[i] = [2]uint8{0, 1}
			if c1+change <= c0 {
				a0, from[i][0] = c1+change, 1
			}
			if c0+change < c1 {
				a1, from[i][1] = c0+change, 0
			}
			c0, c1 = a0+price(i, 0), a1+price(i, 1)
		}
		return c0, c1
	}
	if f.transient {
		a0, a1 := search(0)
		b0, b1 := search(1)
		if min(b0, b1) < min(a0, a1) {
			selected = 1
		}
	}
	c0, c1 := search(selected)
	v := 1
	if c0 < c1 {
		v = 0
	}
	for i := f.end - 1; i >= 0; i-- {
		f.resolution[i] = v
		v = int(from[i][v])
	}
	return selected
}

// chooseSpread measures how much the shapes of the bands look like tones.
func (c *celtEncoder) chooseSpread(f *celtFrame, b *boost, update bool) int {
	size := uint(f.size)
	if bandWidth(f.end-1)<<size <= 8 {
		return spreadNone
	}
	sum, total, high := 0, 0, 0
	for j := range f.channels {
		for i := range f.end {
			n := bandWidth(i) << size
			if n <= 8 {
				continue
			}
			var small [3]int
			w := float32(n)
			for _, v := range c.x[j][int(bandEdges[i])<<size:][:n] {
				v = float32(v*v) * w
				if v < 0.25 {
					small[0]++
					if v < 0.0625 {
						small[1]++
						if v < 0.015625 {
							small[2]++
						}
					}
				}
			}
			if i > bandCount-4 {
				high += 32 * (small[0] + small[1]) / n
			}
			for _, v := range small {
				if 2*v >= n {
					sum += b.weight[i]
				}
			}
			total += b.weight[i]
		}
	}
	if update {
		if high > 0 {
			high /= f.channels * (4 - bandCount + f.end)
		}
		c.high = (c.high + high) >> 1
		high = c.high + 4*(c.taps-1)
		switch {
		case high > 22:
			c.taps = 2
		case high > 18:
			c.taps = 1
		default:
			c.taps = 0
		}
	}
	c.tonal = (sum<<8/total + c.tonal) >> 1
	sum = (3*c.tonal + (3-c.spread)<<7 + 64 + 2) >> 2
	switch {
	case sum < 80:
		return spreadStrong
	case sum < 256:
		return spreadNormal
	case sum < 384:
		return spreadLight
	}
	return spreadNone
}

// chooseDual tells if left and right are better than middle and side.
func (c *celtEncoder) chooseDual(f *celtFrame) bool {
	n := int(bandEdges[13]) << uint(f.size)
	pair, mixed := float32(1e-15), float32(1e-15)
	for i, l := range c.x[0][:n] {
		r := c.x[1][i]
		pair += absolute(l) + absolute(r)
		mixed += absolute(l+r) + absolute(l-r)
	}
	angles := 13
	if f.size <= 1 {
		angles = 5
	}
	return float32(2*n+angles)*(0.707107*mixed) > float32(2*n)*pair
}

// chooseTrim decides how to share the bits between low and high frequencies.
func (c *celtEncoder) chooseTrim(f *celtFrame, energy *[2][bandCount]float32, strength float32, rate int) int {
	trim := float32(5)
	if rate < 64000 {
		trim = 4
	} else if rate < 80000 {
		trim = 4 + float32((rate-64000)>>10)/16
	}
	if f.channels == 2 {
		match := func(i int) float32 {
			lo, hi := int(bandEdges[i])<<uint(f.size), int(bandEdges[i+1])<<uint(f.size)
			return dot(c.x[0][lo:hi], c.x[1][lo:hi])
		}
		sum := float32(0)
		for i := range 8 {
			sum += match(i)
		}
		sum = min(1, absolute(sum/8))
		least := sum
		for i := 8; i < c.intensity; i++ {
			least = min(least, absolute(match(i)))
		}
		a := log2(1.001 - float32(sum*sum))
		b := max(0.5*a, log2(1.001-float32(least*least)))
		trim += max(-4, 0.75*a)
		c.saving = min(c.saving+0.25, -0.5*b)
	}
	tilt := float32(0)
	for j := range f.channels {
		for i := range f.end - 1 {
			tilt += float32(energy[j][i] * float32(2+2*i-f.end))
		}
	}
	tilt /= float32(f.channels * (f.end - 1))
	trim -= clamp((tilt+1)/6, -2, 2)
	trim -= 2 * strength
	if c.sound.valid {
		trim -= clamp(2*(c.sound.slope+0.05), -2, 2)
	}
	return max(0, min(10, floor(0.5+trim)))
}

var (
	intensityRates  = [21]int{1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 36, 44, 50, 56, 62, 67, 72, 79, 88, 106, 134} // kb/s
	intensityMargin = [21]int{1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 8, 8}
)

// chooseIntensity returns the first band where the channels only differ in energy.
func (c *celtEncoder) chooseIntensity(rate int) int {
	i := 0
	for i < len(intensityRates) && rate >= intensityRates[i] {
		i++
	}
	old := c.intensity
	if i > old && rate < intensityRates[old]+intensityMargin[old] || i < old && rate > intensityRates[old-1]-intensityMargin[old-1] {
		return old
	}
	return i
}
