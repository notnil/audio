package opus

import "math"

// sineWindow fades x in or out.
func sineWindow(dst, x []float32, out bool) {
	f := float32(math.Pi) / float32(len(x)+1)
	c := 2 - f*f
	s0, s1 := float32(0), f
	if out {
		s0, s1 = 1, 0.5*c
	}
	for k := 0; k < len(x); k += 4 {
		dst[k] = x[k] * 0.5 * (s0 + s1)
		dst[k+1] = x[k+1] * s1
		s0 = c*s1 - s0
		dst[k+2] = x[k+2] * 0.5 * (s1 + s0)
		dst[k+3] = x[k+3] * s0
		s1 = c*s0 - s1
	}
}

func autocorrelate(ac, x []float32) {
	for i := range ac {
		ac[i] = float32(dot64(x[:len(x)-i], x[i:]))
	}
}

// warpedCorrelate is like autocorrelate, with more resolution at low frequencies.
func warpedCorrelate(ac, x []float32, warp float32) {
	var state, sum [shapeOrder + 1]float64
	order := len(ac) - 1
	w := float64(warp)
	for _, v := range x {
		a := float64(v)
		for i := 0; i < order; i += 2 {
			b := state[i] + w*state[i+1] - w*a
			state[i] = a
			sum[i] += state[0] * a
			a = state[i+1] + w*state[i+2] - w*b
			state[i+1] = b
			sum[i+1] += state[0] * b
		}
		state[order] = a
		sum[order] += state[0] * a
	}
	for i := range ac {
		ac[i] = float32(sum[i])
	}
}

// reflect turns an autocorrelation into reflection coefficients. It returns the energy
// that is left.
func reflect(r, ac []float32) float32 {
	var a, b [shapeOrder + 1]float64
	for i, v := range ac {
		a[i], b[i] = float64(v), float64(v)
	}
	for k := range r {
		f := -a[k+1] / max(b[0], 1e-9)
		r[k] = float32(f)
		for n := range len(r) - k {
			x, y := a[n+k+1], b[n]
			a[n+k+1] = x + y*f
			b[n] = y + x*f
		}
	}
	return float32(b[0])
}

// predictorOf turns reflection coefficients into a predictor.
func predictorOf(p, r []float32) {
	for k, f := range r {
		for n := range (k + 1) >> 1 {
			a, b := p[n], p[k-n-1]
			p[n] = a + b*f
			p[k-n-1] = b + a*f
		}
		p[k] = -f
	}
}

func widenFloat(p []float32, chirp float32) {
	f := chirp
	for i := range p {
		p[i] *= f
		f *= chirp
	}
}

// predictionError sets out to what p does not predict in x. The first samples are
// zero.
func predictionError(out, x, p []float32) {
	n := len(p)
	clear(out[:n])
	x = x[:len(out)]
	switch n {
	case 16:
		p := (*[16]float32)(p)
		for i := n; i < len(x); i++ {
			s := (*[17]float32)(x[i-16:])
			out[i] = s[16] - (s[15]*p[0] + s[14]*p[1] + s[13]*p[2] + s[12]*p[3] + s[11]*p[4] + s[10]*p[5] +
				s[9]*p[6] + s[8]*p[7] + s[7]*p[8] + s[6]*p[9] + s[5]*p[10] + s[4]*p[11] + s[3]*p[12] +
				s[2]*p[13] + s[1]*p[14] + s[0]*p[15])
		}
	case 10:
		p := (*[10]float32)(p)
		for i := n; i < len(x); i++ {
			s := (*[11]float32)(x[i-10:])
			out[i] = s[10] - (s[9]*p[0] + s[8]*p[1] + s[7]*p[2] + s[6]*p[3] + s[5]*p[4] + s[4]*p[5] +
				s[3]*p[6] + s[2]*p[7] + s[1]*p[8] + s[0]*p[9])
		}
	default:
		for i := n; i < len(x); i++ {
			sum := x[i-1] * p[0]
			for j := 1; j < n; j++ {
				sum += x[i-1-j] * p[j]
			}
			out[i] = x[i] - sum
		}
	}
}

// findPitch sets residual to the past and the frame without what a short predictor
// finds, and looks for a period in it.
func (v *voiceEncoder) findPitch(c *speechFrame, residual []float32) {
	ahead := 2 * v.rate
	x := v.past[:v.memory+v.size+ahead]
	var window [24 * 16]float32
	n := v.parts*v.part + 2*ahead
	w, tail := window[:n], x[len(x)-n:]
	sineWindow(w[:ahead], tail[:ahead], false)
	copy(w[ahead:], tail[ahead:n-ahead])
	sineWindow(w[n-ahead:], tail[n-ahead:], true)

	var ac [maxOrder + 1]float32
	var r, p [maxOrder]float32
	order := v.pitchOrder
	autocorrelate(ac[:order+1], w)
	ac[0] += ac[0]*1e-3 + 1
	left := reflect(r[:order], ac[:order+1])
	c.predictGain = ac[0] / max(left, 1)
	predictorOf(p[:order], r[:order])
	widenFloat(p[:order], 0.99)
	predictionError(residual[:len(x)], x, p[:order])

	s := &v.symbols
	if s.kind == silenceOrNoise || v.fresh {
		s.lag, s.contour, v.periodic = 0, 0, 0
		return
	}
	limit := 0.6 - 0.004*float32(order)
	limit -= 0.1 * float32(v.activity) * (1. / 256)
	limit -= 0.15 * float32(v.previousKind>>1)
	limit -= 0.1 * float32(v.tilt) * (1. / 32768)
	s.kind = unvoiced
	if v.searchPitch(c, residual, limit) {
		s.kind = voiced
	}
}

// findShape finds the filters that shape the noise.
func (v *voiceEncoder) findShape(c *speechFrame, residual []float32) {
	s := &v.symbols
	ratio := float32(v.target) * (1. / 128)
	c.inQuality = 0.5 * float32(v.quality[0]+v.quality[1]) * (1. / 32768)
	c.outQuality = logistic(0.25 * (ratio - 20))
	if !v.constant {
		b := 1 - float32(v.activity)*(1./256)
		ratio -= 2 * c.outQuality * (0.5 + 0.5*c.inQuality) * b * b
	}
	if s.kind == voiced {
		ratio += 2 * v.periodic
		s.offset = 0
	} else {
		ratio += (-0.4*float32(v.target)*(1./128) + 6) * (1 - c.inQuality)
		n := 2 * v.rate
		change, last := float32(0), float32(0)
		count := 5 * v.parts / 2
		for k := range count {
			x := residual[k*n:][:n]
			e := logarithm2(float64(float32(n) + float32(dot64(x, x))))
			if k > 0 {
				change += absolute(e - last)
			}
			last = e
		}
		s.offset = 1
		if change > 0.6*float32(count-1) {
			s.offset = 0
		}
	}

	strength := 1e-3 * c.predictGain
	narrower := 0.94 / (1 + strength*strength)
	warp := float32(v.warp)/65536 + 0.01*c.outQuality
	n := v.part + 2*v.shapeAhead
	flat := 3 * v.rate
	slope := (n - flat) / 2
	for k := range v.parts {
		x := v.past[v.memory-v.shapeAhead+k*v.part:][:n]
		var window [15 * 16]float32
		w := window[:n]
		sineWindow(w[:slope], x[:slope], false)
		copy(w[slope:], x[slope:][:flat])
		sineWindow(w[slope+flat:], x[slope+flat:], true)
		var ac [shapeOrder + 1]float32
		var r [shapeOrder]float32
		order := v.shapeOrder
		if v.warp > 0 {
			warpedCorrelate(ac[:order+1], w, warp)
		} else {
			autocorrelate(ac[:order+1], w)
		}
		ac[0] += ac[0]*3e-5 + 1
		left := reflect(r[:order], ac[:order+1])
		p := c.shape[k][:order]
		predictorOf(p, r[:order])
		c.gain[k] = float32(math.Sqrt(float64(left)))
		if v.warp > 0 {
			g := p[order-1]
			for i := order - 2; i >= 0; i-- {
				g = -warp*g + p[i]
			}
			c.gain[k] *= 1 / (1 + warp*g)
		}
		widenFloat(p, narrower)
		limitFilter(p, warp, v.warp > 0)
	}

	scale, add := power2(-0.16*ratio), power2(0.16*2)
	for k := range v.parts {
		c.gain[k] = c.gain[k]*scale + add
	}

	strength = 4 * (1 + 0.5*(float32(v.quality[0])*(1./32768)-1))
	strength *= float32(v.activity) * (1. / 256)
	tilt := float32(-0.25)
	harmonic := float32(0)
	if s.kind == voiced {
		for k := range v.parts {
			b := 0.2/float32(v.rate) + 3/float32(c.lags[k])
			c.bassMA[k] = -1 + b
			c.bassAR[k] = 1 - b - b*strength
		}
		tilt = -0.25 - (1-0.25)*0.35*float32(v.activity)*(1./256)
		harmonic = 0.3 + 0.2*(1-(1-c.outQuality)*c.inQuality)
		harmonic *= float32(math.Sqrt(float64(v.periodic)))
	} else {
		b := 1.3 / float32(v.rate)
		for k := range v.parts {
			c.bassMA[k] = -1 + b
			c.bassAR[k] = 1 - b - b*strength*0.6
		}
	}
	for k := range v.parts {
		v.harmonic += 0.4 * (harmonic - v.harmonic)
		c.harmonic[k] = v.harmonic
		v.slope += 0.4 * (tilt - v.slope)
		c.slope[k] = v.slope
	}
}

// limitFilter keeps the coefficients small enough for 16 bits. If they are warped, it
// brings them to the form where the first one is 1.
func limitFilter(p []float32, warp float32, warped bool) {
	const most = 3.999
	n := len(p)
	gain := float32(1)
	forward := func() {
		if !warped {
			return
		}
		for i := n - 1; i > 0; i-- {
			p[i-1] -= warp * p[i]
		}
		gain = (1 - warp*warp) / (1 + warp*p[0])
		for i := range p {
			p[i] *= gain
		}
	}
	forward()
	for try := range 10 {
		top, at := float32(-1), 0
		for i, v := range p {
			if v = absolute(v); v > top {
				top, at = v, i
			}
		}
		if top <= most {
			return
		}
		if warped {
			for i := 1; i < n; i++ {
				p[i-1] += warp * p[i]
			}
			gain = 1 / gain
			for i := range p {
				p[i] *= gain
			}
		}
		widenFloat(p, 0.99-(0.8+0.1*float32(try))*(top-most)/(top*float32(at+1)))
		forward()
	}
}

// findPredictors finds the filters for the pitch and for the spectrum.
func (v *voiceEncoder) findPredictors(c *speechFrame, residual []float32, how int) {
	s := &v.symbols
	order := v.book.order
	step := v.part + order
	var inv [4]float32
	for k := range v.parts {
		inv[k] = 1 / c.gain[k]
	}
	var space [4*maxOrder + maxSpeech]float32
	x := space[:v.parts*step]
	at := func(k int) int { return v.memory - order + k*v.part }
	if s.kind == voiced {
		v.findPitchFilter(c, residual)
		v.scalePitch(c, how)
		for k := range v.parts {
			in := v.past[at(k):]
			old := v.past[at(k)-c.lags[k]-2:]
			f := &c.pitchFloat[k]
			for i := range step {
				o := (*[taps]float32)(old[i:])
				y := in[i]
				y -= f[0] * o[4]
				y -= f[1] * o[3]
				y -= f[2] * o[2]
				y -= f[3] * o[1]
				y -= f[4] * o[0]
				x[k*step+i] = y * inv[k]
			}
		}
	} else {
		for k := range v.parts {
			for i, y := range v.past[at(k):][:step] {
				x[k*step+i] = y * inv[k]
			}
		}
		v.pitchGain = 0
		s.filter = 0
	}

	least := float32(1. / 1e2)
	if !v.fresh {
		least = float32(math.Pow(2, float64(c.pitchGain/3))) / 1e4
		least /= 0.25 + 0.75*c.outQuality
	}
	var spectrum [maxOrder]int16
	v.findSpectrum(spectrum[:order], x, least)
	v.quantizeSpectrum(c, spectrum[:order])

	var rest [2 * (maxSpeech/4 + maxOrder)]float32
	for k := 0; k < v.parts; k += 2 {
		predictionError(rest[:2*step], x[k*step:], c.predictFloat[k/2][:order])
		for i := range 2 {
			y := rest[i*step+order:][:v.part]
			g := c.gain[k+i]
			c.energies[k+i] = float32(float64(g*g) * dot64(y, y))
		}
	}
	v.spectrum = spectrum
}

// scalePitch decides how much of the pitch filter is used at the start of the frame, as
// it makes the damage of a lost packet last longer.
func (v *voiceEncoder) scalePitch(c *speechFrame, how int) {
	s := &v.symbols
	s.scale = 0
	if how == coded {
		loss := v.loss * int32(v.perPacket)
		if v.hasCopies {
			loss = 2 + mulBB(loss, loss)/100
		}
		harm := mulBB(int32(c.pitchGain), loss)
		if harm > power(2900-v.target) {
			s.scale++
		}
		if harm > power(3900-v.target) {
			s.scale++
		}
	}
	c.scale = [3]int32{15565, 12288, 8192}[s.scale]
}

// findPitchFilter chooses the filters that predict the frame from one period before.
func (v *voiceEncoder) findPitchFilter(c *speechFrame, residual []float32) {
	n := v.part
	var matrix [4][taps * taps]int32
	var vector [4][taps]int32
	for k := range v.parts {
		at := v.memory + k*n
		target := residual[at:]
		old := residual[at-c.lags[k]-2:]
		var m [taps * taps]float32
		var w [taps]float32
		for lag := range taps {
			a, b := old[4:], old[4-lag:]
			sum := dot64(a[:n], b)
			m[lag], m[lag*taps] = float32(sum), float32(sum)
			for j := 1; j < taps-lag; j++ {
				x := old[4-j]*old[4-lag-j] - old[4+n-j]*old[4-lag+n-j]
				sum += float64(x)
				m[j*taps+lag+j], m[(lag+j)*taps+j] = float32(sum), float32(sum)
			}
			w[lag] = float32(dot64(b[:n], target))
		}
		energy := float32(dot64(target[:n+taps], target))
		scale := 1 / max(energy, 0.03*0.5*(m[0]+m[24])+1)
		for i, x := range m {
			matrix[k][i] = nearest(x * scale * 131072)
		}
		for i, x := range w {
			vector[k][i] = nearest(x * scale * 131072)
		}
	}

	s := &v.symbols
	least := int32(math.MaxInt32)
	var energy, gain int32
	const margin = 51
	for table := range 3 {
		var chosen [4]int
		sum, cost, total := int32(0), int32(0), v.pitchGain
		for k := range v.parts {
			most := power(5333-total+896) - margin
			at, e, r, g := searchFilter(&matrix[k], &vector[k], table, int32(n), most)
			chosen[k] = at
			sum = addPositive(sum, e)
			cost = addPositive(cost, r)
			total = max(0, total+logarithm(margin+g)-896)
		}
		if cost <= least {
			least = cost
			s.filter, s.filters = table, chosen
			gain = total
		}
		energy = sum // of the last table, as libopus does: its tuning depends on it
	}
	for k := range v.parts {
		f := filterOf(s.filter, s.filters[k])
		for i, x := range f {
			c.pitch[k][i] = int16(x) << 7
			c.pitchFloat[k][i] = float32(c.pitch[k][i]) * (1. / 16384)
		}
	}
	v.pitchGain = gain
	c.pitchGain = float32(-3*int32(int16(logarithm(energy>>uint(v.parts/2))-15<<7))) * (1. / 128)
}

func filterOf(table, k int) *[taps]int8 {
	switch table {
	case 0:
		return &filters0[k]
	case 1:
		return &filters1[k]
	}
	return &filters2[k]
}

// searchFilter finds the best filter of a table.
func searchFilter(m *[taps * taps]int32, w *[taps]int32, table int, n, most int32) (best int, energy, cost, gain int32) {
	costs, gains := filterCosts0[:], filterGains0[:]
	switch table {
	case 1:
		costs, gains = filterCosts1[:], filterGains1[:]
	case 2:
		costs, gains = filterCosts2[:], filterGains2[:]
	}
	energy, cost = math.MaxInt32, math.MaxInt32
	for k := range costs {
		f := filterOf(table, k)
		b0, b1, b2, b3, b4 := int32(f[0]), int32(f[1]), int32(f[2]), int32(f[3]), int32(f[4])
		sum := int32(32801)
		x := -w[0]<<7 + m[1]*b1 + m[2]*b2 + m[3]*b3 + m[4]*b4
		sum += mulWB(x<<1+m[0]*b0, b0)
		x = -w[1]<<7 + m[7]*b2 + m[8]*b3 + m[9]*b4
		sum += mulWB(x<<1+m[6]*b1, b1)
		x = -w[2]<<7 + m[13]*b3 + m[14]*b4
		sum += mulWB(x<<1+m[12]*b2, b2)
		x = -w[3]<<7 + m[19]*b4
		sum += mulWB(x<<1+m[18]*b3, b3)
		x = -w[4] << 7
		sum += mulWB(x<<1+m[24]*b4, b4)
		if sum < 0 {
			continue
		}
		g := int32(gains[k])
		sum += max(g-most, 0) << 11
		r := mulBB(n, logarithm(sum)-15<<7) + int32(costs[k])<<2
		if r <= cost {
			best, energy, cost, gain = k, sum, r, g
		}
	}
	return best, energy, cost, gain
}

// findSpectrum finds the line spectral frequencies of x, and if the first half is
// better with those between the last frame's and them.
func (v *voiceEncoder) findSpectrum(spectrum []int16, x []float32, least float32) {
	s := &v.symbols
	order := v.book.order
	step := v.part + order
	s.blend = 4
	var p, half [maxOrder]float32
	left := burg(p[:order], x, least, step)
	if v.interpolate && !v.fresh && v.parts == 4 {
		left -= burg(half[:order], x[2*step:], least, step)
		predictorToSpectrum(spectrum, half[:order])
		last := float32(math.MaxFloat32)
		for k := int32(3); k >= 0; k-- {
			var between, filter [maxOrder]int16
			blendSpectra(between[:order], v.spectrum[:], spectrum, k)
			spectrumToFilter(filter[:order], between[:order])
			for i, f := range filter[:order] {
				half[i] = float32(f) * (1. / 4096)
			}
			var rest [2 * (maxSpeech/4 + maxOrder)]float32
			predictionError(rest[:2*step], x, half[:order])
			a, b := rest[order:step], rest[order+step:2*step]
			now := float32(dot64(a, a) + dot64(b, b))
			if now < left {
				left = now
				s.blend = k
			} else if now > last {
				break
			}
			last = now
		}
	}
	if s.blend == 4 {
		predictorToSpectrum(spectrum, p[:order])
	}
}

func blendSpectra(dst, a, b []int16, k int32) {
	for i := range dst {
		dst[i] = int16(int32(a[i]) + mulBB(int32(b[i])-int32(a[i]), k)>>2)
	}
}

// burg finds a predictor for the parts of x, each of some samples. Its gain is at most
// 1/least. It returns the energy that is left.
func burg(p, x []float32, least float32, n int) float32 {
	const extra = float64(float32(1e-5))
	order := len(p)
	energy := dot64(x, x)
	var first, last [maxOrder]float64
	for at := 0; at < len(x); at += n {
		x := x[at:][:n]
		for i := range order {
			first[i] += dot64(x[:n-i-1], x[i+1:])
		}
	}
	last = first
	var forward, back [maxOrder + 1]float64
	forward[0] = energy + extra*energy + float64(float32(1e-1))
	back[0] = forward[0]
	inverse := 1.
	var f [maxOrder]float64
	full := false
	for k := range order {
		for at := 0; at < len(x); at += n {
			x := x[at:][:n]
			head, tail := x[:k+1], x[n-k-1:]
			a, b := float64(head[k]), float64(tail[0])
			for i, w := range f[:k] {
				u, v := head[k-i-1], tail[i+1]
				first[i] -= float64(head[k] * u)
				last[i] -= float64(tail[0] * v)
				a += float64(u) * w
				b += float64(v) * w
			}
			for i := range k + 1 {
				forward[i] -= a * float64(head[k-i])
				back[i] -= b * float64(tail[i])
			}
		}
		a, b := first[k], last[k]
		for i, w := range f[:k] {
			a += last[k-i-1] * w
			b += first[k-i-1] * w
		}
		forward[k+1], back[k+1] = a, b
		sum, eb, ef := b, back[0], forward[0]
		for i, w := range f[:k] {
			sum += back[k-i] * w
			eb += back[i+1] * w
			ef += forward[i+1] * w
		}
		r := -2 * sum / (ef + eb)
		if g := inverse * (1 - r*r); g <= float64(least) {
			r = math.Sqrt(1 - float64(least)/inverse)
			if sum > 0 {
				r = -r
			}
			inverse = float64(least)
			full = true
		} else {
			inverse = g
		}
		for i := range (k + 1) >> 1 {
			a, b := f[i], f[k-i-1]
			f[i] = a + r*b
			f[k-i-1] = b + r*a
		}
		f[k] = r
		if full {
			break
		}
		for i := range k + 2 {
			a := forward[i]
			forward[i] += r * back[k-i+1]
			back[k-i+1] += r * a
		}
	}
	for i := range p {
		p[i] = float32(-f[i])
	}
	if full {
		for at := 0; at < len(x); at += n {
			energy -= dot64(x[at:][:order], x[at:])
		}
		return float32(energy * inverse)
	}
	left, sum := forward[0], 1.
	for i, w := range f[:order] {
		left += forward[i+1] * w
		sum += w * w
	}
	return float32(left - extra*energy*sum)
}

// predictorToSpectrum finds the line spectral frequencies: the zeros of two
// polynomials, which take turns.
func predictorToSpectrum(out []int16, p []float32) {
	n := len(p)
	half := n / 2
	var a [maxOrder]int32
	for i, v := range p {
		a[i] = nearest(v * 65536)
	}
	var poly [2][maxOrder/2 + 1]int32
	build := func() {
		q := &poly
		q[0][half], q[1][half] = 1<<16, 1<<16
		for k := range half {
			q[0][k] = -a[half-k-1] - a[half+k]
			q[1][k] = -a[half-k-1] + a[half+k]
		}
		for k := half; k > 0; k-- {
			q[0][k-1] -= q[0][k]
			q[1][k-1] += q[1][k]
		}
		for i := range q {
			q := &q[i]
			for k := 2; k <= half; k++ {
				for i := half; i > k; i-- {
					q[i-2] -= q[i]
				}
				q[k-2] -= q[k] << 1
			}
		}
	}
	value := func(which int, x int32) int32 {
		q := &poly[which]
		y := q[half]
		x <<= 4
		for i := half - 1; i >= 0; i-- {
			y = q[i] + mulWW(y, x)
		}
		return y
	}
	var found, k, tries int
	var lo, yLo, limit int32
	start := func() {
		build()
		found = 0
		lo = int32(cosines[0])
		if yLo = value(0, lo); yLo < 0 {
			out[0] = 0
			yLo = value(1, lo)
			found = 1
		}
		k = 1
	}
	start()
	for {
		hi := int32(cosines[k])
		yHi := value(found&1, hi)
		if yLo <= 0 && yHi >= limit || yLo >= 0 && yHi <= -limit {
			limit = 0
			if yHi == 0 {
				limit = 1
			}
			f := int32(-256)
			for m := range 3 {
				mid := round(lo+hi, 1)
				y := value(found&1, mid)
				if yLo <= 0 && y >= 0 || yLo >= 0 && y <= 0 {
					hi, yHi = mid, y
				} else {
					lo, yLo = mid, y
					f += 128 >> uint(m)
				}
			}
			if abs(yLo) < 65536 {
				if d := yLo - yHi; d != 0 {
					f += (yLo<<5 + d>>1) / d
				}
			} else {
				f += yLo / ((yLo - yHi) >> 5)
			}
			out[found] = int16(min(int32(k)<<8+f, 32767))
			if found++; found >= n {
				return
			}
			lo = int32(cosines[k-1])
			yLo = int32(1-found&2) << 12
			continue
		}
		k++
		lo, yLo, limit = hi, yHi, 0
		if k <= 128 {
			continue
		}
		if tries++; tries > 16 {
			for i := range out {
				out[i] = int16((i + 1) * (1 << 15 / (n + 1)))
			}
			return
		}
		widen32(a[:n], 65536-1<<uint(tries))
		start()
	}
}

// spectrumWeights says how much an error of each frequency matters.
func spectrumWeights(w, x []int16) {
	n := len(x)
	last := 1 << 17 / max(int32(x[0]), 1)
	for i := range x {
		next := int32(1 << 15)
		if i+1 < n {
			next = int32(x[i+1])
		}
		d := 1 << 17 / max(next-int32(x[i]), 1)
		w[i] = int16(min(last+d, 32767))
		last = d
	}
}

// quantizeSpectrum changes x to what the symbols stand for, and sets the predictors.
func (v *voiceEncoder) quantizeSpectrum(c *speechFrame, x []int16) {
	s := &v.symbols
	n := len(x)
	rate := 3146 + mulWB(-268434, v.activity)
	if v.parts == 2 {
		rate += rate >> 1
	}
	var w, w0, between [maxOrder]int16
	spectrumWeights(w[:n], x)
	if s.blend < 4 {
		blendSpectra(between[:n], v.spectrum[:], x, s.blend)
		spectrumWeights(w0[:n], between[:n])
		f := s.blend * s.blend << 11
		for i := range n {
			w[i] = w[i]>>1 + int16(mulBB(int32(w0[i]), f)>>16)
		}
	}
	v.book.quantize(&s.shape, x, w[:n], rate, v.survivors, s.kind)
	spectrumToFilter(c.predict[1][:n], x)
	if s.blend < 4 {
		blendSpectra(between[:n], v.spectrum[:], x, s.blend)
		spectrumToFilter(c.predict[0][:n], between[:n])
	} else {
		c.predict[0] = c.predict[1]
	}
	for i := range c.predict {
		for j, f := range c.predict[i] {
			c.predictFloat[i][j] = float32(f) * (1. / 4096)
		}
	}
}

func (b *codebook) quantize(symbols *[maxOrder + 1]int8, x, w []int16, rate int32, survivors, kind int) {
	stabilize(x, b.distance)
	n := b.order
	var errors [32]int32
	for k := range errors {
		sum, last := int32(0), int32(0)
		for i := n - 1; i >= 0; i-- {
			d := mulBB(int32(x[i])-int32(b.first[k][i])<<7, int32(b.weights[k][i]))
			sum += abs(d - last>>1)
			last = d
		}
		errors[k] = sum
	}
	// Try the best ones.
	var chosen [16]int
	for i := range survivors {
		for k, e := range errors {
			if e >= 0 && (errors[chosen[i]] < 0 || e < errors[chosen[i]]) {
				chosen[i] = k
			}
		}
		errors[chosen[i]] = -1
	}
	least := int32(math.MaxInt32)
	for _, k := range chosen[:survivors] {
		var rest, weights [maxOrder]int16
		for i := range n {
			f := int32(b.weights[k][i])
			rest[i] = int16(mulBB(int32(x[i])-int32(b.first[k][i])<<7, f) >> 14)
			weights[i] = int16(divide(int32(w[i]), mulBB(f, f), 21))
		}
		var found [maxOrder]int8
		cost := b.quantizeRest(&found, &rest, &weights, k, rate)
		model := b.model[kind>>1][:]
		p := int32(256)
		if k > 0 {
			p = int32(model[k-1])
		}
		p -= int32(model[k])
		cost += mulBB(8<<7-logarithm(p), rate>>2)
		if cost < least {
			least = cost
			symbols[0] = int8(k)
			copy(symbols[1:], found[:])
		}
	}
	b.spectrum(x, symbols)
}

// quantizeRest rounds what the rough spectrum k leaves over up or down, whatever is
// best for all of it. It keeps the four best ways so far.
func (b *codebook) quantizeRest(symbols *[maxOrder]int8, x, w *[maxOrder]int16, k int, rate int32) int32 {
	const states = 4
	level := func(i int32) int32 {
		v := i << 10
		if i > 0 {
			v -= 102
		} else if i < 0 {
			v += 102
		}
		return v * b.step >> 16
	}
	var out, cost [2 * states]int32
	var found [states][maxOrder]int8
	count := 1
	for i := b.order - 1; i >= 0; i-- {
		costs := b.costs[b.entropy(int8(k), i):][:9]
		choice := int(b.choices[k][i/2] >> uint(i&1*4) & 1)
		weight := int32(b.predict[i+choice*(b.order-1)])
		in := int32(x[i])
		for j := range count {
			p := mulBB(weight, out[j]) >> 8
			v := mulBB(b.inverse, in-p) >> 16
			v = min(max(v, -10), 9)
			found[j][i] = int8(v)
			price := func(v int32) int32 {
				if v = abs(v); v == 4 {
					return 280
				}
				return 108 + 43*v
			}
			r0, r1 := price(v), price(v+1)
			if v > -4 && v < 4 {
				r0 = int32(costs[v+4])
			}
			if v+1 > -4 && v+1 < 4 {
				r1 = int32(costs[v+5])
			}
			a, z := int32(int16(level(v)+p)), int32(int16(level(v+1)+p))
			out[j], out[j+count] = a, z
			base := cost[j]
			d := in - a
			cost[j] = base + mulBB(d, d)*int32(w[i]) + mulBB(rate, r0)
			d = in - z
			cost[j+count] = base + mulBB(d, d)*int32(w[i]) + mulBB(rate, r1)
		}
		if count <= states/2 {
			for j := range count {
				found[j+count][i] = found[j][i] + 1
			}
			count *= 2
			for j := count; j < states; j++ {
				found[j][i] = found[j-count][i]
			}
			continue
		}
		var from [states]int
		var lower, upper [states]int32
		for j := range states {
			from[j] = j
			if cost[j] > cost[j+states] {
				cost[j], cost[j+states] = cost[j+states], cost[j]
				out[j], out[j+states] = out[j+states], out[j]
				from[j] += states
			}
			lower[j], upper[j] = cost[j], cost[j+states]
		}
		for {
			best, worst := int32(math.MaxInt32), int32(0)
			bestAt, worstAt := 0, 0
			for j := range states {
				if upper[j] < best {
					best, bestAt = upper[j], j
				}
				if lower[j] > worst {
					worst, worstAt = lower[j], j
				}
			}
			if best >= worst {
				break
			}
			from[worstAt] = from[bestAt] ^ states
			cost[worstAt] = cost[bestAt+states]
			out[worstAt] = out[bestAt+states]
			lower[worstAt] = 0
			upper[bestAt] = math.MaxInt32
			found[worstAt] = found[bestAt]
		}
		for j := range states {
			found[j][i] += int8(from[j] / states)
		}
	}
	least, at := int32(math.MaxInt32), 0
	for j, c := range cost {
		if c < least {
			least, at = c, j
		}
	}
	*symbols = found[at%states]
	symbols[0] += int8(at / states)
	return least
}
