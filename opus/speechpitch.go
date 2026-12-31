package opus

// searchPitch finds the period of each part: first roughly at 4 kHz, then at 8 kHz,
// then exactly. It returns false if there is none.
func (v *voiceEncoder) searchPitch(c *speechFrame, x []float32, limit float32) bool {
	s := &v.symbols
	last := v.periodic
	s.lag, s.contour, v.periodic, c.lags = 0, 0, 0, [4]int{}
	parts := v.parts
	n := v.memory + v.size

	var at8, at4 [40 * 8]float32
	low8, low4 := at8[:(4+parts)*40], at4[:(4+parts)*20]
	{
		var in [40 * 16]int16
		var y [40 * 8]int16
		for i, v := range x[:n] {
			in[i] = nearest16(v)
		}
		switch v.rate {
		case 16:
			decimate(y[:], in[:n])
		case 12:
			decimate23(y[:], in[:n])
		default:
			copy(y[:], in[:n])
		}
		for i := range low8 {
			low8[i] = float32(y[i])
		}
		if v.rate == 8 {
			copy(low8, x[:n])
		}
		decimate(y[:], y[:len(low8)])
		last := int32(0)
		for i := range low4 {
			low4[i] = float32(clamp16(int32(y[i]) + last))
			last = int32(y[i])
		}
	}

	// At 4 kHz.
	const lo4, hi4 = 8, 72
	var match [hi4 + 1]float32
	for k := range parts / 2 {
		at := 80 + 40*k
		target := low4[at:][:40]
		old := low4[at-lo4:][:40]
		energy := dot64(target, target) + dot64(old, old) + 40*4000
		match[lo4] += float32(2 * float64(dot(target, old)) / energy)
		for lag := lo4 + 1; lag <= hi4; lag++ {
			old := low4[at-lag:][:41]
			a, b := float64(old[0]), float64(old[40])
			energy += a*a - b*b
			match[lag] += float32(2 * float64(dot(target, old[:40])) / energy)
		}
	}
	for lag := lo4; lag <= hi4; lag++ {
		match[lag] -= match[lag] * float32(lag) / 4096
	}
	var top [8]int
	count := 4 + 2*v.pitch
	{
		var used [hi4 + 1]bool
		for i := range count {
			best := -1
			for lag := lo4; lag <= hi4; lag++ {
				if !used[lag] && (best < 0 || match[lag] > match[best]) {
					best = lag
				}
			}
			used[best] = true
			top[i] = best
		}
	}
	most := match[top[0]]
	if most < 0.2 {
		return false
	}
	const lo8, hi8 = 16, 143
	// The lags to try, and those that they need as parts of contours.
	var near, needed [hi8 + 8]bool
	for i := range count {
		if match[top[i]] <= v.pitchLimit*most {
			break
		}
		lag := 2 * top[i]
		for k := lag - 1; k <= lag+1; k++ {
			near[k] = true
		}
		for k := lag - 2; k <= lag+3; k++ {
			needed[k] = true
		}
	}

	// At 8 kHz.
	var part8 [4][hi8 + 8]float32
	for k := range parts {
		at := 160 + 40*k
		target := low8[at:][:40]
		energy := dot64(target, target) + 1
		for lag := lo8 - 2; lag < hi8+2; lag++ {
			if !needed[lag] {
				continue
			}
			old := low8[at-lag:][:40]
			if sum := dot64(old, target); sum > 0 {
				part8[k][lag] = float32(2 * sum / (energy + dot64(old, old)))
			}
		}
	}
	before := v.previousLag
	switch v.rate {
	case 12:
		before = before * 2 / 3
	case 16:
		before /= 2
	}
	beforeLog := float32(0)
	if before > 0 {
		beforeLog = logarithm2(float64(before))
	}
	search := 3
	if parts == 4 && v.rate == 8 && v.pitch > 0 {
		search = 11
	}
	bestBiased, best := float32(-1000), float32(0)
	lag, chosen := -1, 0
	p := float32(parts)
	for d := lo8; d <= hi8; d++ {
		if !near[d] {
			continue
		}
		now, at := float32(-1000), 0
		for j := range search {
			sum := float32(0)
			for i := range parts {
				sum += part8[i][d+contour(8, parts, i, j)]
			}
			if sum > now {
				now, at = sum, j
			}
		}
		l := logarithm2(float64(d))
		biased := now - 0.2*p*l
		if before > 0 {
			d := l - beforeLog
			d *= d
			biased -= 0.2 * p * last * d / (d + 0.5)
		}
		if biased > bestBiased && now > p*limit {
			bestBiased, best = biased, now
			lag, chosen = d, at
		}
	}
	if lag < 0 {
		return false
	}
	v.periodic = best / p

	lo, hi := 2*v.rate, 18*v.rate-1
	if v.rate > 8 {
		if v.rate == 12 {
			lag = int(round(int32(lag*3), 1))
		} else {
			lag *= 2
		}
		lag, chosen = v.refinePitch(x, min(max(lag, lo), hi))
	}
	for k := range parts {
		c.lags[k] = min(max(lag+contour(v.rate, parts, k, chosen), lo), 18*v.rate)
	}
	s.lag, s.contour = int32(lag-lo), chosen
	return true
}

// refinePitch looks for a better lag and contour near a lag.
func (v *voiceEncoder) refinePitch(x []float32, lag int) (int, int) {
	parts, n := v.parts, v.part
	lo, hi := 2*v.rate, 18*v.rate-1
	first, last := max(lag-2, lo), min(lag+2, hi)
	search := []int{16, 24, 34}[v.pitch]
	if parts == 2 {
		search = 12
	}
	var sums, energies [4][26]float32
	var from [4]int
	for k := range parts {
		target := x[v.memory+k*n:][:n]
		a, b := 0, 0
		for j := range search {
			d := contour(v.rate, parts, k, j)
			a, b = min(a, d), max(b, d)
		}
		from[k] = a
		energy := 0.
		for i := range b - a + 5 {
			at := v.memory + k*n - first - a - i
			old := x[at:][:n+1]
			sums[k][i] = dot(target, old[:n])
			if i == 0 {
				energy = dot64(old[:n], old) + float64(float32(1e-3))
			} else {
				a, b := float64(old[0]), float64(old[n])
				energy = energy - b*b + a*a
			}
			energies[k][i] = float32(energy)
		}
	}
	target := x[v.memory:][:v.size]
	all := dot64(target, target) + 1
	bias := 0.05 / float32(lag)
	best := float32(-1000)
	bestLag, chosen := lag, 0
	for d := first; d <= last; d++ {
		for j := range search {
			sum, energy := 0., all
			for k := range parts {
				i := contour(v.rate, parts, k, j) - from[k] + d - first
				sum += float64(sums[k][i])
				energy += float64(energies[k][i])
			}
			now := float32(0)
			if sum > 0 {
				now = float32(2 * sum / energy)
				now *= 1 - bias*float32(j)
			}
			if now > best && d+int(contours[0][j]) <= hi {
				best, bestLag, chosen = now, d, j
			}
		}
	}
	return bestLag, chosen
}

// decimate halves the sampling rate.
func decimate(out, in []int16) {
	s0, s1 := int32(0), int32(0)
	for i := range len(in) / 2 {
		v := int32(in[2*i]) << 10
		y := v - s0
		y += mulWB(y, 39809-65536)
		sum := s0 + y
		s0 = v + y
		v = int32(in[2*i+1]) << 10
		y = mulWB(v-s1, 9872)
		sum += s1 + y
		s1 = v + y
		out[i] = int16(clamp16(round(sum, 11)))
	}
}

// decimate23 turns 3 samples into 2.
func decimate23(out, in []int16) {
	var x [4 + 40*12]int32
	s0, s1 := int32(0), int32(0)
	for i, v := range in {
		y := s0 + int32(v)<<8
		x[4+i] = y
		y <<= 2
		s0 = s1 + mulWB(y, -2797)
		s1 = mulWB(y, -6507)
	}
	for i := range len(in) / 3 {
		p := (*[5]int32)(x[3*i:])
		a := mulWB(p[0], 4697) + mulWB(p[1], 10739) + mulWB(p[2], 8276) + mulWB(p[3], 1567)
		b := mulWB(p[1], 1567) + mulWB(p[2], 8276) + mulWB(p[3], 10739) + mulWB(p[4], 4697)
		out[2*i] = int16(clamp16(round(a, 6)))
		out[2*i+1] = int16(clamp16(round(b, 6)))
	}
}
