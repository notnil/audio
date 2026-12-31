package opus

import "math"

// encodePulses replaces x with the integers, whose magnitudes add up to k, that point
// most in its direction, and writes them. It returns the sum of their squares.
func (s *shapes) encodePulses(x []float32, k int) float32 {
	square := search(x, k)
	n := len(x)
	v := x[n-1]
	index := uint32(0)
	if v < 0 {
		index = 1
	}
	m := int(absolute(v))
	for i := n - 2; i >= 0; i-- {
		v := x[i]
		index += ways(n-i, m)
		m += int(absolute(v))
		if v < 0 {
			index += ways(n-i, m+1)
		}
	}
	s.e.uniform(index, ways(n, m)+ways(n, m+1))
	return square
}

func absolute(x float32) float32 {
	return math.Float32frombits(math.Float32bits(x) &^ (1 << 31))
}

// search finds the integers for encodePulses.
func search(x []float32, k int) float32 {
	var magnitude, twice, whole [176]float32
	n := len(x)
	m, y, z := magnitude[:n], twice[:n], whole[:n] // y is 2·z
	for i, v := range x {
		m[i] = absolute(v)
	}
	left := k
	var xy, yy float32
	if k > n>>1 {
		// Go near the place with a projection.
		sum := float32(0)
		for _, v := range m {
			sum += v
		}
		if !(sum > 1e-15 && sum < 64) {
			clear(m)
			m[0], sum = 1, 1
		}
		r := (float32(k) + 0.8) * (1 / sum)
		for i, v := range m {
			w := int32(r * v)
			left -= int(w)
			f := float32(w)
			z[i] = f
			yy += float32(f * f)
			xy += float32(v * f)
			y[i] = 2 * f
		}
	}
	if left > n+3 {
		// Only for a silent band.
		f := float32(left)
		yy += float32(f*f) + float32(f*y[0])
		z[0] += f
		left = 0
	}
	for ; left > 0; left-- {
		yy++
		best := bestPulse(m, y, xy, yy)
		xy += m[best]
		yy += y[best]
		y[best] += 2
		z[best]++
	}
	for i, v := range x {
		x[i] = math.Float32frombits(math.Float32bits(z[i]) | math.Float32bits(v)&(1<<31))
		if z[i] == 0 {
			x[i] = 0
		}
	}
	return yy
}

func bestPulse(m, y []float32, xy, yy float32) int {
	y = y[:len(m)]
	best := 0
	num, den := float32(-1), float32(1)
	for i, v := range m {
		a := xy + v
		a = float32(a * a)
		b := yy + y[i]
		if float32(den*a) > float32(b*num) {
			num, den, best = a, b, i
		}
	}
	return best
}

// rotateAhead is the opposite of rotate.
func rotateAhead(x []float32, stride, k, spread int) {
	n := len(x)
	if 2*k >= n || spread == spreadNone {
		return
	}
	r := spreads.get(n, k, spread)
	second := 0
	if n >= 8*stride {
		second = 1
		for (second*second+second)*stride+stride>>2 < n {
			second++
		}
	}
	n /= stride
	for i := range stride {
		part := x[i*n:][:n]
		turn(part, 1, r.cos, -r.sin)
		if second != 0 {
			turn(part, second, r.sin, -r.cos)
		}
	}
}

// encodeAngle finds and writes the angle between two halves, which it also prepares.
func (s *shapes) encodeAngle(x, y []float32, b, steps, blocks0 int, stereo bool) (angle int, invert bool) {
	e := s.e
	n := len(x)
	var mid, side float32
	if stereo {
		for i, u := range x {
			v := y[i]
			mid += float32((u + v) * (u + v))
			side += float32((u - v) * (u - v))
		}
	} else {
		mid, side = dot(x, x), dot(y, y)
	}
	angle = int(math.Floor(0.5+65536*16384*float64(float32(math.Atan2(float64(root(side)), float64(root(mid)))*(2/math.Pi))))) >> 16
	if steps == 1 {
		if stereo {
			if angle > 8192 && !s.same {
				invert = true
				for i := range y {
					y[i] = -y[i]
				}
			}
			s.fold(x, y)
			if b > 2<<3 && s.left > 2<<3 {
				e.flag(invert, 2)
			} else {
				invert = false
			}
		}
		return 0, invert
	}
	if !stereo || s.round == 0 {
		angle = (angle*steps + 8192) >> 14
		if !stereo && s.careful && angle > 0 && angle < steps {
			// If one part would get no bits and so noise, make it empty instead.
			a := int32(angle * 16384 / steps)
			delta := int(mul16(int32(n-1)<<7, logTangent(cosine(16384-a), cosine(a))))
			if delta > b {
				angle = steps
			} else if delta < -b {
				angle = 0
			}
		}
	} else {
		bias := 32767 / steps
		if angle <= 8192 {
			bias = -bias
		}
		angle = min(steps-1, max(0, (angle*steps+bias)>>14))
		if s.round > 0 {
			angle++
		}
	}
	half := steps / 2
	switch {
	case stereo && n > 2:
		low, high := 3*angle, 3*(angle+1)
		if angle > half {
			low = angle - 1 - half + (half+1)*3
			high = low + 1
		}
		e.encode(uint32(low), uint32(high), uint32(3*(half+1)+half))
	case blocks0 > 1 || stereo:
		e.uniform(uint32(angle), uint32(steps+1))
	default:
		total := (half + 1) * (half + 1)
		width := angle + 1
		low := angle * (angle + 1) >> 1
		if angle > half {
			width = steps + 1 - angle
			low = total - (steps+1-angle)*(steps+2-angle)>>1
		}
		e.encode(uint32(low), uint32(low+width), uint32(total))
	}
	angle = angle * 16384 / steps
	if stereo {
		if angle == 0 {
			s.fold(x, y)
		} else {
			for i, u := range x {
				u, v := float32(0.70710678*u), float32(0.70710678*y[i])
				x[i], y[i] = u+v, v-u
			}
		}
	}
	return angle, false
}

// fold puts both channels into x, for a band where only their energies differ.
func (s *shapes) fold(x, y []float32) {
	left, right := s.energy[0][s.band], s.energy[1][s.band]
	norm := 1e-15 + root(1e-15+float32(left*left)+float32(right*right))
	a, b := left/norm, right/norm
	for i := range x {
		x[i] = float32(a*x[i]) + float32(b*y[i])
	}
}

// encodeTwice encodes a band of a pair with the angle rounded down and up, and keeps
// what is closer to it.
func (s *shapes) encodeTwice(x, y []float32, b, blocks int, low []float32, size int, out []float32, fill int) int {
	var x0, y0, x1, y1, out1, low1 [176]float32
	var start, end [maxBytes]byte
	n := len(x)
	copy(x0[:], x)
	copy(y0[:], y)
	copy(low1[:], low) // the output of the second band can overlap it
	e := s.e
	e0, left0, seed0 := *e, s.left, s.seed
	weightX, weightY := s.energy[0][s.band], s.energy[1][s.band]
	least := min(weightX, weightY) / 3
	weightX += least
	weightY += least

	s.round = -1
	mask1 := s.pair(x, y, b, blocks, low, size, out, fill)
	near1 := float32(weightX*dot(x0[:n], x)) + float32(weightY*dot(y0[:n], y))
	e1, left1, seed1 := *e, s.left, s.seed
	copy(x1[:], x)
	copy(y1[:], y)
	copy(out1[:], out)
	size1 := len(e.data)
	copy(start[:], e.data[e0.off:e1.off])
	copy(end[:], e.data[size1-e1.back:size1-e0.back])

	*e, s.left, s.seed = e0, left0, seed0
	copy(x, x0[:n])
	copy(y, y0[:n])
	s.round = 1
	if low != nil {
		low = low1[:n]
	}
	mask := s.pair(x, y, b, blocks, low, size, out, fill)
	near := float32(weightX*dot(x0[:n], x)) + float32(weightY*dot(y0[:n], y))
	s.round = 0
	if near1 >= near {
		*e, s.left, s.seed = e1, left1, seed1
		copy(x, x1[:n])
		copy(y, y1[:n])
		copy(out, out1[:n])
		copy(e.data[e0.off:e1.off], start[:])
		copy(e.data[size1-e1.back:size1-e0.back], end[:])
		mask = mask1
	}
	return mask
}
