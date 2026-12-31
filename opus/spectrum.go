package opus

import "slices"

// spectrum decodes the line spectral frequencies.
func (b *codebook) spectrum(dst []int16, shape *[maxOrder + 1]int8) {
	first := shape[0]
	v := int32(0)
	var residual [maxOrder]int32
	for i := b.order - 1; i >= 0; i-- {
		choice := int(b.choices[first][i/2] >> uint(i&1*4) & 1)
		p := mulBB(v, int32(b.predict[i+choice*(b.order-1)])) >> 8
		v = int32(shape[i+1]) << 10
		if v > 0 {
			v -= 102
		} else if v < 0 {
			v += 102
		}
		v = p + mulWB(v, b.step)
		residual[i] = v
	}
	for i := range dst {
		x := residual[i]<<14/int32(b.weights[first][i]) + int32(b.first[first][i])<<7
		dst[i] = int16(min(max(x, 0), 32767))
	}
	stabilize(dst, b.distance)
}

// stabilize keeps the frequencies in order and apart from each other.
func stabilize(x, distance []int16) {
	n := len(x)
	for range 20 {
		least, at := int32(x[0])-int32(distance[0]), 0
		for i := 1; i < n; i++ {
			if d := int32(x[i]) - int32(x[i-1]) - int32(distance[i]); d < least {
				least, at = d, i
			}
		}
		if d := 1<<15 - int32(x[n-1]) - int32(distance[n]); d < least {
			least, at = d, n
		}
		if least >= 0 {
			return
		}
		switch at {
		case 0:
			x[0] = distance[0]
		case n:
			x[n-1] = int16(1<<15 - int32(distance[n]))
		default:
			lo, hi := int32(0), int32(1<<15)
			for _, d := range distance[:at] {
				lo += int32(d)
			}
			for _, d := range distance[at+1 : n+1] {
				hi -= int32(d)
			}
			half := int32(distance[at]) >> 1
			lo, hi = lo+half, hi-half
			sum := int32(x[at-1]) + int32(x[at])
			center := sum>>1 + sum&1
			if lo > hi {
				lo, hi = hi, lo
			}
			center = min(max(center, lo), hi)
			x[at-1] = int16(center - half)
			x[at] = x[at-1] + distance[at]
		}
	}
	slices.Sort(x)
	x[0] = max(x[0], distance[0])
	for i := 1; i < n; i++ {
		x[i] = max(x[i], int16(clamp16(int32(x[i-1])+int32(distance[i]))))
	}
	x[n-1] = int16(min(int32(x[n-1]), 1<<15-int32(distance[n])))
	for i := n - 2; i >= 0; i-- {
		x[i] = min(x[i], x[i+1]-distance[i+1])
	}
}

// spectrumToFilter turns line spectral frequencies into a predictor, with 12 bits
// behind the point.
func spectrumToFilter(p, x []int16) {
	n := len(x)
	order := [16]uint8{0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1}
	if n == 10 {
		order = [16]uint8{0, 9, 6, 3, 4, 5, 8, 1, 2, 7}
	}
	var cos [maxOrder]int32
	for i, v := range x {
		k, f := v>>8, int32(v&255)
		a := int32(cosines[k])
		cos[order[i]] = round(a<<8+(int32(cosines[k+1])-a)*f, 4)
	}
	half := n / 2
	polynomial := func(first int) (out [maxOrder/2 + 1]int32) {
		out[0] = 1 << 16
		out[1] = -cos[first]
		for k := 1; k < half; k++ {
			c := int64(cos[2*k+first])
			out[k+1] = out[k-1]<<1 - int32(round64(c*int64(out[k]), 16))
			for i := k; i > 1; i-- {
				out[i] += out[i-2] - int32(round64(c*int64(out[i-1]), 16))
			}
			out[1] -= int32(c)
		}
		return out
	}
	a, b := polynomial(0), polynomial(1)
	var q [maxOrder]int32
	for k := range half {
		s, d := a[k+1]+a[k], b[k+1]-b[k]
		q[k] = -d - s
		q[n-k-1] = d - s
	}
	fit(p, q[:n])
	for i := range 16 {
		if inverseGain(p) != 0 {
			break
		}
		widen32(q[:n], 65536-2<<uint(i))
		for k := range p {
			p[k] = int16(round(q[k], 5))
		}
	}
}

// fit makes q small enough for 16 bits, and rounds it from 17 to 12 bits behind the
// point.
func fit(p []int16, q []int32) {
	i := 0
	for ; i < 10; i++ {
		most, at := int32(0), 0
		for k, v := range q {
			if v = abs(v); v > most {
				most, at = v, k
			}
		}
		most = round(most, 5)
		if most <= 1<<15-1 {
			break
		}
		most = min(most, 163838)
		widen32(q, 65470-(most-(1<<15-1))<<14/(most*int32(at+1)>>2))
	}
	for k, v := range q {
		p[k] = int16(clamp16(round(v, 5)))
		if i == 10 {
			q[k] = int32(p[k]) << 5
		}
	}
}

// widen makes the peaks of the spectrum of a predictor wider.
func widen(p []int16, chirp int32) {
	less := chirp - 65536
	for i, v := range p {
		p[i] = int16(round(chirp*int32(v), 16))
		chirp += round(chirp*less, 16)
	}
}

func widen32(p []int32, chirp int32) {
	less := chirp - 65536
	for i, v := range p {
		p[i] = mulWW(chirp, v)
		chirp += round(chirp*less, 16)
	}
}

// inverseGain returns the inverse of the gain in energy of the filter of a predictor,
// with 30 bits behind the point, or zero if it is not stable.
func inverseGain(p []int16) int32 {
	const limit = 16773022 // 0.99975
	const least = 107374   // a gain of 10000
	var a [maxOrder]int32
	sum := int32(0)
	for i, v := range p {
		sum += int32(v)
		a[i] = int32(v) << 12
	}
	if sum >= 4096 {
		return 0
	}
	gain := int32(1 << 30)
	for k := len(p) - 1; ; k-- {
		if a[k] > limit || a[k] < -limit {
			return 0
		}
		r := -a[k] << 7
		m := 1<<30 - mulTop(r, r)
		gain = mulTop(gain, m) << 2
		if gain < least {
			return 0
		}
		if k == 0 {
			return gain
		}
		q := 32 - zeros(abs(m))
		inv := int64(inverse(m, q+30))
		for i := range (k + 1) >> 1 {
			u, v := a[i], a[k-i-1]
			x := round64(int64(clamp32(int64(u)-int64(int32(round64(int64(v)*int64(r), 31)))))*inv, uint(q))
			y := round64(int64(clamp32(int64(v)-int64(int32(round64(int64(u)*int64(r), 31)))))*inv, uint(q))
			if x != int64(int32(x)) || y != int64(int32(y)) {
				return 0
			}
			a[i], a[k-i-1] = int32(x), int32(y)
		}
	}
}
