package opus

import "math"

// These are the plain versions of the functions that have a faster one with vectors.
// Both give the same results, bit by bit.

func dotGo(a, b []float32) float32 {
	b = b[:len(a)]
	var t [8]float32
	for len(a) >= 8 && len(b) >= 8 {
		for i := range t {
			t[i] += float32(a[i] * b[i])
		}
		a, b = a[8:], b[8:]
	}
	return dotRest(&t, a, b)
}

func dotRest(t *[8]float32, a, b []float32) float32 {
	sum := ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
	b = b[:len(a)]
	for i, v := range a {
		sum += float32(v * b[i])
	}
	return sum
}

func scaleToGo(dst, src []float32, v float32) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = src[i] * v
	}
}

func addToGo(dst, src []float32) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] += src[i]
	}
}

func scale(x []float32, v float32) { scaleTo(x, x, v) }

func reverseGo(dst, src []float32) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] = src[len(src)-1-i]
	}
}

func unmixGo(x, y []float32, mid, l, r float32) {
	y = y[:len(x)]
	for i := range x {
		m, s := float32(mid*x[i]), y[i]
		x[i], y[i] = l*(m-s), r*(m+s)
	}
}

// loudestGo returns the largest magnitude.
func loudestGo(x []float32) float32 {
	most := uint32(0)
	for _, v := range x {
		most = max(most, math.Float32bits(v)&^(1<<31))
	}
	return math.Float32frombits(most)
}

// filterFiveGo adds the five values before each one, scaled, to it.
func filterFiveGo(x []float32, q *[5]float32) {
	for i := len(x) - 1; i >= 0; i-- {
		sum := x[i]
		for k, w := range q[:min(i, 5)] {
			sum += float32(w * x[i-1-k])
		}
		x[i] = sum
	}
}

// countSmallGo counts the values whose squares times w are below 1/4, 1/16 and 1/64.
func countSmallGo(x []float32, w float32) (n [3]int) {
	for _, v := range x {
		if v = float32(v*v) * w; v < 0.25 {
			n[0]++
			if v < 0.0625 {
				n[1]++
				if v < 0.015625 {
					n[2]++
				}
			}
		}
	}
	return n
}

// turn rotates pairs of values that are stride apart, forth and back.
func turn(x []float32, stride int, c, s float32) {
	n := len(x)
	if stride >= n {
		return
	}
	if stride == 1 {
		if n >= 32 {
			turnLong(x, c, s)
		} else {
			turnShort(x, c, s)
		}
		return
	}
	for i := 0; i < n-stride; i++ {
		a, b := x[i], x[i+stride]
		x[i+stride] = float32(c*b) + float32(s*a)
		x[i] = float32(c*a) - float32(s*b)
	}
	for i := n - 2*stride - 1; i >= 0; i-- {
		a, b := x[i], x[i+stride]
		x[i+stride] = float32(c*b) + float32(s*a)
		x[i] = float32(c*a) - float32(s*b)
	}
}

// dot64 adds up products with twice the precision.
func dot64(a, b []float32) float64 {
	var s0, s1, s2, s3 float64
	b = b[:len(a)]
	for len(a) >= 4 && len(b) >= 4 {
		s0 += float64(a[0]) * float64(b[0])
		s1 += float64(a[1]) * float64(b[1])
		s2 += float64(a[2]) * float64(b[2])
		s3 += float64(a[3]) * float64(b[3])
		a, b = a[4:], b[4:]
	}
	s := (s0 + s2) + (s1 + s3)
	for i, v := range a {
		s += float64(v) * float64(b[i])
	}
	return s
}

// turnShort is turn for a stride of 1.
func turnShort(x []float32, c, s float32) {
	n := len(x)
	a := x[0]
	for i, b := range x[1:] {
		x[i] = float32(c*a) - float32(s*b)
		a = float32(c*b) + float32(s*a)
	}
	x[n-1] = a
	b := x[n-2]
	for i := n - 3; i >= 0; i-- {
		a := x[i]
		x[i+1] = float32(c*b) + float32(s*a)
		b = float32(c*a) - float32(s*b)
	}
	x[0] = b
}

// turnLong is the same for many values. What a step leaves to the next one is a filter with a memory,
// which leak computes faster.
func turnLong(x []float32, c, s float32) {
	n := len(x) - 1
	whole := (n + 7) &^ 7
	var in, kept [176 + 16]float32
	copy(in[8:], x[1:])
	kept[7] = x[0]
	leak(kept[8:][:whole], in[:], s, c, x[0])
	mix(x[:n], kept[7:], in[8:], c, -s)
	x[n] = kept[7+n]

	// And back, where the last pair is done.
	n--
	var back [176]float32
	reverse(in[8:8+n], x[:n])
	clear(in[8+n:])
	kept[7] = x[n]
	leak(kept[8:][:(n+7)&^7], in[:], -s, c, x[n])
	mix(back[:n], kept[7:], in[8:], c, s)
	reverse(x[1:1+n], back[:n])
	x[0] = kept[7+n]
}

// mixGo sets dst to the sum of a and b with weights.
func mixGo(dst, a, b []float32, v, w float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = float32(v*a[i]) + float32(w*b[i])
	}
}

func subtractGo(dst, a, b []float32) {
	a, b = a[:len(dst)], b[:len(dst)]
	for i := range dst {
		dst[i] = a[i] - b[i]
	}
}

// emphasizeGo scales samples and takes away most of the one before, which is m for the first. It returns
// this for the next one.
func emphasizeGo(dst, x []float32, m float32) float32 {
	for i, v := range x {
		v *= 32768
		dst[i] = v - m
		m = float32(emphasis * v)
	}
	return m
}
