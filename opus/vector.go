package opus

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

// turn rotates pairs of values that are stride apart, forth and back.
func turn(x []float32, stride int, c, s float32) {
	n := len(x)
	if stride >= n {
		return
	}
	if stride == 1 {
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
