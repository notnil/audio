package opus

// Filters that remember what they made are slow, since each sample waits for the one before.
// Those here compute eight at once: from the last samples of the input, and from the output eight
// samples before.

// powers returns r and its powers, up to the eighth.
func powers(r float32) (t [8]float32) {
	v := float32(1)
	for i := range t {
		v *= r
		t[i] = v
	}
	return t
}

// leakGo sets each number of dst to gain times that of x, and r times the one before in dst. The
// first one comes after state. X has eight zeros before its first number, and the length of dst is
// a multiple of 8.
func leakGo(dst, x []float32, r, gain, state float32) {
	w := powers(r)
	last := w
	for i := range last {
		last[i] *= state
	}
	for i := range dst {
		v := x[8+i]
		for k := range 7 {
			v += float32(x[7+i-k] * w[k])
		}
		v = float32(gain*v) + last[i&7]
		dst[i] = v
		last[i&7] = v * w[7]
	}
}

// leakBackGo is the same from the end to the start, with eight zeros behind the last number of x
// and nothing behind dst. It returns the largest result.
func leakBackGo(dst, x []float32, r, gain float32) (peak float32) {
	w := powers(r)
	var last [8]float32
	for i := len(dst) - 1; i >= 0; i-- {
		v := x[i]
		for k := range 7 {
			v += float32(x[i+1+k] * w[k])
		}
		v = float32(gain*v) + last[i&7]
		dst[i] = v
		last[i&7] = v * w[7]
		peak = max(peak, v)
	}
	return peak
}

// highPassGo leaves out low frequencies: each number of y is x[0] - 2·x[-1] + x[-2], and the one
// before in y less half of that before it. The numbers of x and y start at 8, behind zeros, and
// len(y) is a multiple of 8.
func highPassGo(y, x []float32) {
	x = x[:len(y)]
	for i := 8; i < len(y); i++ {
		v := x[i] - x[i-1] - float32(0.5*x[i-2])
		v += float32(0.25 * (x[i-4] + x[i-5]))
		y[i] = v + float32(0.125*(x[i-6]-x[i-8])) + float32(0.0625*y[i-8])
	}
}

// pairEnergiesGo sets dst to the sums of the squares of two numbers, and returns the sum of all.
// The length of dst is a multiple of 8.
func pairEnergiesGo(dst, x []float32) float32 {
	var sums [8]float32
	for i := range dst {
		a, b := x[2*i], x[2*i+1]
		dst[i] = float32(a*a) + float32(b*b)
		sums[i&7] += dst[i]
	}
	return dotRest(&sums, nil, nil)
}

// splitPairsGo sets u and v to the even and the odd samples of the average of one or two channels.
func splitPairsGo(u, v []float32, in [][]float32) {
	x := in[0]
	v = v[:len(u)]
	if len(in) == 1 {
		for i := range u {
			u[i], v[i] = x[2*i], x[2*i+1]
		}
		return
	}
	y := in[1]
	for i := range u {
		u[i], v[i] = 0.5*(x[2*i]+y[2*i]), 0.5*(x[2*i+1]+y[2*i+1])
	}
}

// combineGo makes the results of the two filters of halve from their input and what they remember
// for each sample. Dst gets half of the sums. The energy of the differences comes on top of sums.
func combineGo(dst, u, v, a, b []float32, first, second float32, sums *[8]float32) float32 {
	for i := range dst {
		p := float32((1-first)*a[i]) + float32(first*u[i])
		q := float32((1-second)*b[i]) + float32(second*v[i])
		dst[i] = 0.5 * (p + q)
		sums[i&7] += float32((p - q) * (p - q))
	}
	return dotRest(sums, nil, nil)
}

// dotsGo returns the products of x with three others. The results are those of dot.
func dotsGo(x, a, b, c []float32) (float32, float32, float32) {
	return dotGo(x, a[:len(x)]), dotGo(x, b[:len(x)]), dotGo(x, c[:len(x)])
}
