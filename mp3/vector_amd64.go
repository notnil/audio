//go:build goexperiment.simd && amd64 && !nosimd

package mp3

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

type vec = archsimd.Float32x8

var (
	minus    = [8]uint32{1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31, 1 << 31}
	minusOdd = [8]uint32{0, 1 << 31, 0, 1 << 31, 0, 1 << 31, 0, 1 << 31}
	backward = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}
)

func flip(v vec, sign archsimd.Uint32x8) vec { return v.ToBits().Xor(sign).BitsToFloat32() }

func get(x []float32) vec        { return archsimd.LoadFloat32x8Array((*[8]float32)(x)) }
func put(x []float32, v vec)     { v.StoreArray((*[8]float32)(x)) }
func times(v vec, x float32) vec { return v.Mul(archsimd.BroadcastFloat32x8(x)) }

// transpose turns rows into columns.
func transpose(m *[8]vec) {
	a, b, c, d, e, f, g, h := m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7]
	a, b = a.ConcatPermuteScalarsGrouped(0, 1, 4, 5, b), a.ConcatPermuteScalarsGrouped(2, 3, 6, 7, b)
	c, d = c.ConcatPermuteScalarsGrouped(0, 1, 4, 5, d), c.ConcatPermuteScalarsGrouped(2, 3, 6, 7, d)
	e, f = e.ConcatPermuteScalarsGrouped(0, 1, 4, 5, f), e.ConcatPermuteScalarsGrouped(2, 3, 6, 7, f)
	g, h = g.ConcatPermuteScalarsGrouped(0, 1, 4, 5, h), g.ConcatPermuteScalarsGrouped(2, 3, 6, 7, h)
	a, c, i, j := a.ConcatPermuteScalarsGrouped(0, 2, 4, 6, c), a.ConcatPermuteScalarsGrouped(1, 3, 5, 7, c), b.ConcatPermuteScalarsGrouped(0, 2, 4, 6, d), b.ConcatPermuteScalarsGrouped(1, 3, 5, 7, d)
	e, g, k, l := e.ConcatPermuteScalarsGrouped(0, 2, 4, 6, g), e.ConcatPermuteScalarsGrouped(1, 3, 5, 7, g), f.ConcatPermuteScalarsGrouped(0, 2, 4, 6, h), f.ConcatPermuteScalarsGrouped(1, 3, 5, 7, h)
	m[0] = a.ConcatPermute128Scalars(0, 2, e)
	m[1] = c.ConcatPermute128Scalars(0, 2, g)
	m[2] = i.ConcatPermute128Scalars(0, 2, k)
	m[3] = j.ConcatPermute128Scalars(0, 2, l)
	m[4] = a.ConcatPermute128Scalars(1, 3, e)
	m[5] = c.ConcatPermute128Scalars(1, 3, g)
	m[6] = i.ConcatPermute128Scalars(1, 3, k)
	m[7] = j.ConcatPermute128Scalars(1, 3, l)
}

func scale(x []float32, v float32) {
	if len(x) < 16 || !avx2 {
		scaleGo(x, v)
		return
	}
	w := archsimd.BroadcastFloat32x8(v)
	for ; len(x) >= 8; x = x[8:] {
		p := (*[8]float32)(x)
		archsimd.LoadFloat32x8Array(p).Mul(w).StoreArray(p)
	}
	archsimd.ClearAVXUpperBits()
	scaleGo(x, v)
}

func both(x, y []float32) {
	if !avx2 {
		bothGo(x, y)
		return
	}
	y = y[:len(x)]
	for len(x) >= 8 && len(y) >= 8 {
		p, q := (*[8]float32)(x), (*[8]float32)(y)
		a, b := archsimd.LoadFloat32x8Array(p), archsimd.LoadFloat32x8Array(q)
		a.Add(b).StoreArray(p)
		a.Sub(b).StoreArray(q)
		x, y = x[8:], y[8:]
	}
	archsimd.ClearAVXUpperBits()
	bothGo(x, y)
}

var aliasSines, aliasCosines = func() (s, c [8]float32) {
	for i, w := range aliases {
		s[i], c[i] = w[1], w[0]
	}
	return s, c
}()

func smooth(x *[lines]float32, n int) {
	if !avx2 {
		smoothGo(x, n)
		return
	}
	c, s := archsimd.LoadFloat32x8Array(&aliasCosines), archsimd.LoadFloat32x8Array(&aliasSines)
	back := archsimd.LoadUint32x8Array(&backward)
	for k := 1; k <= n; k++ {
		p := (*[16]float32)(x[18*k-8:])
		d, u := archsimd.LoadFloat32x8(p[:8]).Permute(back), archsimd.LoadFloat32x8(p[8:])
		u.Mul(c).Sub(d.Mul(s)).Store(p[8:])
		u.Mul(s).Add(d.Mul(c)).Permute(back).Store(p[:8])
	}
	archsimd.ClearAVXUpperBits()
}

// ninths is thirds for eight at once.
func ninths(y *[9]vec) {
	half := archsimd.BroadcastFloat32x8(0.5)
	s0, s2, s4, s6, s8 := y[0], y[2], y[4], y[6], y[8]
	t0 := s0.Add(s6.Mul(half))
	s0 = s0.Sub(s6)
	t4 := times(s4.Add(s2), 0.93969262)
	t2 := times(s8.Add(s2), 0.76604444)
	s6 = times(s4.Sub(s8), 0.17364818)
	s4 = s4.Add(s8.Sub(s2))
	s2 = s0.Sub(s4.Mul(half))
	y[4] = s4.Add(s0)
	s8 = t0.Sub(t2).Add(s6)
	s0 = t0.Sub(t4).Add(t2)
	s4 = t0.Add(t4).Sub(s6)

	s1, s3, s5, s7 := y[1], y[3], y[5], y[7]
	root := archsimd.BroadcastFloat32x8(0.8660254)
	s3 = s3.Mul(root)
	t0 = times(s5.Add(s1), 0.98480775)
	t4 = times(s5.Sub(s7), 0.34202014)
	t2 = times(s1.Add(s7), 0.64278761)
	s1 = s1.Sub(s5).Sub(s7).Mul(root)
	s5 = t0.Sub(s3).Sub(t2)
	s7 = t4.Sub(s3).Sub(t0)
	s3 = t4.Add(s3).Sub(t2)

	y[0] = s4.Sub(s7)
	y[1] = s2.Add(s1)
	y[2] = s0.Sub(s3)
	y[3] = s8.Add(s5)
	y[5] = s8.Sub(s5)
	y[6] = s0.Add(s3)
	y[7] = s2.Sub(s1)
	y[8] = s4.Add(s7)
}

func long(x []float32, overlap *[9][8]float32, window *[9][2]float32, out *samples, at int) {
	if !avx2 {
		longGo(x, overlap, window, out, at)
		return
	}
	x = x[:8*18]
	var rows [18]vec
	for _, from := range [3]int{10, 8, 0} { // the first one is for the last two rows
		m := (*[8]vec)(rows[from:])
		for i := range m {
			m[i] = get(x[18*i+from:])
		}
		transpose(m)
	}
	neg := archsimd.LoadUint32x8Array(&minus)
	var c, s [9]vec
	c[0], s[0] = flip(rows[0], neg), rows[17]
	for i := range 4 {
		a, b, d, e := rows[4*i+1], rows[4*i+2], rows[4*i+3], rows[4*i+4]
		s[8-2*i] = a.Sub(b)
		c[1+2*i] = a.Add(b)
		s[7-2*i] = e.Sub(d)
		c[2+2*i] = flip(d.Add(e), neg)
	}
	ninths(&c)
	ninths(&s)
	odd := archsimd.LoadUint32x8Array(&minusOdd)
	for i := range 9 {
		c, s := c[i], s[i]
		if i&1 != 0 {
			s = flip(s, neg)
		}
		t, w := &turns36[i], &window[i]
		tc, ts := archsimd.BroadcastFloat32x8(t[1]), archsimd.BroadcastFloat32x8(t[0])
		wa, wb := archsimd.BroadcastFloat32x8(w[0]), archsimd.BroadcastFloat32x8(w[1])
		before := archsimd.LoadFloat32x8Array(&overlap[i])
		sum := c.Mul(tc).Add(s.Mul(ts))
		c.Mul(ts).Sub(s.Mul(tc)).StoreArray(&overlap[i])
		u := before.Mul(wa).Sub(sum.Mul(wb))
		v := before.Mul(wb).Add(sum.Mul(wa))
		if i&1 != 0 {
			u = flip(u, odd)
		} else {
			v = flip(v, odd)
		}
		put(out[i][at:], u)
		put(out[17-i][at:], v)
	}
	archsimd.ClearAVXUpperBits()
}

func cosines(in [][32]float32, rows [][64]float32) {
	if !avx2 || len(in) != 8 || len(rows) != 8 {
		cosinesRows(in, rows)
		return
	}
	var x [4][8]vec
	for j := range x {
		m := &x[j]
		for t := range m {
			m[t] = get(in[t][8*j:])
		}
		transpose(m)
	}
	var t [4][8]vec
	for i := range 8 {
		x0, x1, x2, x3 := x[0][i], x[1][7-i], x[2][i], x[3][7-i]
		w := &secants16[i]
		t0, t1 := x0.Add(x3), x1.Add(x2)
		t2, t3 := times(x1.Sub(x2), w[0]), times(x0.Sub(x3), w[1])
		last := archsimd.BroadcastFloat32x8(w[2])
		t[0][i] = t0.Add(t1)
		t[1][i] = t0.Sub(t1).Mul(last)
		t[2][i] = t3.Add(t2)
		t[3][i] = t3.Sub(t2).Mul(last)
	}
	for i := range t {
		x := &t[i]
		x0, x1, x2, x3, x4, x5, x6, x7 := x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
		xt := x0.Sub(x7)
		x0 = x0.Add(x7)
		x7 = x1.Sub(x6)
		x1 = x1.Add(x6)
		x6 = x2.Sub(x5)
		x2 = x2.Add(x5)
		x5 = x3.Sub(x4)
		x3 = x3.Add(x4)
		x4 = x0.Sub(x3)
		x0 = x0.Add(x3)
		x3 = x1.Sub(x2)
		x1 = x1.Add(x2)
		x[0] = x0.Add(x1)
		x[4] = times(x0.Sub(x1), 0.70710677)
		x5 = x5.Add(x6)
		x6 = times(x6.Add(x7), 0.70710677)
		x7 = x7.Add(xt)
		x3 = times(x3.Add(x4), 0.70710677)
		x5 = x5.Sub(times(x7, 0.198912367))
		x7 = x7.Add(times(x5, 0.382683432))
		x5 = x5.Sub(times(x7, 0.198912367))
		x0 = xt.Sub(x6)
		xt = xt.Add(x6)
		x[1] = times(xt.Add(x7), 0.50979561)
		x[2] = times(x4.Add(x3), 0.54119611)
		x[3] = times(x0.Sub(x5), 0.60134488)
		x[5] = times(x0.Add(x5), 0.89997619)
		x[6] = times(x4.Sub(x3), 1.30656302)
		x[7] = times(xt.Sub(x7), 2.56291556)
	}
	// The rows are y[16:], 0, -y[31:0:-1], -y[:16].
	var y [64]vec
	neg := archsimd.LoadUint32x8Array(&minus)
	for i := range 8 {
		var next1, next3 vec
		a, b, c := t[0][i], t[2][i], t[1][i]
		d := t[3][i]
		if i < 7 {
			next1, next3 = t[1][i+1], t[3][i+1]
			sum := d.Add(next3)
			b, d = b.Add(sum), t[2][i+1].Add(sum)
			c = c.Add(next1)
		} else {
			b = b.Add(d)
		}
		k := 4 * i
		if i >= 4 {
			y[k-16], y[k-15], y[k-14], y[k-13] = a, b, c, d
		}
		a, b, c, d = flip(a, neg), flip(b, neg), flip(c, neg), flip(d, neg)
		if i < 4 {
			y[48+k], y[49+k], y[50+k], y[51+k] = a, b, c, d
		}
		y[48-k], y[47-k], y[46-k], y[45-k] = a, b, c, d
	}
	y[16] = vec{}
	for j := range 8 {
		m := (*[8]vec)(y[8*j:])
		transpose(m)
		for t := range m {
			put(rows[t][8*j:], m[t])
		}
	}
	archsimd.ClearAVXUpperBits()
}

func fold(rows *[16][64]float32, out *[32]float32) {
	if !avx2 {
		foldGo(rows, out)
		return
	}
	var a0, a1, a2, a3, b0, b1, b2, b3 vec
	for i := range 8 {
		v, w := (*[32]float32)(rows[15-2*i][:32]), &synthesisWindow[2*i]
		a0 = a0.Add(get(v[0:8]).Mul(get(w[0:8])))
		a1 = a1.Add(get(v[8:16]).Mul(get(w[8:16])))
		a2 = a2.Add(get(v[16:24]).Mul(get(w[16:24])))
		a3 = a3.Add(get(v[24:32]).Mul(get(w[24:32])))
		v, w = (*[32]float32)(rows[14-2*i][32:]), &synthesisWindow[2*i+1]
		b0 = b0.Add(get(v[0:8]).Mul(get(w[0:8])))
		b1 = b1.Add(get(v[8:16]).Mul(get(w[8:16])))
		b2 = b2.Add(get(v[16:24]).Mul(get(w[16:24])))
		b3 = b3.Add(get(v[24:32]).Mul(get(w[24:32])))
	}
	put(out[0:8], a0.Add(b0))
	put(out[8:16], a1.Add(b1))
	put(out[16:24], a2.Add(b2))
	put(out[24:32], a3.Add(b3))
	archsimd.ClearAVXUpperBits()
}
