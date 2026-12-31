//go:build goexperiment.simd && amd64 && !nosimd

package mp3

import (
	"simd/archsimd"

	"github.com/notnil/audio/internal/quant"
)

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

// folds has the window for split: for each of 8 groups of 8 sums, the factors of 8 rows of samples.
// They are those of gather, whose sums are v[start:start+8].
var foldStarts = [8]int{0, 8, 25, 17, 41, 33, 48, 56}

var folds = func() (t [8][8][8]float32) {
	for g, start := range foldStarts {
		for i := range 8 {
			for j := range 8 {
				at := start + j
				t[g][i][j] = synthesisValue(64*i + at)
			}
		}
	}
	for i := range 8 {
		t[6][i][0] = 0 // v[48] counts once
	}
	return t
}()

func split(x []float32, out *[8][32]float32) {
	if !avx2 {
		splitGo(x, out)
		return
	}
	x = x[:7*32+512]
	back := archsimd.LoadUint32x8Array(&backward)
	neg := archsimd.LoadUint32x8Array(&minus)
	var p [32]vec // the lines at eight times
	for t := range 8 {
		x := (*[512]float32)(x[32*t:])
		var a, b, c, d vec
		wa, wb, wc, wd := &folds[0], &folds[1], &folds[2], &folds[3]
		for i := range 8 {
			u := (*[64]float32)(x[64*i:])
			a = a.Add(get(u[0:8]).Mul(get(wa[i][:])))
			b = b.Add(get(u[8:16]).Mul(get(wb[i][:])))
			c = c.Add(get(u[25:33]).Mul(get(wc[i][:])))
			d = d.Add(get(u[17:25]).Mul(get(wd[i][:])))
		}
		p[16+t] = a.Sub(c.Permute(back))
		p[24+t] = b.Sub(d.Permute(back))
		a, b, c, d = vec{}, vec{}, vec{}, vec{}
		wa, wb, wc, wd = &folds[4], &folds[5], &folds[6], &folds[7]
		for i := range 8 {
			u := (*[64]float32)(x[64*i:])
			a = a.Add(get(u[41:49]).Mul(get(wa[i][:])))
			b = b.Add(get(u[33:41]).Mul(get(wb[i][:])))
			c = c.Add(get(u[48:56]).Mul(get(wc[i][:])))
			d = d.Add(get(u[56:64]).Mul(get(wd[i][:])))
		}
		p[t] = flip(a.Permute(back).Add(c), neg)
		p[8+t] = flip(b.Permute(back).Add(d), neg)
	}
	for j := range 4 {
		transpose((*[8]vec)(p[8*j:]))
	}
	cosines3x8(&p)
	for j := range 4 {
		m := (*[8]vec)(p[8*j:])
		transpose(m)
		for t := range m {
			put(out[t][8*j:], m[t])
		}
	}
	archsimd.ClearAVXUpperBits()
}

// cosines3x8 is cosines3 for eight at once.
func cosines3x8(a *[32]vec) {
	var b [32]vec
	// The sums, down to transforms of 4 numbers.
	last := vec{}
	for i := range 16 {
		v := a[2*i+1]
		b[i], b[16+i] = a[2*i], v.Add(last)
		last = v
	}
	for from := 0; from < 32; from += 16 {
		x, y := (*[16]vec)(b[from:]), (*[16]vec)(a[from:])
		last := vec{}
		for i := range 8 {
			v := x[2*i+1]
			y[i], y[8+i] = x[2*i], v.Add(last)
			last = v
		}
	}
	s2, s40, s41 := archsimd.BroadcastFloat32x8(secants[1]), archsimd.BroadcastFloat32x8(secants[2]), archsimd.BroadcastFloat32x8(secants[3])
	s80, s81, s82, s83 := archsimd.BroadcastFloat32x8(secants[4]), archsimd.BroadcastFloat32x8(secants[5]), archsimd.BroadcastFloat32x8(secants[6]), archsimd.BroadcastFloat32x8(secants[7])
	for from := 0; from < 32; from += 8 {
		// Eight numbers at once stay in registers.
		x := (*[8]vec)(a[from:])
		x1, x3, x5 := x[1], x[3], x[5]
		o0, o1, o2, o3 := x1, x3.Add(x1), x5.Add(x3), x[7].Add(x5)
		four := func(e0, e1, e2, e3 vec) (vec, vec, vec, vec) {
			p, q := e2.Mul(s2), e3.Add(e1).Mul(s2)
			a, b := e0.Add(p), e0.Sub(p)
			c, d := e1.Add(q).Mul(s40), e1.Sub(q).Mul(s41)
			return a.Add(c), b.Add(d), b.Sub(d), a.Sub(c)
		}
		e0, e1, e2, e3 := four(x[0], x[2], x[4], x[6])
		o0, o1, o2, o3 = four(o0, o1, o2, o3)
		o0, o1, o2, o3 = o0.Mul(s80), o1.Mul(s81), o2.Mul(s82), o3.Mul(s83)
		x[0], x[7] = e0.Add(o0), e0.Sub(o0)
		x[1], x[6] = e1.Add(o1), e1.Sub(o1)
		x[2], x[5] = e2.Add(o2), e2.Sub(o2)
		x[3], x[4] = e3.Add(o3), e3.Sub(o3)
	}
	for from := 0; from < 32; from += 16 {
		x, y := (*[16]vec)(a[from:]), (*[16]vec)(b[from:])
		for i := range 8 {
			e, o := x[i], x[8+i].Mul(archsimd.BroadcastFloat32x8(secants[8+i]))
			y[i], y[15-i] = e.Add(o), e.Sub(o)
		}
	}
	for i := range 16 {
		e, o := b[i], b[16+i].Mul(archsimd.BroadcastFloat32x8(secants[16+i]))
		a[i], a[31-i] = e.Add(o), e.Sub(o)
	}
}

func longSpectrum(x []float32, rows *[36][32]float32, at int, window *[36]float32) {
	if !avx2 {
		longSpectrumGo(x, rows, at, window)
		return
	}
	in := func(i int) vec {
		return get(rows[i][at:]).Mul(archsimd.BroadcastFloat32x8(window[i]))
	}
	var z [18]vec
	for i := range 9 {
		z[i] = in(26 - i).Add(in(27 + i))
		z[9+i] = in(i).Add(in(17 - i))
	}
	neg := archsimd.LoadUint32x8Array(&minus)
	var c, s [9]vec
	c[0], s[0] = flip(z[0], neg), z[17]
	for i := range 4 {
		a, b, d, e := z[4*i+1], z[4*i+2], z[4*i+3], z[4*i+4]
		s[8-2*i] = a.Sub(b)
		c[1+2*i] = a.Add(b)
		s[7-2*i] = e.Sub(d)
		c[2+2*i] = flip(d.Add(e), neg)
	}
	ninths(&c)
	ninths(&s)
	var out [24]vec
	for i := range 9 {
		c, s := c[i], s[i]
		if i&1 != 0 {
			s = flip(s, neg)
		}
		t := &turns36[i]
		tc, ts := archsimd.BroadcastFloat32x8(t[1]), archsimd.BroadcastFloat32x8(t[0])
		out[9+i] = c.Mul(tc).Add(s.Mul(ts))
		out[8-i] = c.Mul(ts).Sub(s.Mul(tc))
	}
	x = x[:8*18]
	for _, from := range [3]int{0, 8, 16} {
		transpose((*[8]vec)(out[from:]))
	}
	for lane := range 8 {
		y := x[18*lane:][:18]
		put(y, out[lane])
		put(y[8:], out[8+lane])
	}
	// The last two are the start of vectors. Each is written before the next subband.
	var last [8][8]float32
	for lane := range 8 {
		put(last[lane][:], out[16+lane])
	}
	archsimd.ClearAVXUpperBits()
	for lane := range 8 {
		x[18*lane+16], x[18*lane+17] = last[lane][0], last[lane][1]
	}
}

func addPairs(t *[256]sums, q []int32, s *sums) {
	if !avx2 {
		addPairsGo(t, q, s)
		return
	}
	v := archsimd.LoadUint16x16Array((*[lanes]uint16)(s))
	for ; len(q) >= 2; q = q[2:] {
		v = v.Add(archsimd.LoadUint16x16Array((*[lanes]uint16)(&t[(min(q[0], 15)*16+min(q[1], 15))&255])))
	}
	v.StoreArray((*[lanes]uint16)(s))
	archsimd.ClearAVXUpperBits()
}

func deepen(depths *[5][allGains]float32, costs *[allGains]float32, from, step, most int) {
	if !avx2 {
		deepenGo(depths, costs, from, step, most)
		return
	}
	// The start is moved so that the vectors end with the gains.
	for i := from - (8-(allGains-from)&7)&7; i < allGains; i += 8 {
		at := func(f int) vec { return get(costs[i-f*step:]) }
		v := at(0)
		if most > 0 {
			v = v.Min(at(1))
			put(depths[1][i:], v)
		}
		if most > 1 {
			v = v.Min(at(2)).Min(at(3))
			put(depths[2][i:], v)
		}
		if most > 2 {
			v = v.Min(at(4)).Min(at(5)).Min(at(6)).Min(at(7))
			put(depths[3][i:], v)
		}
		if most > 3 {
			v = v.Min(at(8)).Min(at(9)).Min(at(10)).Min(at(11)).Min(at(12)).Min(at(13)).Min(at(14)).Min(at(15))
			put(depths[4][i:], v)
		}
	}
	archsimd.ClearAVXUpperBits()
}

// addTo takes lengths that are multiples of 8.
func addTo(dst, x []float32) {
	if !avx2 {
		addToGo(dst, x)
		return
	}
	for len(dst) >= 8 && len(x) >= 8 {
		put(dst[:8], get(dst[:8]).Add(get(x[:8])))
		dst, x = dst[8:], x[8:]
	}
	archsimd.ClearAVXUpperBits()
}

// numbers are those from 0 on.
var numbers = func() (t [allGains + 8]float32) {
	for i := range t {
		t[i] = float32(i)
	}
	return t
}()

func ramp(dst []float32, first, slope, most float32) {
	i := 0
	if avx2 {
		f, s, m := archsimd.BroadcastFloat32x8(first), archsimd.BroadcastFloat32x8(slope), archsimd.BroadcastFloat32x8(most)
		for ; i+8 <= len(dst) && i < allGains; i += 8 {
			put(dst[i:], f.Add(get(numbers[i:]).Mul(s)).Min(m))
		}
		archsimd.ClearAVXUpperBits()
	}
	rampGo(dst, first, slope, most, i)
}

// lowestSums takes lengths that are multiples of 8.
func lowestSums(dst, a, b []float32, add float32) {
	if !avx2 {
		lowestSumsGo(dst, a, b, add)
		return
	}
	a, b = a[:len(dst)], b[:len(dst)]
	x := archsimd.BroadcastFloat32x8(add)
	for i := 0; i+8 <= len(dst); i += 8 {
		put(dst[i:], get(dst[i:]).Min(get(a[i:]).Add(get(b[i:])).Add(x)))
	}
	archsimd.ClearAVXUpperBits()
}

func loudness(x []float32) float32 {
	if !avx2 {
		return loudnessGo(x)
	}
	t := &highPass
	w0, w1, w2 := archsimd.BroadcastFloat32x8(t[0]), archsimd.BroadcastFloat32x8(t[1]), archsimd.BroadcastFloat32x8(t[2])
	w3, w4, w5 := archsimd.BroadcastFloat32x8(t[3]), archsimd.BroadcastFloat32x8(t[4]), archsimd.BroadcastFloat32x8(t[5])
	w6, w7, w8 := archsimd.BroadcastFloat32x8(t[6]), archsimd.BroadcastFloat32x8(t[7]), archsimd.BroadcastFloat32x8(t[8])
	var sum vec
	for ; len(x) >= 16; x = x[8:] {
		p := (*[16]float32)(x)
		y := get(p[8:16]).Mul(w0).Add(get(p[7:15]).Mul(w1)).Add(get(p[6:14]).Mul(w2))
		y = y.Add(get(p[5:13]).Mul(w3)).Add(get(p[4:12]).Mul(w4)).Add(get(p[3:11]).Mul(w5))
		y = y.Add(get(p[2:10]).Mul(w6)).Add(get(p[1:9]).Mul(w7)).Add(get(p[0:8]).Mul(w8))
		sum = sum.Add(y.Mul(y))
	}
	var sums [8]float32
	sum.StoreArray(&sums)
	archsimd.ClearAVXUpperBits()
	return addUp(&sums)
}

func measure(power, root []float32) (sum, peak, form float32) {
	if !avx2 || len(power) < 8 {
		return measureGo(power, root, &[3][8]float32{})
	}
	var a, b, c vec
	i := 0
	for ; i+8 <= len(power) && i+8 <= len(root); i += 8 {
		p, r := get(power[i:]), get(root[i:])
		a, b, c = a.Add(p), b.Max(p), c.Add(r.Mul(r))
	}
	var sums [3][8]float32
	a.StoreArray(&sums[0])
	b.StoreArray(&sums[1])
	c.StoreArray(&sums[2])
	archsimd.ClearAVXUpperBits()
	return measureGo(power[i:], root[i:], &sums)
}

func energy(x []float32) float32 {
	if !avx2 || len(x) < 8 {
		return energyGo(x, &[8]float32{})
	}
	var a vec
	for ; len(x) >= 8; x = x[8:] {
		v := get(x)
		a = a.Add(v.Mul(v))
	}
	var sums [8]float32
	a.StoreArray(&sums)
	archsimd.ClearAVXUpperBits()
	return energyGo(x, &sums)
}

func addSizes(curve *[16]float32, at, width, value, least float32) {
	if !avx2 {
		addSizesGo(curve, at, width, value, least)
		return
	}
	a, w := archsimd.BroadcastFloat32x8(at), archsimd.BroadcastFloat32x8(width)
	v, l := archsimd.BroadcastFloat32x8(value), archsimd.BroadcastFloat32x8(least)
	four, zero := archsimd.BroadcastFloat32x8(4), vec{}
	bend, slope := archsimd.BroadcastFloat32x8(0.0775), archsimd.BroadcastFloat32x8(0.542)
	for i := 0; i < 16; i += 8 {
		x := get(logWeights[i:]).Add(a)
		low := x.Max(zero).Min(four)
		bits := low.Mul(low).Mul(bend).Add(x.Sub(four).Max(zero).Mul(slope)).Mul(w)
		used := get(weights[i:]).Mul(v).Greater(bits.Add(l))
		put(curve[i:], get(curve[i:]).Add(bits.IfElse(used, zero)))
	}
	archsimd.ClearAVXUpperBits()
}

// everywhere has the indices that put a number of a vector into all places.
var everywhere = func() (t [8][8]uint32) {
	for i := range t {
		for j := range t[i] {
			t[i][j] = uint32(i)
		}
	}
	return t
}()

// tries takes the numbers out of vectors, as Go loads single ones with old instructions, which are
// very slow between those for vectors.
func tries(x, power, root *[lines]float32, lo, hi, g int, peak float32, noise *[candidates]float32, ones, sums *[candidates]int32) {
	switch {
	case !avx2:
		triesGo(x[lo:hi], power[lo:hi], root[lo:hi], g, noise, ones, sums)
	case peak*stepParts.up[g]+0.4054 < 8:
		for j := 0; j < candidates; j += 8 {
			triesNear(x, power, lo, hi, g+j, (*[8]float32)(noise[j:]), (*[8]int32)(ones[j:]), (*[8]int32)(sums[j:]))
		}
	default:
		for j := 0; j < candidates; j += 8 {
			triesFar(x, power, root, lo, hi, g+j, (*[8]float32)(noise[j:]), (*[8]int32)(ones[j:]), (*[8]int32)(sums[j:]))
		}
	}
}

// triesNear is for bands with values below 8. No comparison of floats must be in the loops, as it is
// one of the old instructions too.
func triesNear(x, power *[lines]float32, lo, hi, g int, noise *[8]float32, ones, sums *[8]int32) {
	up, down := get(stepParts.up[g:]), get(stepParts.down[g:])
	small, round := archsimd.LoadFloat32x8Array(&quant.Small), archsimd.BroadcastFloat32x8(0.4054)
	abs, zero := archsimd.BroadcastUint32x8(1<<31-1), archsimd.Int32x8{}
	var e vec
	var n, s archsimd.Int32x8
	for from := lo &^ 7; from < hi; from += 8 {
		lanes := everywhere[max(lo-from, 0):min(hi-from, 8)]
		xs := get(x[from:]).ToBits().And(abs).BitsToFloat32()
		ps := get(power[from:])
		for i := range lanes {
			lane := archsimd.LoadUint32x8Array(&lanes[i])
			v := ps.Permute(lane).Mul(up).Add(round).ConvertToInt32()
			d := xs.Permute(lane).Sub(small.Permute(v.AsUint32x8()).Mul(down))
			e = e.Add(d.Mul(d))
			n = n.Sub(v.Greater(zero).ToInt32x8())
			s = s.Add(v)
		}
	}
	e.StoreArray(noise)
	n.StoreArray(ones)
	s.StoreArray(sums)
	archsimd.ClearAVXUpperBits()
}

func triesFar(x, power, root *[lines]float32, lo, hi, g int, noise *[8]float32, ones, sums *[8]int32) {
	up, down, slope := get(stepParts.up[g:]), get(stepParts.down[g:]), get(stepParts.slope[g:])
	small, round := archsimd.LoadFloat32x8Array(&quant.Small), archsimd.BroadcastFloat32x8(0.4054)
	abs, zero := archsimd.BroadcastUint32x8(1<<31-1), archsimd.Int32x8{}
	seven, fifteen := archsimd.BroadcastInt32x8(7), archsimd.BroadcastInt32x8(15)
	var e vec
	var n, s archsimd.Int32x8
	for from := lo &^ 7; from < hi; from += 8 {
		lanes := everywhere[max(lo-from, 0):min(hi-from, 8)]
		xs := get(x[from:]).ToBits().And(abs).BitsToFloat32()
		ps, rs := get(power[from:]), get(root[from:])
		for i := range lanes {
			lane := archsimd.LoadUint32x8Array(&lanes[i])
			u := ps.Permute(lane).Mul(up)
			v := u.Add(round).ConvertToInt32()
			d := xs.Permute(lane).Sub(small.Permute(v.AsUint32x8()).Mul(down))
			far := u.Sub(v.ConvertToFloat32()).Mul(rs.Permute(lane).Mul(slope))
			d = far.IfElse(v.Greater(seven), d)
			e = e.Add(d.Mul(d))
			n = n.Sub(v.Greater(zero).ToInt32x8())
			s = s.Add(v.Min(fifteen))
		}
	}
	e.StoreArray(noise)
	n.StoreArray(ones)
	s.StoreArray(sums)
	archsimd.ClearAVXUpperBits()
}
