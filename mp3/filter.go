package mp3

import "math"

// channel is what one frame leaves to the next for a channel.
type channel struct {
	factors factors
	places  factors

	// The second half of the last granule, in the form that transform uses: nine values for
	// each of 8 subbands beside each other.
	overlap [4][9][8]float32
	quiet   [4]bool // the overlap has only zeros

	history [historyRows + 3*lines/32][64]float32 // of the synthesis
	at      int                                   // of the last historyRows
}

const historyRows = 15

// samples are 18 times for 32 subbands.
type samples [18][32]float32

var (
	turns36 [9][2]float32
	turns12 [3][2]float32
	windows [2][9][2]float32 // for long blocks and those after short ones
)

func init() {
	for i := range turns36 {
		s, c := math.Sincos(math.Pi / 72 * float64(19+2*i))
		turns36[i] = [2]float32{float32(s), float32(c)}
	}
	for i := range turns12 {
		s, c := math.Sincos(math.Pi / 24 * float64(7+2*i))
		turns12[i] = [2]float32{float32(s), float32(c)}
	}
	for i := range 9 {
		s, c := math.Sincos(math.Pi / 72 * float64(35-2*i))
		windows[0][i] = [2]float32{float32(s), float32(c)}
		windows[1][i] = [2]float32{1, 0}
		if i >= 6 {
			s, c := math.Sincos(math.Pi / 24 * float64(23-2*i))
			windows[1][i] = [2]float32{float32(s), float32(c)}
		}
	}
}

// thirds is a transform of 9 values.
func thirds(y *[9]float32) {
	s0, s2, s4, s6, s8 := y[0], y[2], y[4], y[6], y[8]
	t0 := s0 + float32(s6*0.5)
	s0 -= s6
	t4 := float32((s4 + s2) * 0.93969262)
	t2 := float32((s8 + s2) * 0.76604444)
	s6 = float32((s4 - s8) * 0.17364818)
	s4 += s8 - s2
	s2 = s0 - float32(s4*0.5)
	y[4] = s4 + s0
	s8 = t0 - t2 + s6
	s0 = t0 - t4 + t2
	s4 = t0 + t4 - s6

	s1, s3, s5, s7 := y[1], y[3], y[5], y[7]
	s3 = float32(s3 * 0.8660254)
	t0 = float32((s5 + s1) * 0.98480775)
	t4 = float32((s5 - s7) * 0.34202014)
	t2 = float32((s1 + s7) * 0.64278761)
	s1 = float32((s1 - s5 - s7) * 0.8660254)
	s5 = t0 - s3 - t2
	s7 = t4 - s3 - t0
	s3 = t4 + s3 - t2

	y[0] = s4 - s7
	y[1] = s2 + s1
	y[2] = s0 - s3
	y[3] = s8 + s5
	y[5] = s8 - s5
	y[6] = s0 + s3
	y[7] = s2 - s1
	y[8] = s4 + s7
}

// longGo transforms 8 subbands from x to the samples at a subband, and turns every second
// sample of the odd ones around, as the filter bank needs it.
func longGo(x []float32, overlap *[9][8]float32, window *[9][2]float32, out *samples, at int) {
	for lane := range 8 {
		x := x[18*lane:][:18]
		var c, s [9]float32
		c[0], s[0] = -x[0], x[17]
		for i := range 4 {
			a, b, d, e := x[4*i+1], x[4*i+2], x[4*i+3], x[4*i+4]
			s[8-2*i] = a - b
			c[1+2*i] = a + b
			s[7-2*i] = e - d
			c[2+2*i] = -(d + e)
		}
		thirds(&c)
		thirds(&s)
		odd := lane&1 != 0
		for i := range 9 {
			c, s := c[i], s[i]
			if i&1 != 0 {
				s = -s
			}
			t, w := &turns36[i], &window[i]
			before := overlap[i][lane]
			sum := float32(c*t[1]) + float32(s*t[0])
			overlap[i][lane] = float32(c*t[0]) - float32(s*t[1])
			u := float32(before*w[0]) - float32(sum*w[1])
			v := float32(before*w[1]) + float32(sum*w[0])
			if odd {
				if i&1 != 0 {
					u = -u
				} else {
					v = -v
				}
			}
			out[i][at+lane], out[17-i][at+lane] = u, v
		}
	}
}

func three(a, b, c float32) (x, y, z float32) {
	m := float32(b * 0.8660254)
	n := a - float32(c*0.5)
	return n + m, a + c, n - m
}

// short transforms a subband with three short blocks.
func short(x []float32, overlap *[9][8]float32, out *samples, at int) {
	x = x[:18]
	lane := at & 7
	var y [18]float32
	var o [9]float32
	for i := range o {
		o[i] = overlap[i][lane]
	}
	copy(y[:6], o[:6])
	block := func(x []float32, dst *[6]float32, over *[3]float32) {
		var c, s [3]float32
		c[0], c[1], c[2] = three(-x[0], x[6]+x[3], x[12]+x[9])
		s[0], s[1], s[2] = three(x[15], x[12]-x[9], x[6]-x[3])
		s[1] = -s[1]
		for i := range 3 {
			t, w := &turns12[i], &turns12[2-i]
			before := over[i]
			sum := float32(c[i]*t[1]) + float32(s[i]*t[0])
			over[i] = float32(c[i]*t[0]) - float32(s[i]*t[1])
			dst[i] = float32(before*w[0]) - float32(sum*w[1])
			dst[5-i] = float32(before*w[1]) + float32(sum*w[0])
		}
	}
	over := (*[3]float32)(o[6:])
	block(x, (*[6]float32)(y[6:]), over)
	block(x[1:], (*[6]float32)(y[12:]), over)
	block(x[2:], (*[6]float32)(o[:]), over)
	for i := range o {
		overlap[i][lane] = o[i]
	}
	for i, v := range y {
		if i&at&1 != 0 {
			v = -v
		}
		out[i][at] = v
	}
}

// transform makes the samples of the subbands of a granule. The first subbands, if there are
// any in fixed, have long blocks with the usual window whatever the others have.
func (c *channel) transform(x *[lines]float32, g *granule, top, fixed int, out *samples) {
	w := &windows[0]
	if g.block == blockStop {
		w = &windows[1]
	}
	for i := range 4 {
		at := 8 * i
		part := x[18*at : 18*(at+8)]
		o := &c.overlap[i]
		empty := 18*at >= top
		if empty && c.quiet[i] {
			for t := range out {
				clear(out[t][at : at+8])
			}
			continue
		}
		c.quiet[i] = empty
		first := *o
		if g.block != blockShort {
			long(part, o, w, out, at)
		} else {
			for lane := range 8 {
				short(part[18*lane:], o, out, at+lane)
			}
		}
		if i == 0 && fixed > 0 {
			var y samples
			long(part, &first, &windows[0], &y, 0)
			for k := range first {
				copy(o[k][:fixed], first[k][:fixed])
			}
			for t := range y {
				copy(out[t][:fixed], y[t][:fixed])
			}
		}
	}
}

var (
	secants16 [8][3]float32
	secants4  = [4]float32{0.5 / 0.9807852804032304, 0.5 / 0.9238795325112867, 0.5 / 0.8314696123025452, 0.5 / 0.7071067811865476}
)

func init() {
	f := func(k, n int) float32 { return float32(0.5 / math.Cos(math.Pi*float64(2*k+1)/float64(n))) }
	for i := range secants16 {
		secants16[i] = [3]float32{f(15-i, 64), f(i, 64), f(i, 32)}
	}
}

// cosines does the transform of the synthesis for the time t.
func cosinesGo(x *[32]float32, y *[32]float32) {
	var t [4][8]float32
	for i := range 8 {
		x0, x1, x2, x3 := x[i], x[15-i], x[16+i], x[31-i]
		w := &secants16[i]
		t0, t1 := x0+x3, x1+x2
		t2, t3 := float32((x1-x2)*w[0]), float32((x0-x3)*w[1])
		t[0][i] = t0 + t1
		t[1][i] = float32((t0 - t1) * w[2])
		t[2][i] = t3 + t2
		t[3][i] = float32((t3 - t2) * w[2])
	}
	for i := range t {
		x := &t[i]
		x0, x1, x2, x3, x4, x5, x6, x7 := x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]
		xt := x0 - x7
		x0 += x7
		x7 = x1 - x6
		x1 += x6
		x6 = x2 - x5
		x2 += x5
		x5 = x3 - x4
		x3 += x4
		x4 = x0 - x3
		x0 += x3
		x3 = x1 - x2
		x1 += x2
		x[0] = x0 + x1
		x[4] = float32((x0 - x1) * 0.70710677)
		x5 += x6
		x6 = float32((x6 + x7) * 0.70710677)
		x7 += xt
		x3 = float32((x3 + x4) * 0.70710677)
		x5 -= float32(x7 * 0.198912367) // a rotation by π/8
		x7 += float32(x5 * 0.382683432)
		x5 -= float32(x7 * 0.198912367)
		x0 = xt - x6
		xt += x6
		x[1] = float32((xt + x7) * 0.50979561)
		x[2] = float32((x4 + x3) * 0.54119611)
		x[3] = float32((x0 - x5) * 0.60134488)
		x[5] = float32((x0 + x5) * 0.89997619)
		x[6] = float32((x4 - x3) * 1.30656302)
		x[7] = float32((xt - x7) * 2.56291556)
	}
	for i := range 7 {
		y := (*[4]float32)(y[4*i:])
		sum := t[3][i] + t[3][i+1]
		y[0] = t[0][i]
		y[1] = t[2][i] + sum
		y[2] = t[1][i] + t[1][i+1]
		y[3] = t[2][i+1] + sum
	}
	y[28], y[29], y[30], y[31] = t[0][7], t[2][7]+t[3][7], t[1][7], t[3][7]
}

// unfoldGo makes a row of the history from the result of cosines.
func unfoldGo(y *[32]float32, v *[64]float32) {
	copy(v[:16], y[16:])
	v[16] = 0
	for i := range 31 {
		v[17+i] = -y[31-i]
	}
	for i := range 16 {
		v[48+i] = -y[i]
	}
}

// synthesisWindow has 16 rows for 32 samples.
var synthesisWindow [16][32]float32

func init() {
	for i := range 512 {
		w := window[min(i, 512-i)]
		if i>>6&1 != 0 {
			w = -w
		}
		synthesisWindow[i>>5][i&31] = float32(w) / 65536
	}
}

// foldGo adds up what the history has for 32 samples.
func foldGo(rows *[16][64]float32, out *[32]float32) {
	for j := range out {
		var a, b float32
		for i := 0; i < 16; i += 2 {
			a += float32(rows[15-i][j] * synthesisWindow[i][j])
			b += float32(rows[14-i][32+j] * synthesisWindow[i+1][j])
		}
		out[j] = a + b
	}
}

// synthesize makes 32 samples for each time from the subbands.
func (c *channel) synthesize(in *samples, n int, out []float32) {
	if c.at+historyRows+n > len(c.history) {
		copy(c.history[:historyRows], c.history[c.at:])
		c.at = 0
	}
	history := c.history[c.at:]
	rows := history[historyRows:][:n]
	for t := 0; t < n; t += 8 {
		if n-t < 8 && n >= 8 {
			t = n - 8 // some of it again
		}
		cosines(in[t:min(n, t+8)], rows[t:min(n, t+8)])
	}
	for t := range n {
		fold((*[16][64]float32)(history[t:]), (*[32]float32)(out[32*t:]))
	}
	c.at += n
}

func cosinesRows(in [][32]float32, rows [][64]float32) {
	for t := range in {
		var y [32]float32
		cosinesGo(&in[t], &y)
		unfoldGo(&y, &rows[t])
	}
}
