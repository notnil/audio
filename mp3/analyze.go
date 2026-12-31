package mp3

import "math"

// The filters of the encoder are those of the decoder backwards, so that both together give
// the samples again. Granule g has the frequencies of the samples of the subbands at the 36
// times from 18*g on, and each time needs the 512 samples from 32 times its number on.

// split makes the samples of the subbands for 8 times from x, which has 7*32+512 samples.
func splitGo(x []float32, out *[8][32]float32) {
	for t := range out {
		x := x[32*t:][:512]
		var y [32]float32
		gather(x, &y)
		cosines3(&y)
		out[t] = y
	}
}

// gather applies the window and lays its parts over each other.
func gather(x []float32, y *[32]float32) {
	x = x[:512]
	var v [64]float32
	for j := range 32 {
		var a, b float32
		for i := 0; i < 16; i += 2 {
			a += float32(x[32*i+j] * synthesisWindow[i][j])
			b += float32(x[32*i+32+j] * synthesisWindow[i+1][j])
		}
		v[j], v[32+j] = a, b
	}
	y[0] = -v[48]
	for k := 1; k < 16; k++ {
		y[k] = -(v[48-k] + v[48+k])
	}
	for k := 16; k < 32; k++ {
		y[k] = v[k-16] - v[48-k]
	}
}

// secants are 1/(2 cos(π/n (i+1/2))) for n = 4, 8, 16 and 32, from n/4 on for each.
var secants = func() (t [32]float32) {
	for n := 2; n <= 32; n *= 2 {
		for i := range n / 2 {
			t[n/2+i] = float32(0.5 / math.Cos(math.Pi/float64(n)*(float64(i)+0.5)))
		}
	}
	return t
}()

// cosines3 sets x to its sums with cosines: x[i] = Σ x[k] cos(π/32 k (i+1/2)).
func cosines3(x *[32]float32) {
	// A transform of n numbers is one of the even ones and one of the sums of neighbors
	// among the odd ones. So first come all sums, then the smallest transforms.
	var y [32]float32
	a, b := x, &y
	for n := 32; n > 1; n /= 2 {
		for from := 0; from < 32; from += n {
			var last float32
			for i := range n / 2 {
				v := a[from+2*i+1]
				b[from+i], b[from+n/2+i] = a[from+2*i], v+last
				last = v
			}
		}
		a, b = b, a
	}
	for n := 2; n <= 32; n *= 2 {
		for from := 0; from < 32; from += n {
			for i := range n / 2 {
				e, o := a[from+i], float32(a[from+n/2+i]*secants[n/2+i])
				b[from+i], b[from+n-1-i] = e+o, e-o
			}
		}
		a, b = b, a
	}
	// Ten steps are an even number, so the result is in x.
}

// turn changes the sign of every second sample of every second subband, as the filter bank
// has these frequencies backwards. The first time is even.
func turn(rows [][32]float32) {
	for t := 1; t < len(rows); t += 2 {
		for i := 1; i < 32; i += 2 {
			rows[t][i] = -rows[t][i]
		}
	}
}

var (
	longWindows  [4][36]float32 // for each kind of block, the first and the last 9 turned around
	shortCosines [6][12]float32
)

func init() {
	const scale = 1. / 9 / 32
	window := func(kind, i int) float64 {
		long, short := math.Sin(math.Pi/36*(float64(i)+0.5)), 0.
		switch {
		case kind == blockStart && i >= 18:
			switch {
			case i < 24:
				return 1
			case i < 30:
				short = math.Sin(math.Pi / 12 * (float64(i-18) + 0.5))
			}
			return short
		case kind == blockStop && i < 18:
			switch {
			case i >= 12:
				return 1
			case i >= 6:
				short = math.Sin(math.Pi / 12 * (float64(i-6) + 0.5))
			}
			return short
		}
		return long
	}
	for kind := range longWindows {
		for i := range 36 {
			// The transform below changes all signs, and so does this.
			w := float32(-scale * window(kind, i))
			if i >= 9 {
				w = -w
			}
			longWindows[kind][i] = w
		}
	}
	for k := range shortCosines {
		for i := range 12 {
			shortCosines[k][i] = float32(3 * scale * math.Sin(math.Pi/12*(float64(i)+0.5)) * math.Cos(math.Pi/24*float64((2*i+7)*(2*k+1))))
		}
	}
}

// frequencies makes the spectrum of a granule from the samples of the subbands at 36 times.
// Short blocks are in the order that the decoder has them in after reorder.
func frequencies(x *[lines]float32, rows *[36][32]float32, block int) {
	if block == blockShort {
		for at := 0; at < 32; at++ {
			for k := range 6 {
				for w := range 3 {
					var sum float32
					for i := range 12 {
						sum += float32(rows[6+6*w+i][at] * shortCosines[k][i])
					}
					x[18*at+3*k+w] = sum
				}
			}
		}
		return
	}
	for at := 0; at < 32; at += 8 {
		longSpectrum(x[18*at:][:18*8], rows, at, &longWindows[block])
	}
	for k := 1; k < 32; k++ {
		a, b := (*[8]float32)(x[18*k-8:]), (*[8]float32)(x[18*k:])
		for i, w := range &aliases {
			d, u := a[7-i], b[i]
			b[i] = float32(u*w[0]) + float32(d*w[1])
			a[7-i] = float32(d*w[0]) - float32(u*w[1])
		}
	}
}

// longSpectrumGo transforms 8 subbands. The 36 samples are folded to 18, and what is left is a
// transform that is its own inverse, so it is done as in longGo.
func longSpectrumGo(x []float32, rows *[36][32]float32, at int, window *[36]float32) {
	for lane := range 8 {
		var z [18]float32
		for i := range 9 {
			z[i] = float32(rows[26-i][at+lane]*window[26-i]) + float32(rows[27+i][at+lane]*window[27+i])
			z[9+i] = float32(rows[i][at+lane]*window[i]) + float32(rows[17-i][at+lane]*window[17-i])
		}
		var c, s [9]float32
		c[0], s[0] = -z[0], z[17]
		for i := range 4 {
			a, b, d, e := z[4*i+1], z[4*i+2], z[4*i+3], z[4*i+4]
			s[8-2*i] = a - b
			c[1+2*i] = a + b
			s[7-2*i] = e - d
			c[2+2*i] = -(d + e)
		}
		thirds(&c)
		thirds(&s)
		for i := range 9 {
			c, s := c[i], s[i]
			if i&1 != 0 {
				s = -s
			}
			t := &turns36[i]
			x[18*lane+9+i] = float32(c*t[1]) + float32(s*t[0])
			x[18*lane+8-i] = float32(c*t[0]) - float32(s*t[1])
		}
	}
}
