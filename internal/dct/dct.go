// Package dct has the cosine transform that the lossy codecs are built on.
package dct

import (
	"fmt"
	"math"
)

//go:generate go run ./gen

// Plan holds the constants of a transform. It can be used by several goroutines.
type Plan struct {
	size   int
	cos    []float32 // for the turns before and after the Fourier transform
	sin    []float32
	passes []pass
}

// pass is one step of the Fourier transform: groups·stride butterflies.
type pass struct {
	radix, groups, stride int

	roots   []float32 // for each group, those of the outputs behind the first one
	columns []float32 // the same for the first pass, with those of a kind together
	wide    []float32 // the same with eight copies of each, for the other passes
}

// New prepares transforms of a size, which must be twice a product of 2, 3 and 5.
func New(size int) *Plan {
	n := size / 2
	p := &Plan{size: size, cos: make([]float32, n), sin: make([]float32, n)}
	for i := range n {
		s, c := math.Sincos(math.Pi * float64(8*i+1) / float64(8*size))
		p.cos[i], p.sin[i] = float32(c), float32(s)
	}
	left, stride := n, 1
	for left > 1 {
		radix := 0
		for _, r := range []int{8, 4, 5, 3, 2} {
			if left%r == 0 {
				radix = r
				break
			}
		}
		if radix == 0 || size%2 != 0 {
			panic(fmt.Sprintf("dct: no transform of size %d", size))
		}
		t := pass{radix: radix, groups: left / radix, stride: stride}
		for g := range t.groups {
			for k := 1; k < radix; k++ {
				s, c := math.Sincos(-2 * math.Pi * float64(g*k) / float64(left))
				t.roots = append(t.roots, float32(c), float32(s))
			}
		}
		t.wide = widen(t.roots)
		if stride == 1 {
			for i := range 2 * (radix - 1) {
				for g := range t.groups {
					t.columns = append(t.columns, t.roots[g*2*(radix-1)+i])
				}
			}
		}
		p.passes = append(p.passes, t)
		left, stride = t.groups, stride*radix
	}
	return p
}

// widen repeats each value eight times. Vectors are loaded faster than they are made of one value.
func widen(x []float32) []float32 {
	y := make([]float32, 8*len(x))
	for i := range y {
		y[i] = x[i/8]
	}
	return y
}

// Size returns the number of values that the transform takes and gives.
func (p *Plan) Size() int { return p.size }

// Transform sets dst[k] to the sum of all src[n]·cos(π/size·(n+½)·(k+½)), the
// cosine transform of type IV. It is its own inverse but for a factor of size/2.
// Tmp needs twice the size. None of the slices may overlap.
func (p *Plan) Transform(dst, src, tmp []float32) {
	n := p.size / 2
	dst, src, tmp = dst[:2*n], src[:2*n], tmp[:4*n]
	// The values swap between two places with each pass.
	ar, ai, br, bi := tmp[:n], tmp[n:2*n], tmp[2*n:3*n], tmp[3*n:]
	p.before(ar, ai, src)
	for i := range p.passes {
		p.passes[i].run(br, bi, ar, ai)
		ar, ai, br, bi = br, bi, ar, ai
	}
	p.after(dst, ar, ai)
}

// Fourier returns the Fourier transform of size/2 complex numbers, in a part of tmp, which
// needs twice the size.
func (p *Plan) Fourier(re, im, tmp []float32) (outRe, outIm []float32) {
	n := p.size / 2
	tmp = tmp[:4*n]
	ar, ai, br, bi := tmp[:n], tmp[n:2*n], tmp[2*n:3*n], tmp[3*n:]
	copy(ar, re[:n])
	copy(ai, im[:n])
	for i := range p.passes {
		p.passes[i].run(br, bi, ar, ai)
		ar, ai, br, bi = br, bi, ar, ai
	}
	return ar, ai
}

func (t *pass) runGo(dr, di, sr, si []float32) {
	switch t.radix {
	case 2:
		pass2Go(dr, di, sr, si, t)
	case 3:
		pass3Go(dr, di, sr, si, t)
	case 4:
		pass4Go(dr, di, sr, si, t)
	case 5:
		pass5Go(dr, di, sr, si, t)
	case 8:
		pass8Go(dr, di, sr, si, t)
	}
}

func (p *Plan) beforeGo(re, im, src []float32, from int) {
	n := len(re)
	for i := from; i < n; i++ {
		a, b, c, s := src[2*i], src[2*n-1-2*i], p.cos[i], p.sin[i]
		re[i] = float32(a*c) + float32(b*s)
		im[i] = float32(b*c) - float32(a*s)
	}
}

func (p *Plan) afterGo(dst, re, im []float32, from int) {
	n := len(re)
	for i := from; i < n; i++ {
		a, b, c, s := re[i], im[i], p.cos[i], p.sin[i]
		dst[2*i] = float32(a*c) + float32(b*s)
		dst[2*n-1-2*i] = float32(a*s) - float32(b*c)
	}
}
