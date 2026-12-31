package dct

// Eight does eight transforms at once, which is faster for small sizes.
type Eight struct {
	p *Plan

	turns []float32 // eight copies of each cosine, each followed by those of the sine
}

// NewEight prepares transforms of a size, which must be twice a product of 2, 3 and 5.
func NewEight(size int) *Eight {
	p := New(size)
	for i := range p.passes {
		p.passes[i].stride *= 8
		p.passes[i].columns = nil
	}
	turns := make([]float32, 0, 2*len(p.cos))
	for i, c := range p.cos {
		turns = append(turns, c, p.sin[i])
	}
	return &Eight{p, widen(turns)}
}

// Transform does what Plan.Transform does. The slices have eight values, one of each transform,
// for every one there. Tmp needs twice the size of the others.
func (e *Eight) Transform(dst, src, tmp []float32) {
	n := 4 * e.p.size
	dst, src, tmp = dst[:2*n], src[:2*n], tmp[:4*n]
	ar, ai, br, bi := tmp[:n], tmp[n:2*n], tmp[2*n:3*n], tmp[3*n:]
	e.before(ar, ai, src, false)
	for i := range e.p.passes {
		e.p.passes[i].run(br, bi, ar, ai)
		ar, ai, br, bi = br, bi, ar, ai
	}
	e.after(dst, ar, ai)
}

func (p *Plan) beforeEightGo(re, im, src []float32, back bool) {
	n := len(p.cos)
	for i, c := range p.cos {
		s := p.sin[i]
		x, y := src[16*i:][:8], src[8*(2*n-1-2*i):][:8]
		if back {
			x, y = y, x
		}
		re, im := re[8*i:][:8], im[8*i:][:8]
		for j, a := range x {
			b := y[j]
			re[j] = float32(a*c) + float32(b*s)
			im[j] = float32(b*c) - float32(a*s)
		}
	}
}

func (p *Plan) afterEightGo(dst, re, im []float32) {
	n := len(p.cos)
	for i, c := range p.cos {
		s := p.sin[i]
		x, y := dst[16*i:][:8], dst[8*(2*n-1-2*i):][:8]
		re, im := re[8*i:][:8], im[8*i:][:8]
		for j, a := range re {
			b := im[j]
			x[j] = float32(a*c) + float32(b*s)
			y[j] = float32(a*s) - float32(b*c)
		}
	}
}

func columnsGo(dst, src []float32, stride int) {
	for j := range 8 {
		x := src[stride*j:][:len(dst)/8]
		for i, v := range x {
			dst[8*i+j] = v
		}
	}
}

func rowsGo(dst, src []float32, stride int) {
	for j := range 8 {
		x := dst[stride*j:][:len(src)/8]
		for i := range x {
			x[i] = src[8*i+j]
		}
	}
}

// TransformSine sets dst[k] to (-1)^k times the sum of all src[n]·sin(π/size·(n+½)·(k+½)).
func (e *Eight) TransformSine(dst, src, tmp []float32) {
	// It is the cosine transform of the values backward.
	n := 4 * e.p.size
	dst, src, tmp = dst[:2*n], src[:2*n], tmp[:4*n]
	ar, ai, br, bi := tmp[:n], tmp[n:2*n], tmp[2*n:3*n], tmp[3*n:]
	e.before(ar, ai, src, true)
	for i := range e.p.passes {
		e.p.passes[i].run(br, bi, ar, ai)
		ar, ai, br, bi = br, bi, ar, ai
	}
	e.after(dst, ar, ai)
}
