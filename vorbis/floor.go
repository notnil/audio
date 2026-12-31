package vorbis

import (
	"math"
	mathbits "math/bits"
	"slices"
)

// floor is a way to store the coarse shape of a spectrum.
type floor interface {
	// read reads a shape. It returns false if the channel is silent.
	read(r *bits, s *shape) bool
	// apply multiplies a spectrum with the shape, up to line used. Behind it all is zero.
	apply(x []float32, s *shape, used int)
}

// shape is what a floor stores for a channel.
type shape struct {
	y       [maxPosts]int32 // heights, or -1 for posts that are not used
	volume  float64
	cosines []float64
}

const maxPosts = 65

// lineFloor is floor 1: straight lines between posts, in decibels.
type lineFloor struct {
	parts      []uint8 // the class of each
	classes    [16]floorClass
	multiplier int
	x          []int
	order      []uint8  // of the posts by x
	near       [][2]int // the closest posts before each one that are left and right of it
	books      []codebook
}

type floorClass struct {
	size, bits, master int
	books              [8]int // or -1
}

func (c *Config) parseLines(r *bits) (floor, error) {
	bad := formatError("bad floor")
	f := &lineFloor{books: c.codebooks, parts: make([]uint8, r.read(5))}
	classes := 0
	for i := range f.parts {
		f.parts[i] = uint8(r.read(4))
		classes = max(classes, int(f.parts[i])+1)
	}
	for i := range classes {
		k := &f.classes[i]
		k.size, k.bits = int(r.read(3))+1, int(r.read(2))
		if k.bits > 0 {
			k.master = int(r.read(8))
		}
		if k.master >= len(c.codebooks) {
			return nil, bad
		}
		for j := range 1 << k.bits {
			k.books[j] = int(r.read(8)) - 1
			if k.books[j] >= len(c.codebooks) {
				return nil, bad
			}
		}
	}
	f.multiplier = int(r.read(2)) + 1
	width := int(r.read(4))
	f.x = append(f.x, 0, 1<<width)
	for _, p := range f.parts {
		for range f.classes[p].size {
			f.x = append(f.x, int(r.read(width)))
		}
	}
	if len(f.x) > maxPosts {
		return nil, bad
	}
	for i := range f.x {
		f.order = append(f.order, uint8(i))
	}
	slices.SortFunc(f.order, func(a, b uint8) int { return f.x[a] - f.x[b] })
	for i, k := range f.order[1:] {
		if f.x[k] == f.x[f.order[i]] {
			return nil, bad
		}
	}
	f.near = neighbors(f.x)
	return f, nil
}

func neighbors(x []int) [][2]int {
	near := make([][2]int, len(x))
	for i := 2; i < len(x); i++ {
		lo, hi := 0, 1
		for j := range i {
			if x[j] < x[i] && x[j] > x[lo] {
				lo = j
			}
			if x[j] > x[i] && x[j] < x[hi] {
				hi = j
			}
		}
		near[i] = [2]int{lo, hi}
	}
	return near
}

// ranges is how many heights there are, for each multiplier.
var ranges = [5]int{0, 256, 128, 86, 64}

func (f *lineFloor) read(r *bits, s *shape) bool {
	if !r.flag() || r.over() {
		return false
	}
	most := ranges[f.multiplier]
	width := mathbits.Len(uint(most - 1))
	s.y[0], s.y[1] = int32(r.read(width)), int32(r.read(width))
	i := 2
	for _, p := range f.parts {
		k := &f.classes[p]
		choice := 0
		if k.bits > 0 {
			var ok bool
			if choice, ok = f.books[k.master].number(r); !ok {
				return false
			}
		}
		for range k.size {
			b := k.books[choice&(1<<k.bits-1)]
			choice >>= k.bits
			v := 0
			if b >= 0 {
				var ok bool
				if v, ok = f.books[b].number(r); !ok {
					return false
				}
			}
			s.y[i] = int32(v)
			i++
		}
	}
	if r.over() {
		return false
	}

	f.resolve(s)
	return true
}

// resolve turns differences to a line between neighbors into heights.
func (f *lineFloor) resolve(s *shape) {
	most := ranges[f.multiplier]
	var used [maxPosts]bool
	used[0], used[1] = true, true
	y := s.y[:len(f.x)]
	for i := 2; i < len(y); i++ {
		lo, hi := f.near[i][0], f.near[i][1]
		guess := between(f.x[lo], f.x[hi], int(y[lo]), int(y[hi]), f.x[i])
		v := int(y[i])
		if v == 0 {
			y[i] = int32(guess)
			continue
		}
		used[lo], used[hi], used[i] = true, true, true
		up, down := most-guess, guess
		switch room := 2 * min(up, down); {
		case v >= room && up > down:
			v = v - down + guess
		case v >= room:
			v = guess - v + up - 1
		case v&1 != 0:
			v = guess - (v+1)/2
		default:
			v = guess + v/2
		}
		y[i] = int32(v & 0x7fff)
	}
	for i := range y {
		if !used[i] {
			y[i] = -1
		}
	}
}

// between returns the height at x of a line.
func between(x0, x1, y0, y1, x int) int {
	d := (y1 - y0) * (x - x0) / (x1 - x0) // rounds towards zero, as it should
	return y0 + d
}

func (f *lineFloor) apply(x []float32, s *shape, used int) {
	x = x[:min(used, len(x))]
	x0, y0 := 0, min(int(s.y[0])*f.multiplier, 255)
	for _, i := range f.order[1:] {
		if x0 >= len(x) {
			return
		}
		y := int(s.y[i])
		if y < 0 {
			continue
		}
		x1, y1 := f.x[i], min(y*f.multiplier, 255)
		line(x, x0, x1, y0, y1)
		x0, y0 = x1, y1
	}
	for i := x0; i < len(x); i++ {
		x[i] *= decibels[y0]
	}
}

// line multiplies a part of x with the gains of a line.
func line(x []float32, x0, x1, y0, y1 int) {
	width, height := x1-x0, y1-y0
	base, sign := height/width, 1
	if height < 0 {
		sign = -1
		height = -height
	}
	height -= base * sign * width
	x = x[x0:min(x1, len(x))]
	if height == 0 && base == 0 {
		g := decibels[y0&255]
		for i := range x {
			x[i] *= g
		}
		return
	}
	y, e := y0, 0
	for i := range x {
		x[i] *= decibels[y&255]
		y += base
		if e += height; e >= width {
			e -= width
			y += sign
		}
	}
}

// spectralFloor is floor 0: the response of a filter, as line spectral pairs.
type spectralFloor struct {
	rate, size     int
	width, volume  int
	order          int
	books          []*codebook
	places         [2][]int32 // for both sizes of blocks, on the scale of Bark
	lengths        [2]int
	cosineOfPlaces []float64
}

func (c *Config) parseSpectral(r *bits) (floor, error) {
	bad := formatError("bad floor")
	f := &spectralFloor{order: int(r.read(8)), rate: int(r.read(16)), size: int(r.read(16)), width: int(r.read(6)), volume: int(r.read(8))}
	n := int(r.read(4)) + 1
	if f.order < 1 || f.rate < 1 || f.size < 1 || f.width > 32 {
		return nil, bad
	}
	for range n {
		i := int(r.read(8))
		if i >= len(c.codebooks) || c.codebooks[i].values == nil {
			return nil, bad
		}
		f.books = append(f.books, &c.codebooks[i])
	}
	bark := func(v float64) float64 {
		return 13.1*math.Atan(0.00074*v) + 2.24*math.Atan(v*v*1.85e-8) + 1e-4*v
	}
	f.lengths = c.sizes
	for k, n := range c.sizes {
		f.places[k] = make([]int32, n)
		for i := range f.places[k] {
			v := bark(float64(f.rate)/2/float64(n)*float64(i)) * float64(f.size) / bark(float64(f.rate)/2)
			f.places[k][i] = int32(min(int(v), f.size-1))
		}
	}
	f.cosineOfPlaces = make([]float64, f.size)
	for i := range f.cosineOfPlaces {
		f.cosineOfPlaces[i] = 2 * math.Cos(math.Pi/float64(f.size)*float64(i))
	}
	return f, nil
}

func (f *spectralFloor) read(r *bits, s *shape) bool {
	volume := r.read(f.width)
	if volume == 0 {
		return false
	}
	i := int(r.read(mathbits.Len(uint(len(f.books)))))
	if i >= len(f.books) || r.over() {
		return false
	}
	s.volume = float64(volume) / float64(uint64(1)<<f.width-1) * float64(f.volume)
	s.cosines = s.cosines[:0]
	b := f.books[i]
	last := float32(0)
	for len(s.cosines) < f.order {
		e, ok := b.number(r)
		if !ok {
			return false
		}
		sum := last
		for _, v := range b.values[e*b.size:][:b.size] {
			sum = v + last
			s.cosines = append(s.cosines, 2*math.Cos(float64(sum)))
		}
		last = sum
	}
	s.cosines = s.cosines[:f.order]
	return true
}

func (f *spectralFloor) apply(x []float32, s *shape, used int) {
	k := 0
	if len(x) != f.lengths[0] {
		k = 1
	}
	places := f.places[k]
	x = x[:min(used, len(x))]
	for i := 0; i < len(x); {
		at := places[i]
		w := f.cosineOfPlaces[at]
		p, q := 0.5, 0.5
		j := 1
		for ; j < len(s.cosines); j += 2 {
			q *= w - s.cosines[j-1]
			p *= w - s.cosines[j]
		}
		if j == len(s.cosines) {
			q *= w - s.cosines[j-1]
			p *= p * (4 - w*w)
			q *= q
		} else {
			p *= p * (2 - w)
			q *= q * (2 + w)
		}
		g := float32(math.Exp(0.11512925 * (s.volume/math.Sqrt(p+q) - float64(f.volume))))
		for ; i < len(x) && places[i] == at; i++ {
			x[i] *= g
		}
	}
}
