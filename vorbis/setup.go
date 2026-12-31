package vorbis

import (
	"encoding/binary"
	"math"
	mathbits "math/bits"
	"slices"
)

const (
	group   = 2  // classes that share a code
	partial = 16 // values of a part of the residue
)

// layout has what the encoder needs for one size of blocks.
type layout struct {
	n      int
	floor  *lineFloor
	order  []int // the posts of the floor by frequency
	master *book // for the kinds of three posts
	height [4]*book
	limit  int   // lines that are used
	edges  []int // of the bands, one around each post but for the last
	ears   psychoacoustics
	window []float32
	phase  []float32 // how much the phase between channels matters, for each part of a pair
}

// tables is everything that does not change between blocks.
type tables struct {
	config  *Config
	layouts [2]layout
	lines   [2]*lineBooks // for pairs of channels and single ones, if there are any
	pairs   [][2]int      // channels of the stream that are encoded together
	singles []int
}

// lineBooks are the codebooks for spectra.
type lineBooks struct {
	classes *book     // for groups of classes
	class   []float32 // bits of a class
	stages  [][]*book // for each class
	at      int       // number of the first one
}

// trainedBooks has the lengths of all codes, which come from encoding music.
type trainedBooks struct {
	lines [2]trainedLines // for pairs and single channels
	posts [2]trainedPosts // for short and long blocks
}

type trainedLines struct {
	classes string
	stages  []string // those of all classes, one after another
}

type trainedPosts struct {
	master  string
	heights [3]string
}

func lengthsOf(s string) []uint8 {
	b := []uint8(s)
	for i := range b {
		b[i] -= 'a'
	}
	return b
}

const multiplier = 2 // of heights of the floor

var heightLimits = [4]int{0, 8, 32, 128}

func bark(f float64) float64 {
	return 13*math.Atan(0.00076*f) + 3.5*math.Atan(f*f/7500/7500)
}

// places returns where to put the posts between 0 and the last one.
func places(n int, rate float64, spacing float64, least int) (list []int) {
	hz := func(line int) float64 { return float64(line) * rate / 2 / float64(n) }
	last := 0
	for i := 1; i < n; i++ {
		if i-last >= least && (bark(hz(i))-bark(hz(last)) >= spacing || last > 0 && float64(i) >= (1+spacing/4)*float64(last)) {
			list = append(list, i)
			last = i
		}
	}
	if len(list) > 0 && n-last < least*2 {
		list = list[:len(list)-1]
	}
	return list
}

// divide puts the numbers from lo to hi in an order where each one is in the middle of what is left.
func divide(list []int, lo, hi int) []int {
	type span struct{ lo, hi int }
	queue := []span{{lo, hi}}
	for len(queue) > 0 {
		s := queue[0]
		queue = queue[1:]
		if s.lo >= s.hi {
			continue
		}
		m := (s.lo + s.hi) / 2
		list = append(list, m)
		queue = append(queue, span{s.lo, m}, span{m + 1, s.hi})
	}
	return list
}

// pairsOf returns which channels of a stream belong together, and those that are left.
func pairsOf(channels int) (pairs [][2]int, singles []int) {
	switch channels {
	case 2:
		return [][2]int{{0, 1}}, nil
	case 3:
		return [][2]int{{0, 2}}, []int{1}
	case 4:
		return [][2]int{{0, 1}, {2, 3}}, nil
	case 5:
		return [][2]int{{0, 2}, {3, 4}}, []int{1}
	case 6:
		return [][2]int{{0, 2}, {3, 4}}, []int{1, 5}
	case 7:
		return [][2]int{{0, 2}, {3, 4}}, []int{1, 5, 6}
	case 8:
		return [][2]int{{0, 2}, {3, 4}, {5, 6}}, []int{1, 7}
	}
	for i := range channels {
		singles = append(singles, i)
	}
	return nil, singles
}

// newTables makes the setup of a stream. Bandwidth is the highest frequency.
func newTables(channels, rate, bitrate int, bandwidth float64, comments []byte, trained *trainedBooks) *tables {
	t := &tables{}
	t.pairs, t.singles = pairsOf(channels)
	sizes := blockSizes(rate)

	id := append([]byte("\x01vorbis"), 0, 0, 0, 0, byte(channels))
	id = binary.LittleEndian.AppendUint32(id, uint32(rate))
	id = binary.LittleEndian.AppendUint32(id, 0)
	id = binary.LittleEndian.AppendUint32(id, uint32(bitrate))
	id = binary.LittleEndian.AppendUint32(id, 0)
	id = append(id, byte(mathbits.Len(uint(sizes[0]))|mathbits.Len(uint(sizes[1]))<<4), 1)

	// Codebooks.
	var books []*book
	add := func(b *book) *book { books = append(books, b); return b }
	for k := range t.lines {
		if k == 0 && len(t.pairs) == 0 || k == 1 && len(t.singles) == 0 {
			continue
		}
		b := &lineBooks{at: len(books)}
		t.lines[k] = b
		from := &trained.lines[k]
		b.classes = add(newBook(group, 0, 0, lengthsOf(from.classes)))
		n := len(classSpecs)
		b.class = make([]float32, n)
		p := make([]float64, n)
		for i, l := range b.classes.lengths {
			if l > 0 {
				p[i/n] += math.Exp2(-float64(l)) / 2
				p[i%n] += math.Exp2(-float64(l)) / 2
			}
		}
		at := 0
		for c, spec := range classSpecs {
			b.class[c] = float32(-math.Log2(max(p[c], 1e-4)))
			var list []*book
			for _, s := range spec {
				list = append(list, add(newBook(s.size, s.most, s.step, lengthsOf(from.stages[at]))))
				at++
			}
			b.stages = append(b.stages, list)
		}
	}
	var postBooks [2]int
	for k := range t.layouts {
		l := &t.layouts[k]
		postBooks[k] = len(books)
		l.master = add(newBook(1, 0, 0, lengthsOf(trained.posts[k].master)))
		for i, h := range trained.posts[k].heights {
			l.height[i+1] = add(newBook(1, 0, 0, lengthsOf(h)))
		}
	}

	w := &bitWriter{}
	w.write(uint32(len(books)-1), 8)
	for _, b := range books {
		b.write(w)
	}
	w.write(0, 6)
	w.write(0, 16)

	w.write(1, 6) // floors
	for k, n := range sizes {
		l := &t.layouts[k]
		l.n = n
		l.limit = min(n, (int(bandwidth*2*float64(n)/float64(rate))+15)&^15)
		var x []int
		for i, spacing := 0, postSpacing[k]; i < 50; i++ {
			if x = places(l.limit, bandwidth*2, spacing, postLeast[k]); len(x)%3 == 0 {
				break
			}
			spacing *= 0.99
		}
		x = x[:len(x)/3*3]
		w.write(1, 16)
		w.write(uint32(len(x)/3), 5)
		for range len(x) / 3 {
			w.write(0, 4)
		}
		w.write(2, 3)
		w.write(2, 2)
		w.write(uint32(postBooks[k]), 8)
		for i := range 4 {
			if i > 0 {
				i += postBooks[k] + 1
			}
			w.write(uint32(i), 8)
		}
		w.write(multiplier-1, 2)
		width := mathbits.Len(uint(n - 1))
		w.write(uint32(width), 4)
		for _, i := range divide(nil, 0, len(x)) {
			w.write(uint32(x[i]), width)
		}
	}

	var residues []int // the books of each one
	for k := range t.lines {
		if t.lines[k] != nil {
			residues = append(residues, k)
		}
	}
	w.write(uint32(2*len(residues)-1), 6)
	for size := range sizes {
		for _, k := range residues {
			b := t.lines[k]
			if k == 0 {
				w.write(2, 16)
			} else {
				w.write(1, 16)
			}
			w.write(0, 24)
			w.write(uint32(t.layouts[size].limit*(2-k)), 24)
			w.write(partial-1, 24)
			w.write(uint32(len(classSpecs)-1), 6)
			w.write(uint32(b.at), 8)
			for _, spec := range classSpecs {
				w.write(1<<len(spec)-1, 3)
				w.flag(false)
			}
			at := b.at + 1
			for _, spec := range classSpecs {
				for range spec {
					w.write(uint32(at), 8)
					at++
				}
			}
		}
	}

	w.write(1, 6) // mappings
	for size := range sizes {
		w.write(0, 16)
		parts := len(t.pairs)
		if len(t.singles) > 0 {
			parts++
		}
		w.flag(parts > 1)
		if parts > 1 {
			w.write(uint32(parts-1), 4)
		}
		w.flag(len(t.pairs) > 0)
		if len(t.pairs) > 0 {
			w.write(uint32(len(t.pairs)-1), 8)
			width := mathbits.Len(uint(channels - 1))
			for _, p := range t.pairs {
				w.write(uint32(p[0]), width)
				w.write(uint32(p[1]), width)
			}
		}
		w.write(0, 2)
		if parts > 1 {
			for c := range channels {
				part := slices.IndexFunc(t.pairs, func(p [2]int) bool { return p[0] == c || p[1] == c })
				if part < 0 {
					part = parts - 1
				}
				w.write(uint32(part), 4)
			}
		}
		for i := range parts {
			w.write(0, 8)
			w.write(uint32(size), 8)
			k := 0
			if i == len(t.pairs) && len(residues) > 1 {
				k = 1
			}
			w.write(uint32(size*len(residues)+k), 8)
		}
	}
	w.write(1, 6) // modes
	for size := range sizes {
		w.write(uint32(size), 1)
		w.write(0, 32)
		w.write(uint32(size), 8)
	}
	w.flag(true)
	setup := append([]byte("\x05vorbis"), w.bytes()...)
	c, err := NewConfig(id, comments, setup)
	if err != nil {
		panic(err)
	}
	t.config = c

	for k := range t.layouts {
		l := &t.layouts[k]
		l.floor = c.floors[k].(*lineFloor)
		for _, i := range l.floor.order {
			l.order = append(l.order, int(i))
		}
		l.edges = []int{0}
		x := l.floor.x
		for i := 1; i+1 < len(l.order); i++ {
			l.edges = append(l.edges, (x[l.order[i-1]]+x[l.order[i]]+1)/2)
		}
		// The last post is behind the lines that are used.
		l.edges = append(l.edges, l.limit)
		l.ears = newPsychoacoustics(l.edges, rate, l.n)
		l.window = bank(l.n).window
		for i := 0; i < l.limit; i += partial / 2 {
			f := (float64(i) + partial/4) * float64(rate) / 2 / float64(l.n)
			l.phase = append(l.phase, float32(min(1, 2500/f*2500/f)))
		}
	}
	return t
}

var (
	postSpacing = [2]float64{1.2, 0.9}
	postLeast   = [2]int{3, 5}
)

// blockSizes returns the lines of short and long blocks.
func blockSizes(rate int) [2]int {
	switch {
	case rate > 72000:
		return [2]int{256, 2048}
	case rate >= 26000:
		return [2]int{128, 1024}
	case rate >= 13000:
		return [2]int{64, 512}
	}
	return [2]int{32, 256}
}
