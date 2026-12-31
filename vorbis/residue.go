package vorbis

import mathbits "math/bits"

// residue is how the fine structure of a spectrum is stored: in parts of the same size, each
// of which has a class that says which codebooks add up to its lines.
type residue struct {
	kind       int
	begin, end int
	size       int // of the parts
	classes    int
	class      *codebook
	books      [64][8]*codebook
	passes     int
}

func (x *residue) parse(r *bits, c *Config) error {
	bad := formatError("bad residue")
	x.kind = int(r.read(16))
	x.begin, x.end = int(r.read(24)), int(r.read(24))
	x.size = int(r.read(24)) + 1
	x.classes = int(r.read(6)) + 1
	class := int(r.read(8))
	if x.kind > 2 || x.begin > x.end || class >= len(c.codebooks) || c.codebooks[class].size == 0 {
		return bad
	}
	x.class = &c.codebooks[class]
	var used [64]uint32
	for i := range x.classes {
		used[i] = r.read(3)
		if r.flag() {
			used[i] |= r.read(5) << 3
		}
		x.passes = max(x.passes, mathbits.Len32(used[i]))
	}
	for i := range x.classes {
		for k := range 8 {
			if used[i]>>k&1 == 0 {
				continue
			}
			b := int(r.read(8))
			if b >= len(c.codebooks) || c.codebooks[b].values == nil {
				return bad
			}
			x.books[i][k] = &c.codebooks[b]
		}
	}
	return nil
}

// read adds to the spectra of several channels, which are long enough for the blocks. For kind 2
// there is one, with the lines of all channels in turns. It returns a line from which
// on nothing was added.
func (x *residue) read(r *bits, spectra [][]float32, classes []uint8) (end int) {
	n := len(spectra[0])
	begin, end := min(x.begin, n), min(x.end, n)
	parts := (end - begin) / x.size
	if parts == 0 {
		return 0
	}
	group := x.class.size
	stride := parts + group
	last := 0
	for pass := range max(x.passes, 1) {
		for at := 0; at < parts; {
			if pass == 0 {
				for c := range spectra {
					v, ok := x.class.number(r)
					if !ok {
						return last
					}
					for i := group - 1; i >= 0; i-- {
						if at+i < parts {
							classes[c*stride+at+i] = uint8(v % x.classes)
						}
						v /= x.classes
					}
				}
			}
			for i := 0; i < group && at < parts; i++ {
				for c, s := range spectra {
					b := x.books[classes[c*stride+at]][pass]
					if b == nil {
						continue
					}
					from := begin + at*x.size
					last = max(last, from+x.size)
					ok := false
					if x.kind == 0 {
						ok = b.addApart(r, s[from:from+x.size])
					} else {
						ok = b.add(r, s[from:from+x.size])
					}
					if !ok {
						return last
					}
				}
				at++
			}
		}
	}
	return last
}

// room returns how large classes must be for read.
func (x *residue) room(channels, n int) int {
	if x.kind == 2 {
		n *= channels
		channels = 1
	}
	return channels * (max(0, min(x.end, n)-x.begin)/x.size + x.class.size)
}
