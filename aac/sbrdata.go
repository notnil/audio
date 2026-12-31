package aac

import (
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/notnil/audio"
)

// Limits of spectral band replication (SBR).
const (
	maxEnvelopes = 5
	maxReplica   = 48 // subbands that are made up
	maxNoise     = 5  // bands of the noise floor
	maxPatches   = 6
)

// sbrHeader tells how the high frequencies are divided.
type sbrHeader struct {
	coarse bool // steps of 3 dB instead of 1.5
	frequencies
	limiterBands, limiterGains int
	interpolate, smooth        bool
}

// frequencies has what the bands depend on.
type frequencies struct {
	start, stop, crossover, scale int
	alter                         bool
	noise                         int
}

// sbrBands has the borders of all bands, in subbands of the filterbank.
type sbrBands struct {
	master  []int
	fine    []int // the bands of envelopes with a high resolution
	rough   []int // and a low one
	noise   []int
	first   int // subband that is made up
	count   int // of those that are
	patches []patch
	from    [64]int // the subband that each one is made of
	noiseOf [64]int // the band of the noise floor
	fineOf  [64]int
	roughOf [64]int
}

type patch struct{ from, count int }

// sbrChannel is what a frame says about a channel.
type sbrChannel struct {
	class     int
	envelopes int
	borders   [maxEnvelopes + 1]int
	fine      [maxEnvelopes]bool // resolution
	pointer   int
	noises    int
	middle    int // the envelope where the second noise floor starts
	coarse    bool

	timeCoded      [maxEnvelopes]bool // with differences to the envelope before
	noiseTimeCoded [2]bool
	filter         [maxNoise]int // modes of the inverse filter

	// The first ones are from the end of the frame before.
	energies   [maxEnvelopes + 1][maxReplica]int16
	lastFine   bool
	lastCoarse bool
	noise      [3][maxNoise]int16
	sines      [maxReplica]bool
	lastFilter [maxNoise]int
}

const (
	fixFix = iota
	fixVar
	varFix
	varVar
)

var errSBR = formatError("damaged data for high frequencies")

var sbrBooks struct {
	sync.Once

	envelope [2][2][2]lookup // coarse, balance, over time
	noise    [2]lookup       // over time, balance

	level, likeness   [2]lookup // over time
	levelFine         [2]lookup
	phase, totalPhase [2]lookup
	window            [640]float32 // of the synthesis
	windowOut         [320]float32 // the same at half the rate
	windowIn          [320]float32
	noiseWave         [2][512 + maxReplica]float32
}

func signedLookup(codes []uint32, first int) lookup {
	var symbols []symbol
	for i, c := range codes {
		symbols = append(symbols, symbol{c >> 5, c & 31, uint32(first + i + 64)})
	}
	return newLookup(symbols)
}

func initSBR() {
	centered := func(codes []uint32) lookup { return signedLookup(codes, -(len(codes) / 2)) }
	b := &sbrBooks
	b.envelope = [2][2][2]lookup{
		{{centered(envelopeBandFineCodes), centered(envelopeTimeFineCodes)}, {centered(balanceBandFineCodes), centered(balanceTimeFineCodes)}},
		{{centered(envelopeBandCodes), centered(envelopeTimeCodes)}, {centered(balanceBandCodes), centered(balanceTimeCodes)}},
	}
	b.noise = [2]lookup{centered(noiseTimeCodes), centered(noiseBalanceCodes)}
	b.level = [2]lookup{centered(levelBandCodes), centered(levelTimeCodes)}
	b.levelFine = [2]lookup{centered(levelBandFineCodes), centered(levelTimeFineCodes)}
	b.likeness = [2]lookup{centered(likenessBandCodes), centered(likenessTimeCodes)}
	b.phase = [2]lookup{signedLookup(phaseBandCodes, 0), signedLookup(phaseTimeCodes, 0)}
	b.totalPhase = [2]lookup{signedLookup(totalBandCodes, 0), signedLookup(totalTimeCodes, 0)}
	sign := func(i int) float32 { return [5]float32{1, -1, 1, -1, 1}[i/128] }
	for i := range b.window {
		if i <= 320 {
			b.window[i] = bankWindow[i]
		} else {
			b.window[i] = sign(i) * sign(640-i) * bankWindow[640-i]
		}
	}
	for i := range 64 {
		for j := range 5 {
			b.windowIn[64*(4-j)+i] = b.window[2*(63-i+64*j)]
		}
	}
	for i := range b.noiseWave[0] {
		b.noiseWave[0][i], b.noiseWave[1][i] = noiseValues[i&511][0], noiseValues[i&511][1]
	}
	for i := range b.windowOut {
		b.windowOut[i] = b.window[2*i] / 64
	}
	for i := range b.window {
		b.window[i] /= 64
	}
}

// signed reads a value with a code.
func (b *bits) signed(t lookup) int {
	e := t.find(b.peek())
	b.pos += int(e & 31)
	return int(e>>5) - 64
}

func (b *bits) flag() bool { return b.read(1) != 0 }

// rounded is the way the standard rounds.
func rounded(v float64) int { return int(math.Floor(v + 0.5)) }

// newBands derives the bands from the header, for the sample rate of the output.
func newBands(f frequencies, rate int) (*sbrBands, error) {
	b := new(sbrBands)
	low, high, offsets, widest := 3000., 6000., 0, 48
	switch {
	case rate >= 64000:
		low, high = 5000, 10000
	case rate >= 32000:
		low, high = 4000, 8000
	}
	switch {
	case rate >= 48000:
		widest = 32
	case rate > 32000:
		widest = 35
	}
	switch {
	case rate > 64000:
		offsets = 5
	case rate >= 44100:
		offsets = 4
	case rate >= 32000:
		offsets = 3
	case rate >= 24000:
		offsets = 2
	case rate >= 22050:
		offsets = 1
	case rate < 16000:
		return nil, fmt.Errorf("aac: %w: high frequencies for %d Hz", audio.ErrUnsupported, rate)
	}
	start := rounded(low*128/float64(rate)) + startOffsets[offsets][f.start]
	stop := 0
	switch f.stop {
	case 14:
		stop = 2 * start
	case 15:
		stop = 3 * start
	default:
		least := rounded(high * 128 / float64(rate))
		steps := divided(least, 64, 13)
		slices.Sort(steps)
		stop = least
		for _, s := range steps[:f.stop] {
			stop += s
		}
	}
	stop = min(stop, 64)
	if start < 1 || stop <= start || stop-start > widest {
		return nil, errSBR
	}

	if f.scale == 0 {
		b.master = evenBands(start, stop, f.alter)
	} else {
		b.master = octaveBands(start, stop, 14-2*f.scale, f.alter)
	}
	if b.master == nil || f.crossover >= len(b.master)-1 {
		return nil, errSBR
	}

	b.fine = b.master[f.crossover:]
	n := len(b.fine) - 1
	b.first, b.count = b.fine[0], b.fine[n]-b.fine[0]
	if b.first > 32 || b.count > maxReplica {
		return nil, errSBR
	}
	b.rough = []int{b.fine[0]}
	for i := 2 - n&1; i <= n; i += 2 {
		b.rough = append(b.rough, b.fine[i])
	}
	noise := 1
	if f.noise > 0 {
		noise = max(1, rounded(float64(f.noise)*math.Log2(float64(stop)/float64(b.first))))
	}
	if noise > maxNoise {
		return nil, errSBR
	}
	b.noise = []int{b.first}
	for at, left := 0, noise; left > 0; left-- {
		at += (len(b.rough) - 1 - at) / left
		b.noise = append(b.noise, b.rough[at])
	}
	fill := func(of *[64]int, borders []int) {
		for i := range len(borders) - 1 {
			for k := borders[i]; k < borders[i+1]; k++ {
				of[k] = i
			}
		}
	}
	fill(&b.fineOf, b.fine)
	fill(&b.roughOf, b.rough)
	fill(&b.noiseOf, b.noise)
	return b, b.patch(start, rate)
}

// startOffsets are for sample rates of 16, 22.05, 24, 32, 44.1 to 64 kHz and higher ones.
var startOffsets = [6][16]int{
	{-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7},
	{-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13},
	{-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16},
	{-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16},
	{-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20},
	{-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24},
}

// divided returns the widths of n bands from a to b, each one of which is wider by the same factor.
func divided(a, b, n int) []int {
	var w []int
	last := a
	for i := 1; i <= n; i++ {
		next := rounded(float64(a) * math.Pow(float64(b)/float64(a), float64(i)/float64(n)))
		w = append(w, next-last)
		last = next
	}
	return w
}

// evenBands divides the subbands into bands of one or two.
func evenBands(from, to int, wide bool) []int {
	width, n := 1, 2*((to-from)/2)
	if wide {
		width, n = 2, 2*((to-from+2)/4)
	}
	if n == 0 {
		return nil
	}
	w := slices.Repeat([]int{width}, n)
	left := to - from - n*width
	for i := 0; left < 0; i++ { // too many
		w[i]--
		left++
	}
	for i := n - 1; left > 0; i-- {
		w[i]++
		left--
	}
	return accumulated([]int{from}, w)
}

// accumulated appends the borders of bands to the first one. It returns nil if one is empty.
func accumulated(b, widths []int) []int {
	for _, w := range widths {
		if w <= 0 {
			return nil
		}
		b = append(b, b[len(b)-1]+w)
	}
	return b
}

// octaveBands divides the subbands into some bands for each octave.
func octaveBands(from, to, each int, warped bool) []int {
	middle := to
	if float64(to)/float64(from) > 2.2449 {
		middle = 2 * from
	}
	count := func(a, b int, warp float64) int {
		return 2 * rounded(float64(each)*math.Log2(float64(b)/float64(a))/(2*warp))
	}
	n := count(from, middle, 1)
	if n <= 0 {
		return nil
	}
	low := divided(from, middle, n)
	slices.Sort(low)
	b := accumulated([]int{from}, low)
	if middle == to || b == nil {
		return b
	}
	warp := 1.
	if warped {
		warp = 1.3
	}
	if n = count(middle, to, warp); n <= 0 {
		return nil
	}
	high := divided(middle, to, n)
	slices.Sort(high)
	if most := low[len(low)-1]; high[0] < most {
		change := min(most-high[0], (high[n-1]-high[0])/2)
		high[0] += change
		high[n-1] -= change
		slices.Sort(high)
	}
	return accumulated(b, high)
}

// patch chooses which low subbands the high ones are made of, and the bands of the limiter.
func (b *sbrBands) patch(start, rate int) error {
	end := b.first + b.count
	k := len(b.master) - 1
	if goal := rounded(2.048e6 / float64(rate)); goal < end {
		k = 0
		for b.master[k] < goal {
			k++
		}
	}
	top, at := start, b.first
	for tries := 0; ; tries++ {
		if tries > 2*maxPatches {
			return errSBR
		}
		var sb, odd int
		for j := k; ; j-- {
			if j < 0 {
				return errSBR
			}
			sb = b.master[j]
			odd = (sb - 2 + start) & 1
			if sb <= start-1+top-odd {
				break
			}
		}
		if n := sb - at; n > 0 {
			p := patch{start - odd - n, n}
			if p.from < 0 || len(b.patches) == maxPatches {
				return errSBR
			}
			b.patches = append(b.patches, p)
			at, top = sb, sb
		} else {
			top = b.first
		}
		if b.master[k]-sb < 3 {
			k = len(b.master) - 1
		}
		if sb == end {
			break
		}
	}
	if n := len(b.patches); n > 1 && b.patches[n-1].count < 3 {
		b.patches = b.patches[:n-1]
	}
	k = b.first
	for i := range b.from {
		b.from[i] = -1
	}
	for _, p := range b.patches {
		for i := range p.count {
			b.from[k] = p.from + i
			k++
		}
	}
	return nil
}

// limits returns the bands of the limiter.
func (b *sbrBands) limits(kind int) []int {
	if kind == 0 {
		return []int{b.first, b.first + b.count}
	}
	each := [4]float64{0, 1.2, 2, 3}[kind]
	borders := []int{b.first}
	for _, p := range b.patches {
		borders = append(borders, borders[len(borders)-1]+p.count)
	}
	borders[len(borders)-1] = b.first + b.count // even if the patches do not get there
	l := append(slices.Clone(b.rough), borders[1:len(borders)-1]...)
	slices.Sort(l)
	for i := 1; i < len(l); {
		switch {
		case math.Log2(float64(l[i])/float64(l[i-1]))*each >= 0.49:
			i++
		case l[i] == l[i-1] || !slices.Contains(borders, l[i]):
			l = slices.Delete(l, i, i+1)
		case !slices.Contains(borders, l[i-1]):
			l = slices.Delete(l, i-1, i)
		default:
			i++
		}
	}
	return l
}

// readHeader reads what changes rarely.
func (b *bits) sbrHeader() (h sbrHeader) {
	h.coarse = b.flag()
	h.start, h.stop, h.crossover = int(b.read(4)), int(b.read(4)), int(b.read(3))
	b.read(2)
	more, limiter := b.flag(), b.flag()
	h.scale, h.alter, h.noise = 2, true, 2
	if more {
		h.scale, h.alter, h.noise = int(b.read(2)), b.flag(), int(b.read(2))
	}
	h.limiterBands, h.limiterGains, h.interpolate, h.smooth = 2, 2, true, false
	if limiter {
		h.limiterBands, h.limiterGains, h.interpolate, h.smooth = int(b.read(2)), int(b.read(2)), b.flag(), !b.flag()
	}
	return h
}

// grid reads where envelopes start and end. Slots is the usual number of units of time.
func (c *sbrChannel) grid(b *bits, coarse bool, slots int) error {
	last := 0
	c.coarse = coarse
	c.class = int(b.read(2))
	c.pointer = 0
	var before, after [3]int
	nb, na := 0, 0
	relative := func(d *[3]int, n int) {
		for i := range n {
			d[i] = 2*int(b.read(2)) + 2
		}
	}
	pointer := func() { // to an envelope with a sudden sound
		c.pointer = int(b.read(uint(pointerBits(c.envelopes))))
	}
	start := 0
	switch c.class {
	case fixFix:
		c.envelopes = 1 << b.read(2)
		if c.envelopes == 1 {
			c.coarse = false
		}
		fine := b.flag()
		if c.envelopes > 4 {
			return errSBR
		}
		for i := range c.envelopes {
			c.fine[i] = fine
			c.borders[i] = i * rounded(float64(slots)/float64(c.envelopes))
		}
		c.borders[c.envelopes] = slots
	case fixVar:
		last = slots + int(b.read(2))
		na = int(b.read(2))
		relative(&after, na)
		c.envelopes = na + 1
		pointer()
		for i := c.envelopes - 1; i >= 0; i-- {
			c.fine[i] = b.flag()
		}
	case varFix:
		start, last = int(b.read(2)), slots
		nb = int(b.read(2))
		relative(&before, nb)
		c.envelopes = nb + 1
		pointer()
		for i := range c.envelopes {
			c.fine[i] = b.flag()
		}
	case varVar:
		start, last = int(b.read(2)), slots+int(b.read(2))
		nb, na = int(b.read(2)), int(b.read(2))
		c.envelopes = nb + na + 1
		if c.envelopes > maxEnvelopes {
			return errSBR
		}
		relative(&before, nb)
		relative(&after, na)
		pointer()
		for i := range c.envelopes {
			c.fine[i] = b.flag()
		}
	}
	if c.class != fixFix {
		c.borders[0], c.borders[c.envelopes] = start, last
		for i := range nb {
			c.borders[i+1] = c.borders[i] + before[i]
		}
		for i := range na {
			c.borders[c.envelopes-1-i] = c.borders[c.envelopes-i] - after[i]
		}
	}
	for i := range c.envelopes {
		if c.borders[i] < 0 || c.borders[i] >= c.borders[i+1] {
			return errSBR
		}
	}
	if c.pointer > c.envelopes+1 {
		return errSBR
	}
	c.noises, c.middle = min(c.envelopes, 2), c.envelopes
	if c.noises == 2 {
		switch {
		case c.class == fixFix:
			c.middle = c.envelopes / 2
		case c.class == varFix && c.pointer == 0:
			c.middle = 1
		case c.class == varFix && c.pointer > 1:
			c.middle = c.pointer - 1
		case c.class != varFix && c.pointer > 1:
			c.middle = c.envelopes + 1 - c.pointer
		default:
			c.middle = c.envelopes - 1
		}
	}
	return nil
}

// pointerBits returns how many bits a pointer to one of n envelopes has.
func pointerBits(n int) int { return [maxEnvelopes + 1]int{0, 1, 2, 2, 3, 3}[n] }

// sudden returns the envelope that starts with a sudden sound, or -1. It can be the first one of
// the next frame.
func (c *sbrChannel) sudden() int {
	switch {
	case c.class == varFix && c.pointer > 1:
		return c.pointer - 1
	case (c.class == fixVar || c.class == varVar) && c.pointer > 0:
		return c.envelopes + 1 - c.pointer
	}
	return -1
}

func (c *sbrChannel) directions(b *bits) {
	for i := range c.envelopes {
		c.timeCoded[i] = b.flag()
	}
	for i := range c.noises {
		c.noiseTimeCoded[i] = b.flag()
	}
}

func (c *sbrChannel) filters(b *bits, bands *sbrBands) {
	for i := range len(bands.noise) - 1 {
		c.filter[i] = int(b.read(2))
	}
}

// envelope reads the energies. Balance is for the second one of two coupled channels, which has
// the direction instead.
func (c *sbrChannel) envelope(b *bits, bands *sbrBands, balance bool) error {
	coarse, second, factor := 0, 0, 1
	width := uint(7)
	if c.coarse {
		coarse, width = 1, 6
	}
	if balance {
		second, factor = 1, 2
		width--
	}
	odd := (len(bands.fine) - 1) & 1
	for i := range c.envelopes {
		n := len(bands.rough) - 1
		if c.fine[i] {
			n = len(bands.fine) - 1
		}
		before, e := &c.energies[i], &c.energies[i+1]
		if !c.timeCoded[i] {
			v := int(b.read(width)) * factor
			e[0] = int16(v)
			t := sbrBooks.envelope[coarse][second][0]
			for k := 1; k < n; k++ {
				v += b.signed(t) * factor
				e[k] = int16(v)
			}
		} else {
			fine := c.lastFine
			if i > 0 {
				fine = c.fine[i-1]
			}
			t := sbrBooks.envelope[coarse][second][1]
			for k := range n {
				j := k
				switch {
				case fine && !c.fine[i] && k > 0:
					j = 2*k - odd
				case !fine && c.fine[i]:
					j = (k + odd) / 2
				}
				e[k] = before[j] + int16(b.signed(t)*factor)
			}
		}
		for _, v := range e[:n] {
			if v < 0 || v > int16(127>>coarse) {
				return errSBR
			}
		}
	}
	return nil
}

// floor reads the noise.
func (c *sbrChannel) floor(b *bits, bands *sbrBands, balance bool) error {
	second, factor := 0, 1
	if balance {
		second, factor = 1, 2
	}
	n := len(bands.noise) - 1
	for i := range c.noises {
		before, q := &c.noise[i], &c.noise[i+1]
		if !c.noiseTimeCoded[i] {
			v := int(b.read(5)) * factor
			q[0] = int16(v)
			t := sbrBooks.envelope[1][second][0]
			for k := 1; k < n; k++ {
				v += b.signed(t) * factor
				q[k] = int16(v)
			}
		} else {
			t := sbrBooks.noise[second]
			for k := range n {
				q[k] = before[k] + int16(b.signed(t)*factor)
			}
		}
		for _, v := range q[:n] {
			if v < 0 || v > 30 {
				return errSBR
			}
		}
	}
	return nil
}

// readSines reads which bands have a sine.
func (c *sbrChannel) readSines(b *bits, bands *sbrBands) {
	c.sines = [maxReplica]bool{}
	if b.flag() {
		for i := range len(bands.fine) - 1 {
			c.sines[i] = b.flag()
		}
	}
}

// keep saves what the next frame needs.
func (c *sbrChannel) keep() {
	c.energies[0] = c.energies[c.envelopes]
	c.lastFine = c.fine[c.envelopes-1]
	c.noise[0] = c.noise[c.noises]
	c.lastFilter = c.filter
	c.lastCoarse = c.coarse
}
