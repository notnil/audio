package vorbis

import (
	"errors"
	"fmt"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
	"github.com/notnil/audio/internal/rate"
	"github.com/notnil/audio/internal/tags"
)

// Options changes how audio is encoded.
type Options struct {
	// Bitrate is the average number of bits per second. The default is 64000 for each
	// channel, and less at low sample rates.
	Bitrate int

	// Metadata has tags and pictures for the header.
	Metadata *audio.Metadata

	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it.
	Workers int
}

// Encoder makes packets, as Matroska and WebM files have them.
type Encoder struct {
	format  audio.Format
	from    []int // the channel of the input for each one of the stream
	tables  *tables
	workers int
	weight  float32 // for all blocks, or 0 for the rate control
	control rateControl
	number  int64

	pcm     [][]float32 // from sample start on
	start   int64
	samples int64 // so far
	ended   bool
	float   audio.Buffer

	detectors []attackDetector
	attacks   []bool // for each short block of time, from the first one on
	size      int    // of the last block that was planned
	at        int64  // its middle
	begun     bool
	blocks    []*block // planned, but not encoded
	done      int64    // the end of the packets that were returned
	spare     []*block
	tmp       []*[3][4096]float32
}

// NewEncoder returns an encoder for samples of any kind.
func NewEncoder(f audio.Format, o *Options) (*Encoder, error) {
	if o == nil {
		o = &Options{}
	}
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if f.Channels > 255 {
		return nil, fmt.Errorf("vorbis: %w: %d channels", audio.ErrUnsupported, f.Channels)
	}
	if f.SampleRate < 1000 || f.SampleRate > 768000 {
		return nil, fmt.Errorf("vorbis: %w: %d Hz", audio.ErrUnsupported, f.SampleRate)
	}
	bitrate := o.Bitrate
	if bitrate <= 0 {
		bitrate = f.Channels * min(64000, f.SampleRate*3/2)
	}
	e := &Encoder{format: f, workers: par.Workers(o.Workers)}
	c := &Config{Channels: f.Channels, SampleRate: f.SampleRate}
	_, e.from = c.format()
	limit := bandwidth(float64(bitrate) / float64(f.Channels))
	e.tables = newTables(f.Channels, f.SampleRate, bitrate, min(limit, float64(f.SampleRate)/2), comments(o.Metadata), trained)
	long := e.tables.layouts[1].n
	e.control = rateControl{target: float32(bitrate) / float32(f.SampleRate), long: float32(long), factor: 1}
	e.start = -int64(long)
	e.pcm = make([][]float32, f.Channels)
	for i := range e.pcm {
		e.pcm[i] = make([]float32, long)
	}
	e.detectors = make([]attackDetector, f.Channels)
	return e, nil
}

// comments makes the second header.
func comments(m *audio.Metadata) []byte {
	var list []audio.Tag
	if m != nil {
		list = slices.Clone(m.Tags)
		for i := range m.Pictures {
			list = append(list, tags.Picture(&m.Pictures[i]))
		}
	}
	const limit = 60 << 20
	return append(tags.Append([]byte("\x03vorbis"), list, limit), 1)
}

// bandwidth returns the highest frequency for a bitrate of a channel.
func bandwidth(rate float64) float64 {
	points := [...][2]float64{{8e3, 5e3}, {16e3, 8.5e3}, {24e3, 12e3}, {32e3, 15e3}, {48e3, 18.5e3}, {64e3, 20e3}, {96e3, 24e3}, {160e3, 48e3}}
	for i := 1; i < len(points); i++ {
		a, b := points[i-1], points[i]
		if rate < b[0] {
			return a[1] + (b[1]-a[1])*max(0, rate-a[0])/(b[0]-a[0])
		}
	}
	return 96e3
}

// Config returns the headers for a file, which are ready before the first packet.
func (e *Encoder) Config() *Config { return e.tables.config }

// Encode adds samples and returns the packets that are complete. Their lengths differ, see
// Config.Samples. The first one has no samples of its own, and the last ones go beyond the end
// of the sound.
func (e *Encoder) Encode(b *audio.Buffer) ([][]byte, error) {
	if e.ended {
		return nil, errors.New("vorbis: Encode after Flush")
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if b.Channels != e.format.Channels || b.SampleRate != e.format.SampleRate {
		return nil, errors.New("vorbis: the format of the samples has changed")
	}
	// Not too much at once, to need less memory.
	var out [][]byte
	step := 4 * rate.Lag * e.tables.layouts[1].n
	for at := 0; at < b.Len(); at += step {
		part := b.Slice(at, min(at+step, b.Len()))
		if part.Bits != 0 {
			audio.Convert(&e.float, part, 0)
			part = &e.float
		}
		e.add(part)
		out = append(out, e.ready()...)
	}
	return out, nil
}

// add keeps samples for the blocks that need them.
func (e *Encoder) add(b *audio.Buffer) {
	par.Each(len(e.pcm), e.workers, func(i int) {
		n := len(e.pcm[i])
		e.pcm[i] = append(e.pcm[i], b.Float[e.from[i]]...)
		for j, v := range e.pcm[i][n:] {
			if !(v > -100 && v < 100) {
				e.pcm[i][n+j] = 0 // not a sound
			}
		}
	})
	e.samples += int64(b.Len())
}

// Flush returns the last packets.
func (e *Encoder) Flush() ([][]byte, error) {
	if e.ended {
		return nil, nil
	}
	e.ended = true
	if e.samples == 0 {
		return nil, nil
	}
	for i := range e.pcm {
		e.pcm[i] = append(e.pcm[i], make([]float32, 4*e.tables.layouts[1].n)...)
	}
	return e.ready(), nil
}

// quiet reports if there is no attack from one sample to another.
func (e *Encoder) quiet(from, to int64) bool {
	short := int64(e.tables.layouts[0].n)
	for i := max(0, from/short); i*short < to; i++ {
		if int(i) < len(e.attacks) && e.attacks[i] {
			return false
		}
	}
	return true
}

// plan chooses the sizes of blocks as far as the samples go.
func (e *Encoder) plan() {
	short, long := int64(e.tables.layouts[0].n), int64(e.tables.layouts[1].n)
	end := e.start + int64(len(e.pcm[0]))
	from := len(e.attacks)
	e.attacks = append(e.attacks, make([]bool, max(0, int(end/short)-from))...)
	attacks := make([][]bool, len(e.pcm))
	par.Each(len(e.pcm), e.workers, func(c int) {
		attacks[c] = make([]bool, len(e.attacks)-from)
		x := e.pcm[c][int64(from)*short-e.start:]
		for i := range attacks[c] {
			attacks[c][i] = e.detectors[c].find(x[i*int(short):][:short])
		}
	})
	for _, list := range attacks {
		for i, found := range list {
			if found {
				e.attacks[from+i] = true
			}
		}
	}
	known := int64(len(e.attacks)) * short
	for {
		if e.ended && e.at >= e.samples {
			return
		}
		n := []int64{short, long}[e.size]
		at := e.at + n/2 + long/2
		if !e.begun {
			at = 0
		}
		if at+long/2+short/2 > known {
			return
		}
		size := 1
		if !e.quiet(at-long/2-min(n, long)/2, at+long/2+short/2) {
			size = 0
			if e.begun {
				at = e.at + n/2 + short/2
			}
		}
		b := new(block)
		if k := len(e.spare); k > 0 {
			b, e.spare = e.spare[k-1], e.spare[:k-1]
		} else {
			for range e.pcm {
				b.channels = append(b.channels, new(channel))
			}
			b.kinds = make([]parts, len(e.pcm))
		}
		b.size, b.before, b.at, b.after = size, e.size, at, 1
		if !e.begun {
			b.before = size
		}
		if k := len(e.blocks); k > 0 {
			e.blocks[k-1].after = size
		}
		e.blocks = append(e.blocks, b)
		e.size, e.at, e.begun = size, at, true
	}
}

// ready encodes all blocks that have their samples.
func (e *Encoder) ready() (out [][]byte) {
	e.plan()
	n := len(e.blocks)
	if !e.ended {
		n-- // the next one after it is not known
	}
	end := e.start + int64(len(e.pcm[0]))
	for n > 0 && e.blocks[n-1].at+int64(e.tables.layouts[1].n) > end {
		n--
	}
	if n <= 0 {
		return nil
	}
	for len(e.tmp) < e.workers {
		e.tmp = append(e.tmp, new([3][4096]float32))
	}
	par.EachWorker(n, e.workers, func(worker, i int) {
		b := e.blocks[i]
		from := int(b.at - int64(e.tables.layouts[b.size].n) - e.start)
		var x [][]float32
		for _, s := range e.pcm {
			x = append(x, s[from:])
		}
		b.analyze(e.tables, x, e.tmp[worker])
	})
	for from := 0; from < n; {
		k := min(n-from, rate.Together(e.number))
		e.batch(e.blocks[from : from+k])
		from += k
	}

	for _, b := range e.blocks[:n] {
		out = append(out, append([]byte(nil), b.data.bytes()...))
		e.done = b.at
	}
	e.spare = append(e.spare, e.blocks[:n]...)
	e.blocks = append(e.blocks[:0], e.blocks[n:]...)
	// The next block starts here or later.
	keep := e.at
	if len(e.blocks) > 0 {
		keep = e.blocks[0].at
	}
	if drop := int(keep - 2*int64(e.tables.layouts[1].n) - e.start); drop > 0 {
		for i, s := range e.pcm {
			e.pcm[i] = s[:copy(s, s[drop:])]
		}
		e.start += int64(drop)
	}
	return out
}

// attackDetector finds sudden sounds, which need short blocks.
type attackDetector struct {
	x1, y1  float32 // state of the high-pass filter
	average float32
}

// find looks at the next samples.
func (a *attackDetector) find(x []float32) bool {
	x1, y1 := a.x1, a.y1
	var e float32
	for _, v := range x {
		y := float32(0.7548*(v-x1)) + float32(0.5095*y1) + 1e-15 // tiny numbers are slow
		x1, y1 = v, y
		e += float32(y * y)
	}
	attack := e > 10*a.average && e > float32(len(x))*1e-7
	a.average = max(float32(0.7*a.average)+float32(0.3*e), 0)
	a.x1, a.y1 = x1, y1
	return attack
}

// batch encodes blocks that do not depend on the sizes of each other.
func (e *Encoder) batch(blocks []*block) {
	n := len(blocks)
	for i, b := range blocks {
		b.weight = e.weight
		if e.weight == 0 {
			b.weight = e.control.plan(e.number+int64(i), e.tables.layouts[b.size].n, &b.curve)
		}
	}
	par.Each(n, e.workers, func(i int) { blocks[i].encode(e.tables) })
	for i, b := range blocks {
		e.control.done(e.number+int64(i), b.data.size())
	}
	e.number += int64(n)
}
