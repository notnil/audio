package mp3

import (
	"errors"
	"fmt"
	"math"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
	"github.com/notnil/audio/internal/rate"
)

// Options changes how audio is encoded.
type Options struct {
	// Bitrate is the average number of bits per second. The default is 192000 for stereo
	// and 96000 for mono, and less at low sample rates. The highest is 320000.
	Bitrate int

	// Constant makes all frames equally large, for streams that need it. Bitrate is then
	// rounded to the nearest one that there is. The sound is better without it.
	Constant bool

	// Metadata has tags for the file. They have no effect on an Encoder.
	Metadata *audio.Metadata

	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it.
	Workers int
}

// delay is how many samples come before the sound, together with those that the filters of a
// decoder add.
const delay = 1105

// Delay is the number of samples that the encoder puts before the sound. Decoders add 529 more.
// Files say so, and players drop them.
const Delay = delay - filterDelay

// Encoder makes frames.
type Encoder struct {
	header   header
	workers  int
	constant bool
	least    int                // the smallest index of a bitrate
	most     int                // and the largest
	ears     [2]psychoacoustics // for long and short blocks
	usable   [2]int             // bands below the highest frequency

	pcm     [][]float32 // from the start of the next frame on
	samples int64       // so far
	ended   bool
	float   audio.Buffer

	rows    [2][][32]float32 // of the subbands, from the next frame on
	attack  [2]attackDetector
	next    bool // the next granule has an attack
	block   int  // of the last granule
	frames  []*encFrame
	works   []*encWork
	control rateControl
	number  int64

	// The frames that wait for data of those after them.
	out       []byte // whole frames, with gaps where the main data goes
	gaps      []gap
	saved     int   // free bytes before the next frame
	ends      []int // of the frames in out
	remainder int   // bytes of frames of constant size that are still missing, times the sample rate
}

// gap is where main data can go.
type gap struct{ from, to int }

type encFrame struct {
	blocks  [2]int
	middle  bool // the channels are their sum and difference
	lines   [2][2]lineup
	choices [2][2]choices
	results [2][2]result
	share   [2]int
	curve   rate.Curve
	weight  float32
	size    float32 // that the frame should have
	data    bitWriter
	bits    int
}

type encWork struct {
	x [lines]float32
	searcher
}

// NewEncoder returns an encoder for mono or stereo, whose samples can be of any kind. The sample
// rate must be 8, 11.025, 12, 16, 22.05, 24, 32, 44.1 or 48 kHz.
func NewEncoder(f audio.Format, o *Options) (*Encoder, error) {
	if o == nil {
		o = &Options{}
	}
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if f.Channels > 2 {
		return nil, fmt.Errorf("mp3: %w: %d channels", audio.ErrUnsupported, f.Channels)
	}
	e := &Encoder{header: header{version: -1, layer: 3, channels: f.Channels, joint: f.Channels == 2}, constant: o.Constant}
	h := &e.header
	for v := range 3 {
		for r := range 3 {
			if x := (&header{version: v, rate: r}); x.sampleRate() == f.SampleRate {
				h.version, h.rate = v, r
			}
		}
	}
	if h.version < 0 {
		return nil, fmt.Errorf("mp3: %w: a sample rate of %d Hz", audio.ErrUnsupported, f.SampleRate)
	}
	bitrate := o.Bitrate
	if bitrate <= 0 {
		bitrate = f.Channels * min(96000, f.SampleRate*5/2)
	}
	table := &bitrates[min(h.version, 1)][2]
	e.least, e.most = 1, 14
	if h.version == 2 {
		e.most = 8 // some decoders take no more
	}
	bitrate = min(max(bitrate, 1000*int(table[e.least])), 1000*int(table[e.most]))
	if o.Constant {
		best := e.least
		for i := e.least; i <= e.most; i++ {
			if abs(1000*int(table[i])-bitrate) < abs(1000*int(table[best])-bitrate) {
				best = i
			}
		}
		e.least, e.most = best, best
		bitrate = 1000 * int(table[best])
	}
	e.workers = par.Workers(o.Workers)
	set := &layouts()[3*h.version+h.rate]
	e.ears[0] = newPsychoacoustics(set[0].starts, f.SampleRate, lines)
	short := make([]uint16, 14)
	for i, v := range shortBands[3*h.version+h.rate] {
		short[i] = uint16(v)
	}
	e.ears[1] = newPsychoacoustics(short, f.SampleRate, lines/3)
	e.pcm = make([][]float32, f.Channels)
	for i := range e.pcm {
		e.pcm[i] = make([]float32, delay)
	}

	size := float32(bitrate) * float32(h.samples()) / float32(f.SampleRate)
	fixed := float32(8 * (headerSize + h.sideSize()))
	e.control = rateControl{target: size - fixed, factor: 1}
	e.control.most = float32(1000*int(table[e.most]))*float32(h.samples())/float32(f.SampleRate) - fixed
	if o.Constant {
		e.control.saved = float32(8 * e.maxBack())
	}

	// High frequencies only get bits if there are enough.
	limit := bandwidth(float64(bitrate) / float64(f.Channels))
	for i, offsets := range [2][]uint16{set[0].starts, short} {
		n := len(offsets) - 1
		all := float64(offsets[n])
		for n > 1 && float64(offsets[n-1])*float64(f.SampleRate)/2/all >= limit {
			n--
		}
		e.usable[i] = n
	}
	e.usable[1] *= 3
	return e, nil
}

func abs(v int) int { return max(v, -v) }

// maxBack is how far the main data can begin before a frame.
func (e *Encoder) maxBack() int {
	if e.header.version > 0 {
		return 255
	}
	return maxBack
}

// bandwidth returns the highest frequency for a bitrate of a channel.
func bandwidth(rate float64) float64 {
	points := [...][2]float64{{8e3, 5e3}, {16e3, 8.5e3}, {24e3, 12e3}, {32e3, 15e3}, {48e3, 18.5e3}, {64e3, 20e3}, {96e3, 24e3}}
	for i := 1; i < len(points); i++ {
		a, b := points[i-1], points[i]
		if rate < b[0] {
			return a[1] + (b[1]-a[1])*max(0, rate-a[0])/(b[0]-a[0])
		}
	}
	return 24e3
}

// Encode adds samples and returns the frames that are complete. Each is for 1152 samples, or for
// 576 at rates of less than 32 kHz.
func (e *Encoder) Encode(b *audio.Buffer) ([][]byte, error) {
	if e.ended {
		return nil, errors.New("mp3: Encode after Flush")
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if b.Channels != e.header.channels || b.SampleRate != e.header.sampleRate() {
		return nil, errors.New("mp3: the format of the samples has changed")
	}
	if b.Bits != 0 {
		audio.Convert(&e.float, b, 0)
		b = &e.float
	}
	for i := range e.pcm {
		n := len(e.pcm[i])
		e.pcm[i] = append(e.pcm[i], b.Float[i]...)
		if b.Bits == 0 && b != &e.float {
			for j, v := range e.pcm[i][n:] {
				if !(v > -100 && v < 100) {
					e.pcm[i][n+j] = 0 // not a sound
				}
			}
		}
	}
	e.samples += int64(b.Len())
	return e.ready(), nil
}

// ahead is how many samples a frame needs behind its own: those of the next granule, whose
// attacks count.
const ahead = 544 + lines

// Flush returns the last frames.
func (e *Encoder) Flush() ([][]byte, error) {
	if e.ended {
		return nil, nil
	}
	e.ended = true
	if e.samples == 0 {
		return nil, nil
	}
	size := int64(e.header.samples())
	frames := (e.samples+delay+size-1)/size - e.number
	need := int(frames*size) + ahead
	for i := range e.pcm {
		n := len(e.pcm[i])
		e.pcm[i] = append(e.pcm[i], make([]float32, max(0, need-n))...)
	}
	list := e.ready()
	// What is still free stays empty.
	e.gaps = nil
	return append(list, e.take()...), nil
}

// ready encodes all frames that have their samples.
func (e *Encoder) ready() [][]byte {
	size := e.header.samples()
	n := (len(e.pcm[0]) - ahead) / size
	done := 0
	for done < n {
		k := min(n-done, rate.Together(e.number))
		e.batch(done*size, k)
		done += k
	}
	if done > 0 {
		for i, s := range e.pcm {
			e.pcm[i] = s[:copy(s, s[done*size:])]
		}
	}
	return e.take()
}

// batch encodes frames whose samples start at an index of pcm.
func (e *Encoder) batch(at, n int) {
	for len(e.frames) < n {
		e.frames = append(e.frames, new(encFrame))
	}
	for len(e.works) < min(e.workers, n) {
		e.works = append(e.works, new(encWork))
	}
	granules, channels := e.header.granules(), e.header.channels

	// The subbands. Those of the first granule are already there, but at the start.
	first := 1
	if e.number == 0 && len(e.rows[0]) == 0 {
		first = 0
	}
	for c := range channels {
		if len(e.rows[c]) == 0 {
			e.rows[c] = make([][32]float32, 18*(2*rate.Lag+1))
		}
	}
	all := n*granules + 1
	const together = 4 // granules have 9 times 8 rows
	par.Each((all-first+together-1)/together*channels, e.workers, func(i int) {
		c, g := i%channels, i/channels*together+first
		n := 18 * min(together, all-g)
		x, rows := e.pcm[c][at+lines*g:], e.rows[c][18*g:][:n]
		for t := 0; t < n; t += 8 {
			t := min(t, n-8) // some of them twice
			split(x[32*t:], (*[8][32]float32)(rows[t:]))
		}
		turn(rows)
	})
	for i := range n {
		for g := range granules {
			e.frames[i].blocks[g] = e.kind(at + lines*(i*granules+g))
		}
	}
	par.EachWorker(n, e.workers, func(worker, i int) {
		e.analyze(e.frames[i], 18*i*granules, e.works[worker])
	})
	for i, f := range e.frames[:n] {
		f.weight, f.size = e.control.plan(e.number+int64(i), &f.curve)
	}
	par.EachWorker(n, e.workers, func(worker, i int) { e.write(e.frames[i], &e.works[worker].searcher) })
	for i, f := range e.frames[:n] {
		e.pack(f)
		e.control.done(e.number+int64(i), f.bits)
	}
	for c := range channels {
		copy(e.rows[c], e.rows[c][18*(all-1):18*all])
	}
	e.number += int64(n)
}

// kind chooses the block of a granule.
func (e *Encoder) kind(at int) int {
	find := func(at int) bool {
		found := false
		for c, x := range e.pcm {
			// The middle of the 36 times of a granule.
			if e.attack[c].find(x[at+544-8:][:lines+8]) {
				found = true
			}
		}
		return found
	}
	if e.number == 0 && at == 0 {
		e.next = find(0)
	}
	now := e.next
	e.next = find(at + lines)
	last := e.block
	switch {
	case now, e.next && (last == blockShort || last == blockStart):
		e.block = blockShort // there is no block that both ends and starts short ones
	case e.next:
		e.block = blockStart
	case last == blockShort || last == blockStart:
		e.block = blockStop
	default:
		e.block = blockLong
	}
	return e.block
}

func (e *Encoder) analyze(f *encFrame, at int, w *encWork) {
	f.curve = rate.Curve{}
	granules, channels := e.header.granules(), e.header.channels
	set := &layouts()[3*e.header.version+e.header.rate]
	var apart, joined float64
	for g := range granules {
		for c := range channels {
			l := &f.lines[g][c]
			l.block, l.layout, l.bands = f.blocks[g], &set[0], e.usable[0]
			ears := &e.ears[0]
			rows := (*[36][32]float32)(e.rows[c][at+18*g:])
			if l.block == blockShort {
				l.layout, l.bands = &set[1], e.usable[1]
				ears = &e.ears[1]
				frequencies(&w.x, rows, l.block)
				l.layout.windowed(&l.x, &w.x)
			} else {
				frequencies(&l.x, rows, l.block)
			}
			l.energies()
			l.thresholds(ears)
		}
		if channels == 2 {
			a, b := needs(&f.lines[g][0], &f.lines[g][1])
			apart, joined = apart+a, joined+b
		}
	}
	f.middle = joined < apart
	for g := range granules {
		if f.middle {
			middleSide(&f.lines[g][0], &f.lines[g][1])
		}
		for c := range channels {
			f.lines[g][c].guess(&f.curve)
		}
	}
}

// windowed puts the lines of each window of a band beside each other.
func (l *layout) windowed(y, x *[lines]float32) {
	at := 0
	for i := 0; i+3 < len(l.starts); i += 3 {
		a, n := int(l.starts[i]), int(l.starts[i+1]-l.starts[i])
		p, q, r := y[a:][:n], y[a+n:][:n], y[a+2*n:][:n]
		for j := range n {
			p[j], q[j], r[j] = x[at], x[at+1], x[at+2]
			at += 3
		}
	}
}

// needs estimates how many bits the channels need as they are, and as their sum and
// difference.
func needs(l, r *lineup) (apart, together float64) {
	for b := range l.bands {
		lo, hi := l.layout.starts[b], l.layout.starts[b+1]
		y := r.x[lo:hi]
		var em, es float32
		for i, v := range l.x[lo:hi] {
			m, s := v+y[i], v-y[i]
			em += float32(m * m)
			es += float32(s * s)
		}
		t := min(l.thr[b], r.thr[b])
		need := func(e, t float32) float64 { return float64(hi-lo) * float64(log2(1+e/t)) }
		apart += need(l.en[b], l.thr[b]) + need(r.en[b], r.thr[b])
		together += need(em/2, t) + need(es/2, t)
	}
	return apart, together
}

// middleSide replaces the channels by their sum and difference.
func middleSide(l, r *lineup) {
	both(l.x[:], r.x[:])
	scale(l.x[:], math.Sqrt2/2)
	scale(r.x[:], math.Sqrt2/2)
	l.energies()
	r.energies()
	for b := range l.bands {
		t := min(l.thr[b], r.thr[b])
		l.thr[b], r.thr[b] = t, t
	}
}

// write makes the main data of a frame.
func (e *Encoder) write(f *encFrame, m *searcher) {
	granules, channels := e.header.granules(), e.header.channels
	var plans [2][2]plan
	least, most := float32(0), float32(1e9)
	if e.constant {
		least, most = 0.97*f.size, f.size
	}
	low, high := float32(0), float32(0) // weights that are too small and too large
	for try := range 8 {
		var bits float32
		for g := range granules {
			for c := range channels {
				l, x := &f.lines[g][c], &f.choices[g][c]
				if try == 0 {
					x.prepare(l, f.weight)
				}
				plans[g][c] = x.search(m, l, e.header.version, f.weight)
				bits += plans[g][c].bits
			}
		}
		// The choice of tables adds a little.
		bits *= 1.03
		if try == 7 {
			break
		}
		switch {
		case bits > most:
			high = f.weight
			f.weight *= 0.8 * most / bits
		case bits < least && f.weight < rate.Heaviest:
			low = f.weight
			f.weight = min(f.weight*1.25*least/max(bits, least/8), rate.Heaviest)
		default:
			try = 7
		}
		if try == 7 {
			break
		}
		if low > 0 && high > 0 {
			f.weight = float32(math.Sqrt(float64(low * high)))
		}
	}
	w := &f.data
	w.reset()
	f.share = [2]int{}
	for g := range granules {
		for c := range channels {
			l, x, r := &f.lines[g][c], &f.choices[g][c], &f.results[g][c]
			r.quantize(&plans[g][c], x, l, e.header.version, f.weight)
			at := w.bits()
			r.write(w, l, &e.header)
			r.granule.bits = w.bits() - at
		}
	}
	f.bits = w.bits()
	w.finish()
}
