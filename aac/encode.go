package aac

import (
	"errors"
	"fmt"
	"math"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
)

// Options changes how audio is encoded.
type Options struct {
	// Bitrate is the average number of bits per second for all channels. The
	// default is 64000 for each channel, and less at low sample rates.
	Bitrate int

	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it.
	Workers int
}

// Delay is the number of samples that the encoder puts before the sound. Players
// that know of it drop them, such as those of MP4 files with an edit list.
const Delay = 1024

// lag is how many frames later the size of a frame has an effect on others. Up to
// this many frames can be encoded at once.
const lag = 32

// Encoder makes packets of AAC-LC.
type Encoder struct {
	config  Config
	format  audio.Format
	order   []int
	workers int
	bank    *filterbank
	bands   bands
	ears    [2]psychoacoustics // for long and short blocks
	hiss    bool               // replace sound by noise
	usable  [2]int             // bands below the highest frequency

	pcm     [][]float32 // from the start of the next frame on
	samples int64       // so far
	ended   bool

	elements []elementState
	frames   []*encFrame // memory for a batch
	works    []*encWork
	control  rateControl
	number   int64
	float    audio.Buffer
}

type elementState struct {
	attack   [2]attackDetector
	next     bool // the next frame starts with an attack
	sequence byte
}

// encFrame is a frame on its way.
type encFrame struct {
	sequences []byte // for each element
	lines     []lines
	choices   []choices
	ms        [][120]bool
	curve     [curvePoints]float32
	weight    float32
	out       bitWriter
}

type encWork struct {
	work work
	spec [2][1024]float32
	searcher
}

// NewEncoder returns an encoder for a format, whose samples can be of any kind. It
// takes up to eight channels in the default layout.
func NewEncoder(f audio.Format, o *Options) (*Encoder, error) {
	if o == nil {
		o = &Options{}
	}
	if err := f.Validate(); err != nil {
		return nil, err
	}
	configs := [...]int{0, 1, 2, 3, 4, 5, 6, 11, 12}
	if f.Channels >= len(configs) {
		return nil, fmt.Errorf("aac: %w: %d channels", audio.ErrUnsupported, f.Channels)
	}
	e := &Encoder{config: Config{Object: 2, SampleRate: f.SampleRate, ChannelConfig: configs[f.Channels], FrameLen: 1024}}
	known := false
	for _, r := range rates {
		known = known || r == f.SampleRate
	}
	if !known {
		return nil, fmt.Errorf("aac: %w: a sample rate of %d Hz", audio.ErrUnsupported, f.SampleRate)
	}
	if err := e.config.check(); err != nil {
		return nil, err
	}
	e.format, e.order = e.config.format()
	if back := audio.BackLeft | audio.BackRight; f.Channels <= 6 && f.Layout&^back|audio.SideLeft|audio.SideRight == e.format.Speakers() {
		f.Layout = 0 // files often call the speakers at the sides so
	}
	if want := e.format.Speakers(); f.Layout != 0 && f.Layout != want && f.Channels > 2 && f.Channels != 4 {
		return nil, fmt.Errorf("aac: %w: this layout of %d channels", audio.ErrUnsupported, f.Channels)
	}
	e.format.Bits = 0
	tables.Do(initTables)
	lengths.Do(initLengths)
	e.workers = par.Workers(o.Workers)
	e.bank = filterbanks[0]()
	e.bands = bandsFor(f.SampleRate, 1024)
	e.ears[0] = newPsychoacoustics(e.bands.long, f.SampleRate, 1024)
	e.ears[1] = newPsychoacoustics(e.bands.short, f.SampleRate, 128)
	e.elements = make([]elementState, len(e.config.elements))
	e.pcm = make([][]float32, f.Channels)
	for i := range e.pcm {
		e.pcm[i] = make([]float32, Delay)
	}

	full := 0 // channels but for those of low frequencies
	for i := range e.config.elements {
		if e.config.elements[i].kind != idLFE {
			full += e.config.elements[i].channels()
		}
	}
	bitrate := o.Bitrate
	if bitrate <= 0 {
		bitrate = full * min(64000, f.SampleRate*3/2)
	}
	most := 6 * f.Channels * f.SampleRate
	bitrate = min(max(bitrate, 6000*full), most*9/10)
	e.control = newRateControl(float32(bitrate)*1024/float32(f.SampleRate), f.Channels)

	e.hiss = bitrate < 80000*full

	// High frequencies only get bits if there are enough.
	limit := bandwidth(float64(bitrate) / float64(full))
	for i, offsets := range [2][]uint16{e.bands.long, e.bands.short} {
		n := len(offsets) - 1
		size := float64(offsets[n])
		for n > 1 && float64(offsets[n-1])*float64(f.SampleRate)/2/size >= limit {
			n--
		}
		e.usable[i] = n
	}
	return e, nil
}

// bandwidth returns the highest frequency for a bitrate of a channel.
func bandwidth(rate float64) float64 {
	points := [...][2]float64{{6e3, 4.5e3}, {16e3, 8e3}, {24e3, 11.5e3}, {32e3, 14.5e3}, {48e3, 17.25e3}, {64e3, 20e3}, {96e3, 24e3}, {128e3, 28e3}, {192e3, 48e3}}
	for i := 1; i < len(points); i++ {
		a, b := points[i-1], points[i]
		if rate < b[0] {
			return a[1] + (b[1]-a[1])*max(0, rate-a[0])/(b[0]-a[0])
		}
	}
	return 48e3
}

// Config returns the AudioSpecificConfig, which goes into the files that hold the
// packets.
func (e *Encoder) Config() []byte { return e.config.Append(nil) }

// Encode adds samples and returns the packets that are complete. Each is for 1024
// samples.
func (e *Encoder) Encode(b *audio.Buffer) ([][]byte, error) {
	if e.ended {
		return nil, errors.New("aac: Encode after Flush")
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if b.Channels != e.format.Channels || b.SampleRate != e.format.SampleRate {
		return nil, errors.New("aac: the format of the samples has changed")
	}
	if b.Bits != 0 {
		audio.Convert(&e.float, b, 0)
		b = &e.float
	}
	for i := range e.pcm {
		n := len(e.pcm[i])
		e.pcm[i] = append(e.pcm[i], b.Float[i]...)
		for j, v := range e.pcm[i][n:] {
			if !(v > -100 && v < 100) {
				e.pcm[i][n+j] = 0 // not a sound
			}
		}
	}
	e.samples += int64(b.Len())
	return e.ready(), nil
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
	// The last frame has the last sample in its first half.
	frames := (e.samples+1023)/1024 + 1 - e.number
	need := int(frames)*1024 + 1536
	for i := range e.pcm {
		n := len(e.pcm[i])
		e.pcm[i] = append(e.pcm[i], make([]float32, need-n)...)
	}
	return e.ready(), nil
}

// ready encodes all frames that have their samples: 2048, and 512 more to see what
// the next frame is.
func (e *Encoder) ready() [][]byte {
	var out [][]byte
	n := (len(e.pcm[0]) - 1536) / 1024
	done := 0
	for done < n {
		k := min(n-done, lag)
		out = e.batch(out, done*1024, k)
		done += k
	}
	if done > 0 {
		for i, s := range e.pcm {
			e.pcm[i] = s[:copy(s, s[done*1024:])]
		}
	}
	return out
}

// batch encodes frames whose samples start at an index of pcm.
func (e *Encoder) batch(out [][]byte, at, n int) [][]byte {
	for len(e.frames) < n {
		ch, el := len(e.pcm), len(e.elements)
		e.frames = append(e.frames, &encFrame{
			sequences: make([]byte, el), lines: make([]lines, ch), choices: make([]choices, ch), ms: make([][120]bool, el),
		})
	}
	for len(e.works) < min(e.workers, n) {
		e.works = append(e.works, new(encWork))
	}
	for i := range n {
		e.sequence(e.frames[i], at+i*1024)
	}
	par.EachWorker(n, e.workers, func(worker, i int) {
		e.analyze(e.frames[i], at+i*1024, e.works[worker], e.control.expected(e.number+int64(i)))
	})
	for i, f := range e.frames[:n] {
		f.weight = e.control.weight(e.number+int64(i), &f.curve)
	}
	par.EachWorker(n, e.workers, func(worker, i int) { e.write(e.frames[i], &e.works[worker].searcher) })
	for i, f := range e.frames[:n] {
		p := f.out.buf
		e.control.done(e.number+int64(i), 8*len(p))
		out = append(out, p)
		f.out = bitWriter{}
	}
	e.number += int64(n)
	return out
}

// sequence chooses the blocks of a frame.
func (e *Encoder) sequence(f *encFrame, at int) {
	ch := 0
	for i := range e.elements {
		s := &e.elements[i]
		kind := &e.config.elements[i]
		if e.number == 0 && at == 0 {
			// Fill in what the first frame needs.
			s.next = e.attack(s, kind, ch, 0)
		}
		now := s.next
		s.next = e.attack(s, kind, ch, at+1024)
		ch += kind.channels()
		switch {
		case now:
			s.sequence = eightShort
		case s.next && (s.sequence == eightShort || s.sequence == longStart):
			s.sequence = eightShort // there is no block that both ends and starts
		case s.next:
			s.sequence = longStart
		case s.sequence == eightShort || s.sequence == longStart:
			s.sequence = longStop
		default:
			s.sequence = onlyLong
		}
		f.sequences[i] = s.sequence
	}
}

// attack looks at the part of a frame that short blocks would show in detail.
func (e *Encoder) attack(s *elementState, kind *element, ch, at int) bool {
	found := false
	for i := range kind.channels() {
		a := s.attack[i].find(e.pcm[e.order[ch+i]][at+512-8:][:1024+8])
		found = found || a && kind.kind != idLFE
	}
	return found
}

func (e *Encoder) analyze(f *encFrame, at int, w *encWork, weight float32) {
	f.curve = [curvePoints]float32{}
	// Most of the curve is only needed until a likely weight is known.
	from, to := 0, curvePoints
	if weight > 0 {
		for from < curvePoints-4 && curveWeight(from+2) < weight {
			from++
		}
		to = from + 4
	} else {
		weight = firstWeight
	}
	ch := 0
	for i := range e.config.elements {
		kind := &e.config.elements[i]
		n := kind.channels()
		pair := f.lines[ch : ch+n]
		in := info{sequence: f.sequences[i], groups: 1}
		in.size[0] = 1
		ears := &e.ears[0]
		in.bands, in.offsets = e.usable[0], e.bands.long
		if in.sequence == eightShort {
			ears = &e.ears[1]
			in.bands, in.offsets = e.usable[1], e.bands.short
			in.size[0] = 8
		}
		if kind.kind == idLFE {
			in.bands = min(in.bands, max(2, 3*in.bands/len(in.offsets)))
		}
		for j := range pair {
			e.bank.spectrumOf(w.spec[j][:], e.pcm[e.order[ch+j]][at:at+2048], in.sequence, 0, 0, &w.work)
		}
		if in.sequence == eightShort {
			group(&in, w, n)
		}
		for j := range pair {
			l := &pair[j]
			l.info = in
			l.arrange(w.spec[j][:])
			l.energies()
			l.thresholds(ears)
			if !e.hiss {
				l.hiss = [120]bool{}
			}
			l.tns = tnsChoice{}
		}
		if in.sequence != eightShort && kind.kind != idLFE {
			var t tnsChoice
			if n == 2 {
				t.choose(&pair[0], &pair[1], &e.bands, e.config.SampleRate)
			} else {
				t.choose(&pair[0], nil, &e.bands, e.config.SampleRate)
			}
			for j := range pair {
				pair[j].predict(&t, &e.bands)
				if t.used {
					pair[j].energies()
				}
			}
		}
		if n == 2 {
			midSideChoice(&pair[0], &pair[1], &f.ms[i])
		}
		for j := range pair {
			c := &f.choices[ch+j]
			c.prepare(&pair[j], weight)
			var scales [120]int16
			for k := from; k < to; k++ {
				f.curve[k] += c.search(&w.searcher, &scales, pair[j].count, curveWeight(k)) + 40
			}
		}
		ch += n
	}
	for k := from - 1; k >= 0; k-- {
		f.curve[k] = max(0, 2*f.curve[k+1]-f.curve[k+2])
	}
	for k := to; k < curvePoints; k++ {
		f.curve[k] = max(f.curve[k-1], 2*f.curve[k-1]-f.curve[k-2])
	}
}

// group joins short blocks that are alike, so that they share scale factors.
func group(in *info, w *encWork, channels int) {
	var en [8][16]float32
	for i := range 8 {
		for ch := range channels {
			for b := range in.bands {
				for _, v := range w.spec[ch][i*128:][in.offsets[b]:in.offsets[b+1]] {
					en[i][b] += v * v
				}
			}
		}
	}
	in.groups, in.size = 1, [8]int{1}
	sum := en[0]
	for i := 1; i < 8; i++ {
		var d float64
		n := float32(in.size[in.groups-1])
		for b := range in.bands {
			d += math.Abs(math.Log2(float64((en[i][b] + 1e4) / (sum[b]/n + 1e4))))
		}
		if d > 1.6*float64(in.bands) {
			in.groups++
			sum = [16]float32{}
		}
		in.size[in.groups-1]++
		for b := range in.bands {
			sum[b] += en[i][b]
		}
	}
}

// midSideChoice replaces channels by their sum and difference in the bands where
// that needs fewer bits.
func midSideChoice(l, r *lines, ms *[120]bool) {
	for b := range l.count {
		ms[b] = false
		lo, hi := l.start[b], l.start[b+1]
		x, y := l.spec[lo:hi], r.spec[lo:hi]
		var em, es float32
		for i, v := range x {
			m, s := (v+y[i])/2, (v-y[i])/2
			em += float32(m * m)
			es += float32(s * s)
		}
		// The noise of both adds up in each channel.
		t := min(l.thr[b], r.thr[b]) / 2
		need := func(e, t float32) float64 { return math.Log2(1 + float64(e/t)) }
		if need(em, t)+need(es, t) >= need(l.en[b], l.thr[b])+need(r.en[b], r.thr[b]) {
			continue
		}
		if l.hiss[b] && r.hiss[b] && es > 0.05*em && em > 0.05*es {
			continue // each channel may get noise of its own
		}
		l.hiss[b], r.hiss[b] = false, false
		ms[b] = true
		for i, v := range x {
			x[i], y[i] = (v+y[i])/2, (v-y[i])/2
		}
		l.en[b], r.en[b], l.thr[b], r.thr[b] = em, es, t, t
	}
}

func (e *Encoder) write(f *encFrame, m *searcher) {
	weight := f.weight
	limit := 6144 * len(e.pcm)
	for {
		w := &f.out
		w.buf, w.acc, w.n = w.buf[:0], 0, 0
		ch := 0
		var tags [4]int
		for i := range e.config.elements {
			kind := &e.config.elements[i]
			n := kind.channels()
			w.put(uint32(kind.kind), 3)
			w.put(uint32(tags[kind.kind]), 4)
			tags[kind.kind]++
			if n == 2 {
				l := &f.lines[ch]
				w.put(1, 1)
				w.info(&l.info)
				count := 0
				for _, v := range f.ms[i][:l.count] {
					if v {
						count++
					}
				}
				switch count {
				case 0:
					w.put(0, 2)
				case l.count:
					w.put(2, 2)
				default:
					w.put(1, 2)
					for _, v := range f.ms[i][:l.count] {
						w.flag(v)
					}
				}
			}
			for j := range n {
				var scales [120]int16
				f.choices[ch+j].search(m, &scales, f.lines[ch+j].count, weight)
				w.channel(&f.lines[ch+j], &scales, n == 2)
			}
			ch += n
		}
		w.put(idEND, 3)
		w.finish()
		if 8*len(w.buf) <= limit || weight < 1e-6 {
			return
		}
		weight /= 4
	}
}
