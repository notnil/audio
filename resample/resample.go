// Package resample changes the sample rate of audio.
//
// It uses filters with linear phase, so the shape of a sound stays, and it keeps
// the sound in time with the original.
package resample

import (
	"errors"
	"fmt"
	"io"
	"math"
	"sync"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
)

// Quality trades speed for exactness.
type Quality int

// Qualities. Each keeps a part of the frequencies that the lower of the two rates
// can have, and removes what is above them.
const (
	// High keeps 91% of the range, and errors are 120 dB below the sound.
	High Quality = iota
	// Fast keeps 80% of the range, with errors at 90 dB.
	Fast
	// Best keeps 95% of the range, with errors at 135 dB or as low as the
	// samples allow.
	Best
)

var qualities = [...]struct{ keep, attenuation float64 }{
	High: {0.91, 125},
	Fast: {0.80, 95},
	Best: {0.95, 145},
}

// Options changes how audio is converted.
type Options struct {
	Quality Quality

	// Workers is the number of goroutines to use for long buffers. The default is
	// the number of CPUs. The output does not depend on it.
	Workers int
}

// Resampler converts a stream of buffers.
type Resampler struct {
	from, to audio.Format
	workers  int
	f        *filter

	// buf has the samples that are needed again, with those before the start.
	buf   [][]float32
	phase int64 // time of the next output sample from the start of buf, in steps of f.up
	total int64 // input samples so far
	made  int64 // output samples so far
	tmp   audio.Buffer
	float audio.Buffer
	done  bool
}

// New returns a resampler from the rate of a format to another one.
func New(f audio.Format, rate int, o *Options) (*Resampler, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if o == nil {
		o = &Options{}
	}
	if rate <= 0 || rate > 1<<24 || f.SampleRate > 1<<24 {
		return nil, fmt.Errorf("resample: cannot convert from %d to %d Hz", f.SampleRate, rate)
	}
	if o.Quality < 0 || int(o.Quality) >= len(qualities) {
		return nil, fmt.Errorf("resample: bad quality %d", o.Quality)
	}
	fl, err := filterFor(f.SampleRate, rate, o.Quality)
	if err != nil {
		return nil, err
	}
	r := &Resampler{from: f, to: f, workers: par.Workers(o.Workers), f: fl}
	r.to.SampleRate = rate
	r.buf = make([][]float32, f.Channels)
	r.Reset()
	return r, nil
}

// Reset forgets all samples, for the start of another stream.
func (r *Resampler) Reset() {
	for c := range r.buf {
		r.buf[c] = append(r.buf[c][:0], make([]float32, r.f.taps/2-1)...)
	}
	r.phase, r.total, r.made, r.done = 0, 0, 0, false
}

// Format returns the format of the output.
func (r *Resampler) Format() audio.Format { return r.to }

// Convert adds the samples of src and sets dst to what is ready, which may be
// nothing. Dst has samples of the same kind as src. The buffers must differ.
func (r *Resampler) Convert(dst, src *audio.Buffer) error {
	if err := src.Validate(); err != nil {
		return err
	}
	if r.done {
		return errors.New("resample: more samples after the end")
	}
	if src.Channels != r.from.Channels || src.SampleRate != r.from.SampleRate || src.Bits != r.from.Bits {
		return errors.New("resample: the format of the samples has changed")
	}
	if src.Bits != 0 {
		audio.Convert(&r.float, src, 0)
		src = &r.float
	}
	for c, s := range src.Float {
		r.buf[c] = append(r.buf[c], s...)
	}
	r.total += int64(src.Len())
	r.make(dst, math.MaxInt64)
	return nil
}

// Flush sets dst to the last samples. After it only Reset can be called.
func (r *Resampler) Flush(dst *audio.Buffer) {
	r.done = true
	for c := range r.buf {
		r.buf[c] = append(r.buf[c], make([]float32, r.f.taps/2+1)...)
	}
	// All output samples that start before the end of the input.
	want := (r.total*int64(r.f.up) + int64(r.f.down) - 1) / int64(r.f.down)
	r.make(dst, want-r.made)
}

// make sets dst to at most a number of output samples.
func (r *Resampler) make(dst *audio.Buffer, most int64) {
	up, down, taps := int64(r.f.up), int64(r.f.down), r.f.taps
	// Output sample i needs the input from (phase+i*down)/up on.
	n := int64(0)
	if room := int64(len(r.buf[0]) - taps); room >= 0 {
		n = ((room+1)*up - r.phase + down - 1) / down
	}
	n = max(min(n, most), 0)
	out := dst
	if r.to.Bits != 0 {
		out = &r.tmp
	}
	f := r.to
	f.Bits = 0
	out.Reset(f, int(n))
	out.Pos = r.made
	if n > 0 {
		jobs := (int(n) + spanSize - 1) / spanSize
		// Two channels at once take less than twice the time of one.
		pairs := (len(r.buf) + 1) / 2
		par.Each(jobs*pairs, r.workers, func(i int) {
			c := i % pairs * 2
			lo := i / pairs * spanSize
			hi, phase := min(lo+spanSize, int(n)), r.phase+int64(lo)*down
			if c+1 < len(r.buf) {
				r.span2(out.Float[c][lo:hi], out.Float[c+1][lo:hi], r.buf[c], r.buf[c+1], phase)
			} else {
				r.span(out.Float[c][lo:hi], r.buf[c], phase)
			}
		})
		r.phase += n * down
		r.made += n
	}
	if used := min(int(r.phase/up), len(r.buf[0])); used > 0 {
		for c, s := range r.buf {
			r.buf[c] = s[:copy(s, s[used:])]
		}
		r.phase -= int64(used) * up
	}
	if r.to.Bits != 0 {
		audio.Convert(dst, out, r.to.Bits)
	}
}

// spanSize is the number of samples that a goroutine makes at a time.
const spanSize = 4096

// position is the place of an output sample in the input and the filter.
type position struct {
	at   int   // the first input sample
	part int64 // steps of up behind it
	up   int64
	step int
	rest int64
}

func (r *Resampler) start(phase int64) position {
	f := r.f
	up := int64(f.up)
	return position{at: int(phase / up), part: phase % up, up: up, step: f.down / f.up, rest: int64(f.down % f.up)}
}

func (p *position) next() {
	p.at += p.step
	if p.part += p.rest; p.part >= p.up {
		p.part -= p.up
		p.at++
	}
}

func between(a, b float32, share float64) float32 {
	return float32(float64(a) + float64(share*(float64(b)-float64(a))))
}

func (r *Resampler) span(dst, src []float32, phase int64) {
	f := r.f
	exact := f.phases == f.up
	p := r.start(phase)
	for i := range dst {
		x := src[p.at : p.at+f.taps]
		if exact {
			dst[i] = dot(x, f.set(int(p.part)))
		} else {
			k, share := f.between(p.part)
			dst[i] = between(dot(x, f.set(k)), dot(x, f.set(k+1)), share)
		}
		p.next()
	}
}

func (r *Resampler) span2(dst, dst2, src, src2 []float32, phase int64) {
	f := r.f
	exact := f.phases == f.up
	p := r.start(phase)
	dst2 = dst2[:len(dst)]
	for i := range dst {
		x, y := src[p.at:p.at+f.taps], src2[p.at:p.at+f.taps]
		if exact {
			dst[i], dst2[i] = dot2(x, y, f.set(int(p.part)))
		} else {
			k, share := f.between(p.part)
			a, c := dot2(x, y, f.set(k))
			b, d := dot2(x, y, f.set(k+1))
			dst[i], dst2[i] = between(a, b, share), between(c, d, share)
		}
		p.next()
	}
}

// set returns the coefficients for a phase.
func (f *filter) set(k int) []float32 { return f.coefs[k*f.taps:][:f.taps] }

// between returns the phase in front of a position, and how far behind it that
// is.
func (f *filter) between(part int64) (k int, share float64) {
	p := float64(part) * float64(f.phases) / float64(f.up)
	k = int(p)
	return k, p - float64(k)
}

// filter has the coefficients for a ratio of rates.
type filter struct {
	up, down int // the ratio without common factors
	taps     int // a multiple of 32
	phases   int
	coefs    []float32 // taps for each phase, and for one more
}

type filterKey struct {
	from, to int
	quality  Quality
}

// maxPhases is the largest number of phases to make. Ratios that need more take
// something between two of them.
const maxPhases = 1 << 12

var filters struct {
	sync.Mutex
	made map[filterKey]*filter
}

func filterFor(from, to int, q Quality) (*filter, error) {
	a, b := from, to
	for b != 0 {
		a, b = b, a%b
	}
	key := filterKey{from / a, to / a, q}
	filters.Lock()
	defer filters.Unlock()
	if f := filters.made[key]; f != nil {
		return f, nil
	}
	f, err := newFilter(key.from, key.to, q)
	if err != nil {
		return nil, err
	}
	if filters.made == nil || len(filters.made) >= 16 {
		filters.made = map[filterKey]*filter{}
	}
	filters.made[key] = f
	return f, nil
}

func newFilter(down, up int, q Quality) (*filter, error) {
	if up == down {
		// One coefficient that keeps the samples as they are.
		f := &filter{up: 1, down: 1, taps: 32, phases: 1, coefs: make([]float32, 64)}
		f.coefs[f.taps/2-1] = 1
		return f, nil
	}
	p := qualities[q]
	// Frequencies are relative to half of the input rate.
	scale := min(1, float64(up)/float64(down))
	width := (1 - p.keep) * scale
	cutoff := scale - width/2
	taps := (p.attenuation - 7.95) / (2.285 * math.Pi * width)
	if taps > 1<<20 {
		return nil, fmt.Errorf("resample: a change of the rate by %d to %d is too large", down, up)
	}
	f := &filter{up: up, down: down, taps: (int(taps) + 32) &^ 31, phases: min(up, maxPhases)}
	beta := 0.1102 * (p.attenuation - 8.7)
	f.coefs = make([]float32, (f.phases+1)*f.taps)
	half := float64(f.taps) / 2
	par.Each(f.phases+1, 0, func(i int) {
		c := f.coefs[i*f.taps:][:f.taps]
		h := make([]float64, f.taps)
		sum := 0.0
		for j := range h {
			// The distance of an input sample from the output sample.
			t := float64(j) - (half - 1) - float64(i)/float64(f.phases)
			if w := t / half; w > -1 && w < 1 {
				h[j] = sinc(t*cutoff) * bessel(beta*math.Sqrt(1-w*w))
			}
			sum += h[j]
		}
		for j, v := range h {
			c[j] = float32(v / sum) // keeps a constant as it is
		}
	})
	return f, nil
}

func sinc(x float64) float64 {
	if math.Abs(x) < 1e-9 {
		return 1
	}
	return math.Sin(math.Pi*x) / (math.Pi * x)
}

// bessel is the modified Bessel function of the first kind and order zero.
func bessel(x float64) float64 {
	sum, term := 1.0, 1.0
	for k := 1.0; term > sum*1e-17; k++ {
		term *= x * x / (4 * k * k)
		sum += term
	}
	return sum
}

// dotGo multiplies and adds in 32 parts, as the vector code does.
func dotGo(x, h []float32) float32 {
	var s [32]float32
	h = h[:len(x)]
	for len(x) >= 32 && len(h) >= 32 {
		a, b := (*[32]float32)(x), (*[32]float32)(h)
		for i := range s {
			s[i] += float32(a[i] * b[i])
		}
		x, h = x[32:], h[32:]
	}
	var t [8]float32
	for i := range t {
		t[i] = (s[i] + s[8+i]) + (s[16+i] + s[24+i])
	}
	return ((t[0] + t[4]) + (t[2] + t[6])) + ((t[1] + t[5]) + (t[3] + t[7]))
}

// Buffer returns a buffer with another sample rate.
func Buffer(b *audio.Buffer, rate int, o *Options) (*audio.Buffer, error) {
	if b.SampleRate == rate {
		return b.Clone(), nil
	}
	r, err := New(b.Format, rate, o)
	if err != nil {
		return nil, err
	}
	var out, end audio.Buffer
	if err := r.Convert(&out, b); err != nil {
		return nil, err
	}
	r.Flush(&end)
	out.Append(&end)
	return &out, nil
}

// Reader is an audio.Reader with another sample rate than its source.
type Reader struct {
	src  audio.Reader
	r    *Resampler
	out  audio.Buffer
	skip int
	base int64
	err  error
}

// NewReader returns a reader that converts what src has to a sample rate.
func NewReader(src audio.Reader, rate int, o *Options) (*Reader, error) {
	r, err := New(src.Format(), rate, o)
	if err != nil {
		return nil, err
	}
	return &Reader{src: src, r: r}, nil
}

// Format returns the format of the source with the new sample rate.
func (d *Reader) Format() audio.Format { return d.r.to }

// Metadata returns that of the source.
func (d *Reader) Metadata() *audio.Metadata { return d.src.Metadata() }

// Len returns the number of samples per channel, or -1 if it is not known.
func (d *Reader) Len() int64 {
	n := d.src.Len()
	if n < 0 {
		return -1
	}
	up, down := int64(d.r.f.up), int64(d.r.f.down)
	return (n*up + down - 1) / down
}

// Next returns the next samples, or io.EOF after the last ones.
func (d *Reader) Next() (*audio.Buffer, error) {
	for {
		if d.err != nil {
			return nil, d.err
		}
		b, err := d.src.Next()
		if err == io.EOF {
			d.r.Flush(&d.out)
			d.err = err
		} else if err != nil {
			return nil, err
		} else if err := d.r.Convert(&d.out, b); err != nil {
			return nil, err
		}
		if n := min(d.skip, d.out.Len()); n > 0 {
			for c := range d.out.Int {
				d.out.Int[c] = d.out.Int[c][n:]
			}
			for c := range d.out.Float {
				d.out.Float[c] = d.out.Float[c][n:]
			}
			d.out.Pos += int64(n)
			d.skip -= n
		}
		if d.out.Len() > 0 {
			d.out.Pos += d.base
			return &d.out, nil
		}
	}
}

// SeekTo makes Next continue at a sample, in the new rate.
func (d *Reader) SeekTo(sample int64) error {
	if sample < 0 {
		return fmt.Errorf("resample: cannot seek to sample %d", sample)
	}
	f := d.r.f
	up, down := int64(f.up), int64(f.down)
	if n := d.Len(); n >= 0 {
		sample = min(sample, n)
	}
	// Start at a sample that both rates have, early enough for the filter.
	group := max(sample/up-int64(f.taps)/down-1, 0)
	if err := d.src.SeekTo(group * down); err != nil {
		return err
	}
	d.r.Reset()
	d.base, d.skip, d.err = group*up, int(sample-group*up), nil
	return nil
}
