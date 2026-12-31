package mp3

import "math"

// psychoacoustics has what the model of hearing needs, for one kind of block.
type psychoacoustics struct {
	windows int
	up      []float32 // how much of the masking of a band reaches the next higher one
	down    []float32 // and the next lower one
	quiet   []float32 // energy of a band that cannot be heard in silence
	share   []float32 // of the noise that a band gets, more for narrow ones
}

func bark(f float64) float64 {
	return 13*math.Atan(0.00076*f) + 3.5*math.Atan(f*f/7500/7500)
}

// newPsychoacoustics takes the borders of the bands of one window.
func newPsychoacoustics(offsets []uint16, rate, lines int) psychoacoustics {
	p := psychoacoustics{windows: 576 / lines}
	n := len(offsets) - 1
	hz := func(line float64) float64 { return line * float64(rate) / 2 / float64(lines) }
	middle := make([]float64, n)
	for i := range n {
		lo, hi := float64(offsets[i]), float64(offsets[i+1])
		middle[i] = bark(hz((lo + hi) / 2))
		// Terhardt's threshold in quiet, where the peak of a full scale sine is loud,
		// 116 dB.
		f := max(20, hz((lo+hi)/2)) / 1000
		db := 3.64*math.Pow(f, -0.8) - 6.5*math.Exp(-0.6*(f-3.3)*(f-3.3)) + 0.001*math.Pow(f, 4)
		db = min(db, 70)
		p.share = append(p.share, float32(math.Pow((hi-lo)/16, -0.4)))
		p.quiet = append(p.quiet, float32(sineEnergy*math.Pow(10, (db-135)/10)*max(1, (hi-lo)/4)))
	}
	for i := range n {
		up, down := 0., 0.
		if i+1 < n {
			d := middle[i+1] - middle[i]
			up, down = math.Pow(10, -1.5*d), math.Pow(10, -3*d)
		}
		p.up, p.down = append(p.up, float32(up)), append(p.down, float32(down))
	}
	return p
}

// sineEnergy is about what a sine of full scale has in the spectrum.
const sineEnergy = 1

// thresholds finds how much noise the bands can hide, relative to each other. The
// rate control finds the right level. Louder bands hide noise in those next to
// them.
func (l *lineup) thresholds(p *psychoacoustics) {
	w := p.windows
	en, thr := l.en[:l.bands], l.thr[:l.bands]
	copy(thr, en)
	for b := w; b < len(thr); b++ {
		thr[b] = max(thr[b], thr[b-w]*p.up[b/w-1])
	}
	for b := len(thr) - 1 - w; b >= 0; b-- {
		thr[b] = max(thr[b], thr[b+w]*p.down[b/w])
	}
	for b := range thr {
		v := max(thr[b], p.quiet[b/w])
		thr[b] = float32(p.share[b/w] * exp2(float32(1.05*log2(v))))
	}
}

// attackDetector finds sudden sounds, which need short blocks.
type attackDetector struct {
	average float32
}

const attackParts = 6

// highPass is a filter that leaves high frequencies: a difference from the sample before, with
// what is left of earlier ones fading.
var highPass = func() (t [9]float32) {
	for i, v := 0, 0.7548; i < 8; i, v = i+1, v*0.5095 {
		t[i] += float32(v)
		t[i+1] -= float32(v)
	}
	return t
}()

// find looks at 576 samples, which come after the first 8 of x.
func (a *attackDetector) find(x []float32) (attack bool) {
	const n = lines / attackParts
	for i := range attackParts {
		e := loudness(x[i*n:][:n+8])
		if e > 10*a.average && e > n*1e-7 {
			attack = true
		}
		a.average = max(float32(0.76*a.average)+float32(0.24*e), 0)
	}
	return attack
}

// loudnessGo returns the energy of the high frequencies in x. Its first 8 samples only count for
// those after them, and the number of the others is a multiple of 8.
func loudnessGo(x []float32) float32 {
	var sums [8]float32
	for i := 8; i < len(x); i++ {
		var y float32
		for k, w := range &highPass {
			y += float32(x[i-k] * w)
		}
		sums[i&7] += float32(y * y)
	}
	return addUp(&sums)
}

func addUp(s *[8]float32) float32 {
	return ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]))
}
