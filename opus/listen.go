package opus

import (
	"math"

	"github.com/notnil/audio/internal/dct"
)

// This file tells music from speech and noise, and measures how much a sound is made of
// tones. It works at 24 kHz, on pieces of 20 ms that overlap by 10 ms, as libopus does.

const (
	hearBands  = 18
	hearFrames = 8
	hearSize   = 720 // samples: 30 ms
	hearStep   = 480
)

var hearEdges = [hearBands + 1]int{4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 136, 160, 192, 240}

// sound is what the listener knows about 20 ms.
type sound struct {
	valid     bool
	tonality  float32
	slope     float32 // of the tonality, from low to high frequencies
	activity  float32
	music     float32 // probability
	musicLow  float32 // the same, for a change to music now
	musicHigh float32 // and for one to speech
	active    float32 // probability of speech or music
	pitch     float32 // how well a filter for the pitch works
	bandwidth int     // bands that are not empty
	leak      [hearBands + 1]float32
	count     int // of sounds until this one
}

type listener struct {
	depth int // bits of the samples

	angle, turn, bend [240]float32
	mem               [hearSize]float32
	fill              int
	half              [2]float32 // of the filter for half the rate
	high              float32    // energy above 12 kHz

	tones     [hearBands]float32
	tonality  float32
	bandwidth int
	energy    [hearFrames][hearBands]float32
	loud      [hearFrames][hearBands]float32 // logarithms
	at        int
	low, peak [hearBands]float32
	mean      [hearBands + 1]float32
	shapes    [4][8]float32 // of the spectra before
	average   [4]float32
	spread    [9]float32
	level     float32
	quiet     float32
	state     [24]float32
	count     int

	sounds []sound // from the first one that can still be of use
	read   int     // the one for the next frame
	part   int     // of it, in 1/8
}

func newListener(depth int) *listener { return &listener{depth: depth, fill: 240} }

var (
	hearPlan   = dct.New(2 * hearStep)
	hearWindow = func() (w [240]float32) {
		for i := range w {
			s := math.Sin(math.Pi / 480 * (float64(i) + 1))
			w[i] = float32(s * s)
		}
		return w
	}()
	hearShape = func() (t [8][16]float32) {
		for i := range t {
			k := math.Sqrt(1. / 8)
			if i == 0 {
				k = 0.25
			}
			for b := range t[i] {
				t[i][b] = float32(k * math.Cos(math.Pi/16*float64(i)*(float64(b)+0.5)))
			}
		}
		return t
	}()
)

// add takes samples of all channels, an even number.
func (l *listener) add(in [][]float32, n int) {
	if drop := l.read - 32; drop > 64 {
		l.sounds = l.sounds[:copy(l.sounds, l.sounds[drop:])]
		l.read -= drop
	}
	for at := 0; at < n; {
		m := min(n-at, 2*(hearSize-l.fill))
		l.high += l.halve(l.mem[l.fill:][:m/2], in, at)
		at += m
		if l.fill += m / 2; l.fill == hearSize {
			l.hear()
			l.high = 0
			copy(l.mem[:240], l.mem[hearStep:])
			l.fill = 240
		}
	}
}

// halve makes samples at half the rate from the average of the channels, and returns the energy above
// 12 kHz. Two filters shift the phases of the even and the odd samples, so that their sum has the
// low frequencies and their difference the high ones.
func (l *listener) halve(dst []float32, in [][]float32, at int) (high float32) {
	const first, second = 0.6074371, 0.15063
	// Even and odd samples, with room before and behind.
	var u, v, a, b [hearSize + 16]float32
	n := len(dst)
	parts := [2][]float32{in[0][at:], in[len(in)-1][at:]}
	splitPairs(u[8:8+n], v[8:8+n], parts[:len(in)])
	whole := (n + 7) &^ 7
	// The filters have what they remember for each sample, from the one before on.
	a[7], b[7] = l.half[0], l.half[1]
	leak(a[8:8+whole], u[:], -first, 1+first, a[7])
	leak(b[8:8+whole], v[:], -second, 1+second, b[7])
	l.half = [2]float32{a[7+n], b[7+n]}
	return combine(dst, u[8:], v[8:], a[7:], b[7:], first, second)
}

// turns returns the angle of a complex number, in turns.
func turns(y, x float32) float32 {
	const a, b, c, e = 0.43157974, 0.67848403, 0.08595542, math.Pi / 2
	x2, y2 := float32(x*x), float32(y*y)
	if x2+y2 < 1e-18 {
		return 0
	}
	sign := float32(e)
	if y < 0 {
		sign = -e
	}
	xy := float32(x * y)
	if x2 < y2 {
		den := (y2 + float32(b*x2)) * (y2 + float32(c*x2))
		return (0.5 / math.Pi) * (sign - float32(xy*(y2+float32(a*x2)))/den)
	}
	den := (x2 + float32(b*y2)) * (x2 + float32(c*y2))
	v := float32(xy*(x2+float32(a*y2)))/den + sign
	if xy < 0 {
		return (0.5 / math.Pi) * (v + e)
	}
	return (0.5 / math.Pi) * (v - e)
}

func natural(x float32) float32 { return float32(math.Log(float64(x))) }

// followGo looks how the angles of the frequencies from a number on go on: evenly for a tone. It sets
// the power of each, how much is noise, and how much of a tone it is, also for a short time only.
func (l *listener) followGo(xr, xi []float32, power, noisy, tones, quick *[240]float32, from int) {
	const n = hearStep
	const k = 1. / n
	for i := from; i < 240; i++ {
		ar, ai, br, bi := xr[i], xi[i], xr[n-i], xi[n-i]
		power[i] = k * k * ((float32(ar*ar) + float32(br*br)) + (float32(ai*ai) + float32(bi*bi)))
		// The phase of a tone goes on by the same angle all the time.
		angle1 := turns(ai-bi, ar+br)
		turn1 := angle1 - l.angle[i]
		bend1 := turn1 - l.turn[i]
		angle2 := turns(br-ar, ai+bi)
		turn2 := angle2 - angle1
		bend2 := turn2 - turn1
		bend1 -= float32(math.RoundToEven(float64(bend1)))
		bend2 -= float32(math.RoundToEven(float64(bend2)))
		noisy[i] = absolute(bend1) + absolute(bend2)
		bend1 *= bend1
		bend1 *= bend1
		bend2 *= bend2
		bend2 *= bend2
		const pi4 = math.Pi * math.Pi * math.Pi * math.Pi
		tones[i] = 1/(1+float32(40*16*pi4*0.25*(l.bend[i]+bend1+2*bend2))) - 0.015
		quick[i] = 1/(1+float32(40*16*pi4*bend2)) - 0.015
		l.angle[i], l.turn[i], l.bend[i] = angle2, turn2, bend2
	}
}

// hear analyses what is in mem.
func (l *listener) hear() {
	silence := true
	quietest := 1 / float32(int(1)<<uint(l.depth))
	for _, v := range l.mem {
		if absolute(v) > quietest {
			silence = false
			break
		}
	}
	if silence {
		last := sound{}
		if n := len(l.sounds); n > 0 {
			last = l.sounds[n-1]
		}
		l.sounds = append(l.sounds, last)
		return
	}
	alpha := 1 / float32(min(10, 1+l.count))
	alpha25 := 1 / float32(min(25, 1+l.count))
	alpha100 := 1 / float32(min(100, 1+l.count))
	if l.count <= 1 {
		alpha100 = 1
	}

	// Two overlapping pieces fit into one transform.
	const n = hearStep
	var re, im [n]float32
	for i, w := range hearWindow {
		re[i], im[i] = float32(w*l.mem[i]), float32(w*l.mem[240+i])
		re[n-1-i], im[n-1-i] = float32(w*l.mem[n-1-i]), float32(w*l.mem[n+239-i])
	}
	var tmp [4 * n]float32
	xr, xi := hearPlan.Fourier(re[:], im[:], tmp[:])
	const k = 1. / n
	var power, noisy, tones, quick [240]float32
	power[0] = float32(k * k * 4 * (float32(xr[0]*xr[0]) + float32(xi[0]*xi[0])))
	l.follow(xr, xi, &power, &noisy, &tones, &quick)
	for i := 2; i < 239; i++ {
		tones[i] = 0.9 * max(tones[i], min(quick[i], max(quick[i-1], quick[i+1]))-0.1)
	}

	var s sound
	if l.count == 0 {
		for b := range l.low {
			l.low[b], l.peak[b] = 1e10, -1e10
		}
	}
	const half = 0.5 * 1.442695
	var levels [hearBands + 1]float32 // of base 2, with the lowest frequencies
	levels[0] = half * natural(power[0]+power[1]+power[2]+power[3]+1e-10)
	var energies, logs, bandTones [hearBands]float32
	var tonality, most, noise, steady, relative, loudness, slope float32
	for b := range hearBands {
		var sum, tone, noiseless float32
		for i := hearEdges[b]; i < hearEdges[b+1]; i++ {
			p := power[i]
			sum += p
			tone += float32(p * max(0, tones[i]))
			noiseless += float32(p * 2 * (0.5 - noisy[i]))
		}
		if !(sum < 1e9) {
			l.sounds = append(l.sounds, sound{})
			return
		}
		energies[b] = sum
		l.energy[l.at][b] = sum
		noise += noiseless / (1e-15 + sum)
		loudness += root(sum + 1e-10)
		v := natural(sum + 1e-10)
		logs[b] = v
		levels[b+1] = half * v
		l.loud[l.at][b] = v
		if l.count == 0 {
			l.low[b], l.peak[b] = v, v
		}
		if l.peak[b] > l.low[b]+7.5 {
			if l.peak[b]-v > v-l.low[b] {
				l.peak[b] -= 0.01
			} else {
				l.low[b] += 0.01
			}
		}
		if v > l.peak[b] {
			l.peak[b] = v
			l.low[b] = max(v-15, l.low[b])
		} else if v < l.low[b] {
			l.low[b] = v
			l.peak[b] = min(v+15, l.peak[b])
		}
		relative += (v - l.low[b]) / (1e-5 + (l.peak[b] - l.low[b]))
		var l1, l2 float32
		for i := range l.energy {
			l1 += root(l.energy[i][b])
			l2 += l.energy[i][b]
		}
		same := min(0.99, l1/root(1e-15+hearFrames*l2))
		same *= same
		same *= same
		steady += same
		bandTones[b] = max(tone/(1e-15+sum), float32(same*l.tones[b]))
		tonality += bandTones[b]
		if b >= 9 {
			tonality -= bandTones[b-9]
		}
		most = max(most, float32((1+0.03*float32(b-hearBands))*tonality))
		slope += float32(bandTones[b] * float32(b-8))
	}
	l.tones = bandTones

	// Where loud bands spill into those beside them.
	var from, to [hearBands + 1]float32
	from[0], to[0] = levels[0], levels[0]-2.5
	for b := 1; b <= hearBands; b++ {
		step := float32(hearEdges[b]-hearEdges[b-1]) / 2
		from[b] = min(from[b-1]+step, levels[b])
		to[b] = max(to[b-1]-step, levels[b]-2.5)
	}
	for b := hearBands - 2; b >= 0; b-- {
		step := float32(hearEdges[b+1]-hearEdges[b]) / 2
		from[b] = min(from[b+1]+step, from[b])
		to[b] = max(to[b+1]-step, to[b])
	}
	for b, v := range levels {
		s.leak[b] = float32(min(255, floor(0.5+64*(max(0, to[b]-v)+max(0, v-(from[b]+2.5)))))) / 64
	}

	variety := float32(0)
	for i := range l.loud {
		least := float32(1e15)
		for j := range l.loud {
			if i == j {
				continue
			}
			sum := float32(0)
			for b, v := range l.loud[i] {
				d := v - l.loud[j][b]
				sum += float32(d * d)
			}
			least = min(least, sum)
		}
		variety += least
	}
	variety = root(variety / hearFrames / hearBands)

	s.bandwidth, s.pitch = l.findBandwidth(&energies, alpha100)
	loudness = 20 * float32(math.Log10(float64(loudness)))
	l.level = max(l.level-0.003, loudness)
	l.quiet *= 1 - alpha25
	if loudness < l.level-30 {
		l.quiet += alpha25
	}
	var shape, middle [8]float32
	for i, t := range hearShape {
		for b, w := range t {
			shape[i] += float32(w * logs[b])
			middle[i] += float32(w * 0.5 * (l.peak[b] + l.low[b]))
		}
	}
	steady /= hearBands
	relative /= hearBands
	noise /= hearBands
	if l.count < 10 {
		relative = 0.5
	}
	s.activity = noise + float32((1-noise)*relative)
	s.tonality = max(most/9, 0.8*l.tonality)
	l.tonality = s.tonality
	s.slope = slope / 64
	l.at = (l.at + 1) % hearFrames
	l.count = min(l.count+1, 10000)
	s.count = l.count

	var f [25]float32
	m := &l.shapes
	for i := range 4 {
		f[i] = float32(-0.12299*(shape[i]+m[3][i])) + float32(0.49195*(m[0][i]+m[2][i])) + float32(0.69693*m[1][i]) - float32(1.4349*l.average[i])
		l.average[i] = float32((1-alpha)*l.average[i]) + float32(alpha*shape[i])
		f[4+i] = float32(0.63246*(shape[i]-m[3][i])) + float32(0.31623*(m[0][i]-m[2][i]))
	}
	for i := range 3 {
		f[8+i] = float32(0.53452*(shape[i]+m[3][i])) - float32(0.26726*(m[0][i]+m[2][i])) - float32(0.53452*m[1][i])
	}
	if l.count > 5 {
		for i := range l.spread {
			l.spread[i] = float32((1-alpha)*l.spread[i]) + float32(float32(alpha*f[i])*f[i])
		}
	}
	for i := range 4 {
		f[i] = shape[i] - middle[i]
	}
	m[3], m[2], m[1], m[0] = m[2], m[1], m[0], shape
	for i, b := range [9]float32{5.684947, 3.475288, 1.770634, 1.599784, 3.773215, 2.163313, 1.260756, 1.116868, 1.918795} {
		f[11+i] = root(l.spread[i]) - b
	}
	f[18] = variety - 0.78
	f[20] = s.tonality - 0.154723
	f[21] = s.activity - 0.724643
	f[22] = steady - 0.743717
	f[23] = s.slope + 0.069216
	f[24] = l.quiet - 0.067930
	s.music, s.active = l.think(&f)
	s.valid = true
	l.bandwidth = s.bandwidth
	l.sounds = append(l.sounds, s)
}

// findBandwidth returns how many bands are not empty, and how much of the sound is below
// 6.4 kHz.
func (l *listener) findBandwidth(energies *[hearBands]float32, alpha float32) (bandwidth int, pitch float32) {
	var masked [hearBands + 1]bool
	var mask, most, below, above float32
	noise := 5.7e-4 / float32(int(1)<<uint(max(0, l.depth-8)))
	noise *= noise
	border := func(wide bool) float32 {
		if wide {
			return 0.01
		}
		return 0.05
	}
	for b, e := range energies {
		most = max(most, e)
		if hearEdges[b] < 64 {
			below += e
		} else {
			above += e
		}
		l.mean[b] = max(float32((1-alpha)*l.mean[b]), e)
		w := noise * float32(hearEdges[b+1]-hearEdges[b])
		if e*1e9 > most && (max(e, l.mean[b]) > 3*w || e > w) {
			bandwidth = b + 1
		}
		masked[b] = e < border(l.bandwidth >= b+1)*mask
		mask = max(0.05*mask, e)
	}
	// Above 12 kHz, there is only the energy.
	e := l.high * (1. / (60 * 60))
	ratio := float32(30)
	if l.bandwidth == 20 {
		ratio = 10
	}
	above += e
	l.mean[hearBands] = max(float32((1-alpha)*l.mean[hearBands]), e)
	w := ratio * noise * 160
	if max(e, l.mean[hearBands]) > 3*w || e > w {
		bandwidth = 20
	}
	masked[hearBands] = e < border(l.bandwidth == 20)*mask
	pitch = 1
	if above > below {
		pitch = below / above
	}
	if bandwidth == 20 && masked[hearBands] {
		bandwidth -= 2
	} else if bandwidth > 0 && bandwidth <= hearBands && masked[bandwidth-1] {
		bandwidth--
	}
	if l.count <= 2 {
		bandwidth = 20
	}
	return bandwidth, pitch
}

func squash(x float32) float32 {
	y := float32(x * x)
	num := float32((float32(0.60863042*y)+96.39235687)*y) + 952.52801514
	den := float32((float32(11.88600922*y)+413.36801147)*y) + 952.72399902
	return clamp(float32(num*x)/den, -1, 1)
}

func gate(x float32) float32 { return 0.5 + 0.5*squash(0.5*x) }

// accumulate adds the inputs times their weights to out. The weights of each input are
// stride apart.
func accumulateGo(out, weights []float32, stride int, in []float32) {
	for j, x := range in {
		w := weights[j*stride:][:len(out)]
		for i, v := range w {
			out[i] += float32(v * x)
		}
	}
}

// The weights as floating point numbers.
var (
	listenWeights0 = floats(hearWeights0[:])
	listenWeights1 = floats(hearWeights1[:])
	listenRecur1   = floats(hearRecur1[:])
	listenWeights2 = floats(hearWeights2[:])
)

func floats(x []int8) []float32 {
	t := make([]float32, len(x))
	for i, v := range x {
		t[i] = float32(v)
	}
	return t
}

// think runs the network: two dense layers with a recurrent one between them.
func (l *listener) think(f *[25]float32) (music, active float32) {
	const scale = 1. / 128
	load := func(dst []float32, bias []int8) {
		for i := range dst {
			dst[i] = float32(bias[i])
		}
	}
	var a [32]float32
	load(a[:], hearBias0[:])
	accumulate(a[:], listenWeights0[:], 32, f[:])
	for i, v := range a {
		a[i] = squash(scale * v)
	}
	const n = 24
	var z, r, h, t [n]float32
	load(z[:], hearBias1[:])
	accumulate(z[:], listenWeights1[:], 3*n, a[:])
	accumulate(z[:], listenRecur1[:], 3*n, l.state[:])
	load(r[:], hearBias1[n:])
	accumulate(r[:], listenWeights1[n:], 3*n, a[:])
	accumulate(r[:], listenRecur1[n:], 3*n, l.state[:])
	for i, s := range l.state {
		z[i] = gate(scale * z[i])
		t[i] = float32(s * gate(scale*r[i]))
	}
	load(h[:], hearBias1[2*n:])
	accumulate(h[:], listenWeights1[2*n:], 3*n, a[:])
	accumulate(h[:], listenRecur1[2*n:], 3*n, t[:])
	for i, s := range l.state {
		l.state[i] = float32(z[i]*s) + float32((1-z[i])*squash(scale*h[i]))
	}
	var out [2]float32
	load(out[:], hearBias2[:])
	accumulate(out[:], listenWeights2[:], 2, l.state[:])
	return gate(scale * out[0]), gate(scale * out[1])
}

// next returns what is known for the next n samples.
func (l *listener) next(n int) (s sound) {
	at := l.read
	ahead := len(l.sounds) - at
	l.part += n / shortBlock
	l.read += l.part >> 3
	l.part &= 7
	if len(l.sounds) == 0 {
		return s
	}
	if n > 960 && ahead > 0 {
		at++
	}
	at = min(at, len(l.sounds)-1)
	s = l.sounds[at]
	if !s.valid {
		return s
	}
	most, sum, count := s.tonality, s.tonality, float32(1)
	span := 6
	for i := at + 1; i < min(at+4, len(l.sounds)); i++ {
		t := &l.sounds[i]
		most = max(most, t.tonality)
		sum += t.tonality
		count++
		s.bandwidth = max(s.bandwidth, t.bandwidth)
		span--
	}
	for i := at - 1; i >= max(0, at-span); i-- {
		s.bandwidth = max(s.bandwidth, l.sounds[i].bandwidth)
	}
	s.tonality = max(sum/count, most-0.2)

	// Find the borders for a change now to be better than one later, which should not
	// happen while there is something to hear.
	m, v := at, at
	if ahead > 15 {
		m, v = at+5, at+1
	}
	const penalty = 10
	low, high := float32(1), float32(0)
	active := l.sounds[v].active
	weight := max(0.1, active)
	music := float32(weight * l.sounds[m].music)
	for m, v = m+1, v+1; m < len(l.sounds); m, v = m+1, v+1 {
		a := l.sounds[v].active
		low = min(low, (music-float32(penalty*(active-a)))/weight)
		high = max(high, (music+float32(penalty*(active-a)))/weight)
		w := max(0.1, a)
		weight += w
		music += float32(w * l.sounds[m].music)
	}
	s.music = music / weight
	low = max(0, min(low, s.music))
	high = min(1, max(high, s.music))
	if ahead < 10 {
		// There is not much to look at, so use what was before.
		a, b := low, high
		for i := at - 1; i >= max(0, at-min(l.sounds[len(l.sounds)-1].count-1, 15)); i-- {
			a = min(a, l.sounds[i].music)
			b = max(b, l.sounds[i].music)
		}
		a = max(0, a-0.1*active)
		b = min(1, b+0.1*active)
		k := 1 - 0.1*float32(ahead)
		low += float32(k * (a - low))
		high += float32(k * (b - high))
	}
	s.musicLow, s.musicHigh = low, high
	return s
}
