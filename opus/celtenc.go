package opus

const (
	longestPeriod = 1024
)

// celtEncoder is the encoder of the transform codec.
type celtEncoder struct {
	channels int // of the input
	coded    int // of the stream
	start    int
	end      int

	rate        int // bits per second, 0 for as many as fit
	variable    bool
	constrained bool // not many more bits for a while
	effort      int  // 0 to 10
	losses      int  // percentage of packets that get lost
	same        bool // channels never have opposite signs
	depth       int  // bits of the samples of the source

	alone bool // the next frame does not need those before
	plain bool // no filter for the pitch

	sound sound // about the frame

	voiced bool  // the speech encoder says so
	level  int32 // its offset for rounding

	celtChoices

	mem     [2][]float32           // of the input: longestPeriod samples before a frame, and it
	in      [2][]float32           // shortBlock samples before a frame, and it
	tail    [2][shortBlock]float32 // the end of in before
	freq    [2][maxFrame]float32   // coefficients
	x       [2][maxFrame]float32   // the same, scaled so that each band has an energy of 1
	loud    [2][bandCount]float32  // the energies, linear
	time    [maxFrame]float32
	tmp     [2 * maxFrame]float32
	scratch [maxFrame + shortBlock]float32

	shapes shapes
}

// celtChoices is what the encoder remembers of the frames before.
type celtChoices struct {
	emphasis  [2]float32
	filter    pitchFilter
	taps      int
	energy    [2][bandCount]float32 // what the decoder has
	missed    [2][bandCount]float32 // the difference to the real one
	delayed   float32               // how much more a frame alone would cost
	peak      float32               // of the end of the frame
	average   float32
	spread    int
	tonal     int
	high      int
	attacks   int // frames in a row with short blocks
	last      int // bands that had bits
	intensity int
	saving    float32 // by coding the channels together

	reservoir int // bits in 1/8
	drift     int
	offset    int
	count     int
	seed      uint32
}

func newCELTEncoder(channels int) *celtEncoder {
	c := &celtEncoder{channels: channels, coded: channels, end: bandCount, effort: 10, depth: 24, variable: true}
	for j := range channels {
		c.mem[j] = make([]float32, longestPeriod+maxFrame)
		c.in[j] = make([]float32, shortBlock+maxFrame)
	}
	c.reset()
	return c
}

func (c *celtEncoder) reset() {
	c.celtChoices = celtChoices{delayed: 1, spread: spreadNormal, tonal: 256}
	c.sound, c.voiced, c.level = sound{}, false, 0
	for j := range c.channels {
		clear(c.mem[j])
		clear(c.tail[j][:])
	}
}

// encode writes a frame of n samples to data, or behind what e has written to it. It
// returns the number of bytes.
func (c *celtEncoder) encode(in [][]float32, n int, data []byte, e *rangeEncoder) int {
	f := &celtFrame{start: c.start, end: c.end, channels: c.coded}
	for shortBlock<<uint(f.size) < n {
		f.size++
	}
	size := uint(f.size)
	hybrid := f.start > 0
	channels := f.channels

	filled, tell := 0, 1
	tell0 := 1
	if e != nil {
		tell, tell0 = e.tell(), e.tellFine()
		filled = (tell + 4) >> 3
	}
	most := min(len(data), maxBytes)
	target := 0 // 1/8 bits for each frame
	room := 0   // bytes that the frame should have
	if c.variable && c.rate > 0 {
		target = c.rate * n / 48000 << 3
		room = target >> 6
	} else {
		if c.rate > 0 {
			b := c.rate * n
			if tell > 1 {
				b += tell * 48000
			}
			most = max(2, min(most, (b+4*48000)/(8*48000)))
			if e != nil {
				e.shrink(most)
			}
		}
		room = most - filled
	}
	overhead := (40*channels + 20) * (400>>size - 50)
	rate := most*8*50<<(3-size) - overhead
	if c.rate > 0 {
		rate = min(rate, c.rate-overhead)
	}
	if e == nil {
		e = new(rangeEncoder)
		e.init(data[:most])
	}
	free := most - filled
	if target > 0 && c.constrained {
		least := 0
		if tell == 1 {
			least = 2
		}
		if m := max(least, (2*target-c.reservoir)>>6); m < free {
			free = m
			most = filled + free
			e.shrink(most)
		}
	}
	all := most * 8

	silence := c.load(in, n)
	if tell == 1 {
		e.flag(silence, 15)
	} else {
		silence = false
	}
	if silence {
		if target > 0 {
			most = min(most, filled+2)
			room, free = most, 2
			all = most * 8
			e.shrink(most)
		}
		tell = all
		e.used += all - e.tell()
	}

	tone, purity := c.findTone(shortBlock + n)
	var strength float32
	var weak bool
	channel := 0
	if c.effort >= 1 {
		f.transient, weak, strength, channel = c.attack(shortBlock+n, tone, purity, hybrid && room < 15 && !c.voiced)
	}
	purity = min(purity, 1-strength)
	filter, code := c.chooseFilter(n, !c.alone && !c.plain && free > 12*channels && !hybrid && !silence && tell+16 <= all, free, strength, tone, purity)
	jump := (filter.gain > 0.4 || c.filter.gain > 0.4) && (!c.sound.valid || c.sound.tonality > 0.3) &&
		(float32(filter.period) > 1.26*float32(c.filter.period) || float32(filter.period) < 0.79*float32(c.filter.period))
	if filter.gain > 0 {
		e.flag(true, 1)
		p := uint32(filter.period + 1)
		octave := uint32(0)
		for p>>(octave+5) != 0 {
			octave++
		}
		e.uniform(octave, 6)
		e.bits(p-16<<octave, 4+int(octave))
		e.bits(uint32(code), 3)
		e.symbol(filter.taps, threeModel[:], 2)
	} else if !hybrid && tell+16 <= all {
		e.flag(false, 1)
	}
	short := f.size > 0 && e.tell()+3 <= all
	noAttack := !short
	f.transient = f.transient && short

	var energy, long [2][bandCount]float32
	second := f.transient && c.effort >= 8
	half := 0.5 * float32(f.size)
	if second {
		c.transform(f, false, n)
		c.measure(f, &long)
		for j := range long {
			for i := range long[j] {
				long[j][i] += half
			}
		}
	}
	c.transform(f, f.transient, n)
	if channels < c.channels {
		channel = 0
	}
	c.measure(f, &energy)
	if !second {
		long = energy
	}
	change := c.follow(f, &energy)
	if short && !f.transient && c.effort >= 5 && !hybrid && c.rises(f, &energy) {
		f.transient = true
		c.transform(f, true, n)
		c.measure(f, &energy)
		for j := range long {
			for i := range long[j] {
				long[j][i] += half
			}
		}
		strength = 0.2
	}
	if short {
		e.flag(f.transient, 3)
	}
	c.normalize(f)

	b := c.weighBands(f, &energy, &long, room, tone, purity)
	selected := 0
	if room >= 15*channels && !hybrid && c.effort >= 2 && purity < 0.98 {
		selected = c.chooseResolution(f, c.x[channel][:], &b, room, strength)
	} else {
		v := 0
		switch {
		case hybrid && weak:
			v = 1
		case hybrid && room < 15 && !c.voiced:
			selected = oneIf(f.transient)
		default:
			v = oneIf(f.transient)
		}
		for i := range f.resolution {
			f.resolution[i] = v
		}
	}

	for j := range channels {
		for i := f.start; i < f.end; i++ {
			// Rather repeat an error than have a gain that changes all the time.
			if absolute(energy[j][i]-c.energy[j][i]) < 2 {
				energy[j][i] -= float32(0.25 * c.missed[j][i])
			}
		}
	}
	missed := c.coarse(f, e, &energy, all, free)
	f.writeResolution(e, selected, all)
	if e.tell()+4 <= all {
		switch {
		case c.effort == 0:
			c.spread = spreadNone
		case hybrid && !f.transient:
			c.spread = spreadStrong
		case hybrid || f.transient || c.effort < 3 || free < 10*channels:
			c.spread = spreadNormal
		default:
			c.spread = c.chooseSpread(f, &b, filter.gain > 0)
		}
		e.symbol(c.spread, spreadModel[:], 5)
	} else {
		c.spread = spreadNormal
	}
	f.spread = c.spread

	limits := f.limits()
	total := all << 3
	var boosts [bandCount]int
	boosted := 0
	log := uint(6)
	for i := f.start; i < f.end; i++ {
		w := channels * bandWidth(i) << size
		step := min(w<<3, max(6<<3, w))
		loop := log
		for k := 0; e.tellFine()+int(loop)<<3 < total-boosted && boosts[i] < limits[i]; k++ {
			more := k < b.steps[i]
			e.flag(more, loop)
			if !more {
				break
			}
			boosts[i] += step
			boosted += step
			loop = 1
		}
		if boosts[i] > 0 {
			log = max(2, log-1)
		}
	}
	if channels == 2 {
		if f.size != 0 {
			f.wish.dual = c.chooseDual(f)
		}
		c.intensity = min(f.end, max(f.start, c.chooseIntensity(rate/1000)))
		f.wish.intensity = c.intensity
	}
	trim := 5
	if e.tellFine()+6<<3 <= total-boosted {
		if hybrid {
			c.saving = 0
		} else {
			trim = c.chooseTrim(f, &energy, strength, rate)
		}
		e.symbol(trim, trimModel[:], 7)
	}
	if target > 0 {
		now := e.tellFine()
		least := (now+boosted+63)>>6 + 2
		if hybrid {
			// Keep room to say that there is a frame between the codecs.
			least = max(least, (tell0+37<<3+boosted+63)>>6)
		}
		most = c.shareOut(f, &b, target, now, least, most, rate, strength, change, silence, jump)
		e.shrink(most)
		all = most * 8
	}

	f.wish.coded = c.last
	f.wish.top = f.end
	if c.sound.valid {
		least := 20
		switch {
		case rate < 32000*channels:
			least = 13
		case rate < 48000*channels:
			least = 16
		case rate < 60000*channels:
			least = 18
		case rate < 80000*channels:
			least = 19
		}
		f.wish.top = max(c.sound.bandwidth, least) + 1
	}
	reserved := f.share(&e.coder, nil, e, all, &boosts, &limits, trim)
	if channels == 2 {
		c.intensity = f.intensity
	}
	if c.last > 0 {
		c.last = min(c.last+1, max(c.last-1, f.coded))
	} else {
		c.last = f.coded
	}
	c.fine(f, e, &missed, all)

	f.total = all<<3 - reserved
	s := &c.shapes
	s.e, s.c, s.same, s.energy, s.seed = e, &e.coder, c.same, &c.loud, c.seed
	s.drop = c.effort < 8 || channels == 1 || f.dual
	s.run(f, &c.x)
	if reserved > 0 {
		e.bit(c.attacks < 2)
	}
	c.late(f, e, &missed, all-e.tell())
	for j := range c.missed {
		for i := range c.missed[j] {
			c.missed[j][i] = clamp(missed[j][i], -0.5, 0.5)
		}
	}
	if silence {
		for j := range channels {
			for i := range c.energy[j] {
				c.energy[j][i] = silent
			}
		}
	}
	c.filter = filter
	if channels == 1 {
		c.energy[1] = c.energy[0]
	}
	for j := range c.energy {
		clear(c.energy[j][:f.start])
		clear(c.energy[j][f.end:])
	}
	if f.transient || noAttack {
		c.attacks++
	} else {
		c.attacks = 0
	}
	c.seed, c.alone = e.size, false
	e.finish()
	return most
}

// load takes the samples of a frame, with its high frequencies raised. It tells if they
// are silent.
func (c *celtEncoder) load(in [][]float32, n int) bool {
	peak, end := c.peak, float32(0)
	for j := range c.channels {
		x := in[j][:n]
		peak = max(peak, loudest(x[:n-shortBlock]))
		end = max(end, loudest(x[n-shortBlock:]))
	}
	peak = max(peak, end)
	c.peak = end
	for j := range c.channels {
		mem := c.mem[j]
		m := c.emphasis[j]
		dst := mem[longestPeriod:][:n]
		if peak <= 2 {
			m = emphasize(dst, in[j][:n], m)
		} else {
			for i, v := range in[j][:n] {
				v = clamp(32768*v, -65536, 65536)
				dst[i] = v - m
				m = float32(emphasis * v)
			}
		}
		c.emphasis[j] = m
		copy(c.in[j], mem[longestPeriod-shortBlock:longestPeriod+n])
	}
	return peak <= 1/float32(int(1)<<uint(c.depth))
}

// transform gets the coefficients of the samples.
func (c *celtEncoder) transform(f *celtFrame, short bool, n int) {
	blocks, size := 1, f.size
	if short {
		blocks, size = 1<<uint(f.size), 0
	}
	m := n / blocks
	k := -2 / float32(m)
	for j := range c.channels {
		freq := c.freq[j][:n]
		for b := range blocks {
			split(c.time[:m], c.in[j][b*m:])
			if blocks == 1 {
				plans[size].Transform(freq, c.time[:m], c.tmp[:2*m])
				scale(freq, k)
				break
			}
			var block [shortBlock]float32
			plans[size].Transform(block[:], c.time[:m], c.tmp[:2*m])
			for i, v := range block {
				freq[(b+i*blocks)%maxFrame] = float32(k * v)
			}
		}
	}
	if f.channels < c.channels {
		x, y := c.freq[0][:n], c.freq[1][:n]
		for i := range x {
			x[i] = 0.5 * (x[i] + y[i])
		}
	}
}

// split is the opposite of join: it folds samples, of which there are shortBlock more,
// into a block.
func split(block, in []float32) {
	const half = shortBlock / 2
	n := len(block)
	first := (*[shortBlock]float32)(in)
	last := (*[shortBlock]float32)(in[n:])
	to0, to1 := (*[half]float32)(block[n-half:]), (*[half]float32)(block)
	for i := range half {
		a, b := window[i], window[shortBlock-1-i]
		to0[i] = float32(b*first[shortBlock-1-i]) - float32(a*first[i])
		to1[half-1-i] = float32(b*last[i]) + float32(a*last[shortBlock-1-i])
	}
	reverse(block[half:n-half], in[shortBlock:n])
}

// measure gets the energies of the bands.
func (c *celtEncoder) measure(f *celtFrame, energy *[2][bandCount]float32) {
	for j := range f.channels {
		for i := range f.end {
			x := c.freq[j][int(bandEdges[i])<<uint(f.size) : int(bandEdges[i+1])<<uint(f.size)]
			c.loud[j][i] = root(1e-27 + dot(x, x))
			energy[j][i] = log2(c.loud[j][i]) - energyMeans[i]
		}
	}
}

func (c *celtEncoder) normalize(f *celtFrame) {
	for j := range f.channels {
		for i := range f.end {
			lo, hi := int(bandEdges[i])<<uint(f.size), int(bandEdges[i+1])<<uint(f.size)
			scaleTo(c.x[j][lo:hi], c.freq[j][lo:hi], 1/(1e-27+c.loud[j][i]))
		}
	}
}

// follow returns how much louder the frame is than those before.
func (c *celtEncoder) follow(f *celtFrame, energy *[2][bandCount]float32) float32 {
	v, sum := float32(-10), float32(0)
	offset := float32(0)
	if f.transient {
		offset = 0.5 * float32(f.size)
	}
	for i := f.start; i < f.end; i++ {
		v = max(v-1, energy[0][i]-offset)
		if f.channels == 2 {
			v = max(v, energy[1][i]-offset)
		}
		sum += v
	}
	change := clamp(sum/float32(f.end-f.start)-c.average, -1.5, 3)
	c.average += float32(0.02 * change)
	return change
}

// coarse writes the energies in steps of 6 dB. It returns what is missing.
func (c *celtEncoder) coarse(f *celtFrame, e *rangeEncoder, energy *[2][bandCount]float32, all, free int) (missed [2][bandCount]float32) {
	bands := f.end - f.start
	twice := c.effort >= 4
	alone := c.alone || !twice && c.delayed > float32(2*f.channels*bands) && free > bands*f.channels
	bias := int(float32(all) * c.delayed * float32(c.losses) / float32(f.channels*512))
	change := float32(0)
	for j := range f.channels {
		for i := f.start; i < f.end; i++ {
			d := energy[j][i] - c.energy[j][i]
			change += float32(d * d)
		}
	}
	change = min(200, change)
	if e.tell()+3 > all {
		twice, alone = false, false
	}
	decay := float32(16)
	if bands > 10 {
		decay = min(decay, 0.125*float32(free))
	}
	before, state := *e, c.energy
	var missed0, energy0 [2][bandCount]float32
	bad0, cost0 := 0, 0
	var saved [maxBytes]byte
	var e0 rangeEncoder
	if twice || alone {
		bad0 = c.coarseOnce(f, e, energy, &missed, true, all, decay)
	}
	if !alone {
		if twice {
			cost0 = e.tellFine()
			missed0, energy0, e0 = missed, c.energy, *e
			copy(saved[:], e.data[before.off:e.off])
			*e, c.energy = before, state
		}
		bad := c.coarseOnce(f, e, energy, &missed, false, all, decay)
		if twice && (bad0 < bad || bad0 == bad && e.tellFine()+bias > cost0) {
			*e, c.energy, missed = e0, energy0, missed0
			copy(e.data[before.off:e.off], saved[:])
			alone = true
		}
	}
	if alone {
		c.delayed = change
	} else {
		w := timeWeights[f.size]
		c.delayed = float32(float32(w*w)*c.delayed) + change
	}
	return missed
}

func (c *celtEncoder) coarseOnce(f *celtFrame, e *rangeEncoder, energy, missed *[2][bandCount]float32, alone bool, all int, decay float32) (bad int) {
	if e.tell()+3 <= all {
		e.flag(alone, 3)
	}
	model := &energyModel[f.size][0]
	time, band := timeWeights[f.size], bandWeights[f.size]
	if alone {
		model, time, band = &energyModel[f.size][1], 0, aloneWeight
	}
	var before [2]float32
	for i := f.start; i < f.end; i++ {
		for j := range f.channels {
			x := energy[j][i]
			last := float32(time * max(-9, c.energy[j][i]))
			d := x - last - before[j]
			v := floor(0.5 + d)
			if low := max(silent, c.energy[j][i]) - decay; v < 0 && x < low {
				v = min(0, v+int(low-x))
			}
			want := v
			tell := e.tell()
			left := all - tell - 3*f.channels*(f.end-i)
			if i != f.start && left < 30 {
				if left < 24 {
					v = min(1, v)
				}
				if left < 16 {
					v = max(-1, v)
				}
			}
			switch left := all - tell; {
			case left >= 15:
				k := 2 * min(i, 20)
				v = int(e.laplace(int32(v), uint32(model[k])<<7, int32(model[k+1])<<6))
			case left >= 2:
				v = max(-1, min(1, v))
				k := 2 * v
				if v < 0 {
					k = 1
				}
				e.symbol(k, threeModel[:], 2)
			case left >= 1:
				v = min(0, v)
				if v < 0 {
					v = -1
				}
				e.flag(v < 0, 1)
			default:
				v = -1
			}
			q := float32(v)
			missed[j][i] = d - q
			bad += max(want-v, v-want)
			c.energy[j][i] = last + before[j] + q
			before[j] += q - float32(band*q)
		}
	}
	return bad
}

func (f *celtFrame) writeResolution(e *rangeEncoder, selected, all int) {
	log, next, table := uint(4), uint(5), 0
	if f.transient {
		log, next, table = 2, 4, 4
	}
	choice := f.size > 0 && e.tell()+int(log)+1 <= all
	if choice {
		all--
	}
	now, changed := 0, 0
	for i := f.start; i < f.end; i++ {
		if e.tell()+int(log) <= all {
			e.flag(f.resolution[i] != now, log)
			now = f.resolution[i]
			changed |= now
		} else {
			f.resolution[i] = now
		}
		log = next
	}
	t := resolutions[f.size][table:]
	if choice && t[changed] != t[2+changed] {
		e.flag(selected != 0, 1)
	} else {
		selected = 0
	}
	for i := f.start; i < f.end; i++ {
		f.resolution[i] = int(t[2*selected+f.resolution[i]])
	}
}

// fine writes more bits of the energies.
func (c *celtEncoder) fine(f *celtFrame, e *rangeEncoder, missed *[2][bandCount]float32, all int) {
	for i := f.start; i < f.end; i++ {
		b := f.fine[i]
		if b <= 0 || e.tell()+f.channels*b > all {
			continue
		}
		steps := 1 << uint(b)
		for j := range f.channels {
			q := max(0, min(steps-1, floor((missed[j][i]+0.5)*float32(steps))))
			e.bits(uint32(q), b)
			v := (float32(q)+0.5)*float32(int(1)<<uint(14-b))/16384 - 0.5
			c.energy[j][i] += v
			missed[j][i] -= v
		}
	}
}

// late uses the bits that are left for the energies.
func (c *celtEncoder) late(f *celtFrame, e *rangeEncoder, missed *[2][bandCount]float32, left int) {
	for _, late := range []bool{false, true} {
		for i := f.start; i < f.end && left >= f.channels; i++ {
			if f.fine[i] >= 8 || f.late[i] != late {
				continue
			}
			for j := range f.channels {
				v := 0.5 * float32(int(1)<<uint(13-f.fine[i])) / 16384
				up := missed[j][i] >= 0
				if !up {
					v = -v
				}
				e.bit(up)
				c.energy[j][i] += v
				missed[j][i] -= v
				left--
			}
		}
	}
}

// shareOut decides about the size of a frame, given the average target.
func (c *celtEncoder) shareOut(f *celtFrame, b *boost, target, now, least, most, rate int, strength, change float32, silence, jump bool) int {
	size := uint(f.size)
	most = min(most, maxBytes>>(3-size))
	hybrid := f.start > 0
	base := target - (40*f.channels+20)<<3
	if hybrid {
		base = max(0, target-(9*f.channels+4)<<3)
	}
	if c.constrained {
		base += c.offset >> (3 - size)
	}
	want := base
	if hybrid {
		if c.level < 100 {
			want += 12 << 3 >> (3 - size)
		} else if c.level > 100 {
			want -= 18 << 3 >> (3 - size)
		}
		want += int((strength - 0.25) * (50 << 3))
		if strength > 0.7 {
			want = max(want, 50<<3)
		}
	} else {
		want = c.demand(f, b, base, rate, strength, change, jump)
	}
	want += now
	n := min(most, max(least, (want+32)>>6))
	delta := want - target
	used := n << 6
	if silence {
		n, used, delta = 2, 2*8<<3, 0
	}
	alpha := float32(0.001)
	if c.count < 970 {
		c.count++
		alpha = 1 / float32(c.count+20)
	}
	if c.constrained {
		c.reservoir += used - target
		c.drift += int(alpha * float32(delta<<(3-size)-c.offset-c.drift))
		c.offset = -c.drift
		if c.reservoir < 0 {
			if !silence {
				n += -c.reservoir / 64
			}
			c.reservoir = 0
		}
	}
	return min(most, n)
}

// demand returns how many bits a frame needs for the same quality as others.
func (c *celtEncoder) demand(f *celtFrame, b *boost, base, rate int, strength, change float32, jump bool) int {
	size := uint(f.size)
	coded := bandCount
	if c.last > 0 {
		coded = c.last
	}
	bins := int(bandEdges[coded]) << size
	want := base
	if c.sound.valid && c.sound.activity < 0.4 {
		want -= int(float32(bins<<3) * (0.4 - c.sound.activity))
	}
	if f.channels == 2 {
		both := min(c.intensity, coded)
		n := int(bandEdges[both]) << size
		bins += n
		n -= both
		most := float32(0.8*float32(n)) / float32(bins)
		want -= int(min(float32(most*float32(want)), float32((min(c.saving, 1)-0.1)*float32(n<<3))))
	}
	want += b.total - 19<<size
	want += int((strength - 0.044) * float32(want))
	if c.sound.valid {
		want += int(float32(bins<<3) * 1.2 * (max(0, c.sound.tonality-0.15) - 0.12))
		if jump {
			want += int(float32(bins<<3) * 0.8)
		}
	}
	deep := int(float32(f.channels*int(bandEdges[bandCount-2])<<size<<3) * b.depth)
	want = min(want, max(deep, want>>2))
	if c.constrained {
		want = base + int(0.67*float32(want-base))
	}
	if strength < 0.2 {
		amount := 0.0000031 * float32(max(0, min(32000, 96000-rate)))
		want += int(float32(change*amount) * float32(want))
	}
	return min(2*base, want)
}
