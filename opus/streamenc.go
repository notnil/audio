package opus

import "math"

// Bandwidths. A band has everything below 4, 6, 8, 12 or 20 kHz.
const (
	narrow = iota
	medium
	wide
	superWide
	full
)

// settings say how a stream is encoded.
type settings struct {
	speech   bool // rather keep words clear than everything the same
	fast     bool // no delay but that of the transform codec
	bitrate  int  // per second
	constant bool
	bounded  bool // not many more bits for a while
	effort   int
	loss     int  // percent
	copies   bool // of speech, for packets that get lost
	dtx      bool // hardly any packets while it is quiet
	low      bool // only has low frequencies

	mode     int  // 0 for any
	channels int  // 0 for any
	band     int  // -1 for any
	ahead    bool // the listener gets the samples in advance
	voice    int  // probability in 1/128, or -1
	depth    int
}

const (
	encoderDelay = 192 // samples, for the speech codec to catch up
	encoderPast  = 480
)

// streamEncoder encodes one or two channels. It chooses the codec, bandwidth and number
// of channels for each packet as libopus does.
type streamEncoder struct {
	settings
	in       int // channels
	talk     speechEncoder
	music    *celtEncoder
	listener *listener

	coded      int // channels of the stream
	last       int // the same for the last packet
	mode       int
	lastMode   int
	band       int
	wantedBand int
	heard      int // bandwidth, or -1
	fresh      bool
	copying    bool
	toMono     bool
	canChange  bool // the bandwidth of speech, unheard
	settled    bool // speech has all up to 8 kHz
	switchNow  bool // the speech codec may change its rate
	switched   bool // it has just done so
	more       bool // frames of the packet to come
	skipped    bool // the last packet was left out
	resting    bool
	still      int // half ms without a sound
	ratio      int // of speech, percent, or -1
	peak       float32
	cutoff     int32
	filter     [2][2]float32
	fade       float32 // of high frequencies
	width      int32   // of the stereo image
	stereo     stereoWidth
	delay      [2][encoderPast]float32
	pcm        [2][encoderDelay + 2880]float32
	check      uint32
	buf        [maxBytes + 1]byte
	packets    [6][maxBytes + 1]byte
}

func newStreamEncoder(channels int, o settings) *streamEncoder {
	s := &streamEncoder{settings: o, in: channels, music: newCELTEncoder(channels), listener: newListener(o.depth)}
	s.music.effort, s.music.depth, s.music.losses = o.effort, o.depth, o.loss
	s.talk.reset()
	s.talk.channels = 0
	s.coded = channels
	s.mode = modeHybrid
	s.band, s.wantedBand = full, full
	s.fresh = true
	s.ratio = -1
	s.cutoff = (logarithm(60<<16) - 16<<7) << 8
	s.fade = 1
	s.width = 1 << 14
	return s
}

func perSecond(bits, n int) int { return bits * (6 * Rate / n) / 6 }

func perFrame(rate, n int) int { return rate * 6 / (6 * Rate / n) }

// equivalent returns the bitrate that is as good with packets of 20 ms, a variable
// bitrate and the greatest effort.
func (s *streamEncoder) equivalent(rate, channels, n, mode int) int {
	frames := Rate / n
	if frames > 50 {
		rate -= (40*channels + 20) * (frames - 50)
	}
	if s.constant {
		rate -= rate / 12
	}
	rate = rate * (90 + s.effort) / 100
	switch mode {
	case modeSpeech, modeHybrid:
		if s.effort < 2 {
			rate = rate * 4 / 5
		}
		rate -= rate * s.loss / (6*s.loss + 10)
	case modeMusic:
		if s.effort < 5 {
			rate = rate * 9 / 10
		}
	default:
		rate -= rate * s.loss / (12*s.loss + 20)
	}
	return rate
}

// speechShare returns how much of the bitrate the speech codec gets if there are two.
func (s *streamEncoder) speechShare(rate, band, n int) int {
	table := [...][3]int{
		{0, 0, 0}, {12000, 10000, 11000}, {16000, 13500, 15000}, {20000, 16000, 18000},
		{24000, 18000, 21000}, {32000, 22000, 28000}, {64000, 38000, 50000},
	}
	rate /= s.coded
	column := 1 + oneIf(s.copying)
	i := 1
	for i < len(table) && table[i][0] <= rate {
		i++
	}
	share := 0
	if i == len(table) {
		share = table[i-1][column] + (rate-table[i-1][0])/2
	} else {
		a, b := &table[i-1], &table[i]
		share = (a[column]*(b[0]-rate) + b[column]*(rate-a[0])) / (b[0] - a[0])
	}
	if s.constant {
		share += 100
	}
	if band == superWide {
		share += 300
	}
	share *= s.coded
	if s.coded == 2 && rate >= 12000 {
		share -= 1000
	}
	return share
}

// bridge returns the size of the frame that hides a change between the codecs, or zero
// if there is no room for it.
func (s *streamEncoder) bridge(most, frames int) int {
	base := 40*s.coded + 20
	n := 3 * (s.bitrate + base*(200-frames)) / 2 / 1600
	n = min(n, ((most*8-2*base)*240/(240+48000/frames)+base)/8)
	if n <= 4+8*s.coded {
		return 0
	}
	return min(257, n)
}

// decideCopies tells if there are enough bits for copies of the last packet. If many
// packets get lost, it lowers the bandwidth for that.
func (s *streamEncoder) decideCopies(rate int) bool {
	if !s.copies || s.loss == 0 || s.mode == modeMusic {
		return false
	}
	for band := s.band; band >= narrow; band-- {
		least := [...]int{12000, 14000, 16000, 20000, 22000}[band]
		if s.copying {
			least -= 1000
		} else {
			least += 1000
		}
		least = int(mulWB(int32(least*(125-min(s.loss, 25))), 655))
		if rate > least {
			s.band = band
			return true
		}
		if s.loss <= 5 {
			break
		}
	}
	return false
}

// stereoWidth measures how different the channels are.
type stereoWidth struct {
	xx, xy, yy   float32
	smooth, most float32
}

func (w *stereoWidth) add(x, y []float32) float32 {
	frames := Rate / len(x)
	alpha := 25 / float32(max(50, frames))
	var xx, xy, yy float32
	for len(x) >= 4 && len(y) >= 4 {
		xx += float32(x[0]*x[0]) + float32(x[1]*x[1]) + float32(x[2]*x[2]) + float32(x[3]*x[3])
		xy += float32(x[0]*y[0]) + float32(x[1]*y[1]) + float32(x[2]*y[2]) + float32(x[3]*y[3])
		yy += float32(y[0]*y[0]) + float32(y[1]*y[1]) + float32(y[2]*y[2]) + float32(y[3]*y[3])
		x, y = x[4:], y[4:]
	}
	if !(xx < 1e9 && yy < 1e9) {
		xx, xy, yy = 0, 0, 0
	}
	w.xx = max(0, w.xx+float32(alpha*(xx-w.xx)))
	w.xy = max(0, float32((1-alpha)*w.xy)+float32(alpha*xy))
	w.yy = max(0, w.yy+float32(alpha*(yy-w.yy)))
	if max(w.xx, w.yy) > 8e-4 {
		a, b := root(w.xx), root(w.yy)
		c, d := root(a), root(b)
		w.xy = min(w.xy, a*b)
		similar := w.xy / (1e-15 + float32(a*b))
		louder := absolute(c-d) / (1e-15 + c + d)
		now := float32(min(1, root(1-float32(similar*similar))) * louder)
		w.smooth += (now - w.smooth) / float32(frames)
		w.most = max(w.most-0.02/float32(frames), w.smooth)
	}
	return min(1, 20*w.most)
}

// encode encodes n samples into a packet of at most some bytes, which it adds to dst.
// If delimited is set, the packet says where it ends.
func (s *streamEncoder) encode(dst []byte, in [][]float32, n, most int, delimited bool) []byte {
	most = min(most, (maxBytes+1)*6)
	frames := Rate / n
	peak, energy := float32(0), float32(0)
	for _, x := range in {
		peak = max(peak, loudest(x[:n]))
		energy += dot(x[:n], x[:n])
	}
	energy /= float32(n * len(in))
	silent := peak <= 1/float32(int(1)<<uint(s.depth))

	var heard sound
	read, part := s.listener.read, s.listener.part
	if s.effort >= 7 {
		if !s.ahead {
			s.listener.add(in, n)
		}
		read, part = s.listener.read, s.listener.part
		heard = s.listener.next(n)
	}
	if !silent {
		s.ratio = -1
	}
	s.heard = -1
	if heard.valid {
		if s.voice < 0 {
			p := heard.musicLow
			switch s.lastMode {
			case modeNone:
				p = heard.music
			case modeMusic:
				p = heard.musicHigh
			}
			s.ratio = int(math.Floor(0.5 + float64(100*(1-p))))
		}
		s.heard = full
		for i, b := range [...]int{12, 14, 16, 18} {
			if heard.bandwidth <= b {
				s.heard = i
				break
			}
		}
	}
	if (!heard.valid || heard.active > 0.1) && !silent {
		s.peak = max(0.999*s.peak, energy)
	}
	width := float32(0)
	if s.in == 2 && s.channels != 1 {
		width = s.stereo.add(in[0][:n], in[1][:n])
	}

	wanted := s.bitrate
	defer func() { s.bitrate = wanted }()
	s.bitrate = min(s.bitrate, perSecond(most*8, n))
	if s.constant {
		size := min((perFrame(s.bitrate, n)+4)/8, most)
		s.bitrate = perSecond(size*8, n)
		most = max(1, size)
	}
	if most < 3 || s.bitrate < 3*frames*8 || frames < 50 && (most*frames < 300 || s.bitrate < 2400) {
		return s.nothing(dst, n, most, delimited)
	}

	rate := s.equivalent(s.bitrate, s.in, n, modeNone)
	voice := 48
	switch {
	case s.voice >= 0:
		voice = s.voice
	case s.ratio >= 0:
		voice = s.ratio * 327 >> 8
		if !s.speech {
			voice = min(voice, 115)
		}
	case s.speech:
		voice = 115
	}
	between := func(music, speech int) int { return music + voice*voice*(speech-music)>>14 }

	if s.in == 2 {
		if s.channels != 0 {
			s.coded = s.channels
		} else {
			least := between(17000, 19000) + 1000
			if s.coded == 2 {
				least -= 2000
			}
			s.coded = 1 + oneIf(rate > least)
		}
	}
	rate = s.equivalent(s.bitrate, s.coded, n, modeNone)
	speechDTX := s.dtx && !heard.valid && !silent

	switch {
	case s.fast:
		s.mode = modeMusic
	case s.settings.mode != 0:
		s.mode = s.settings.mode
	default:
		least := between(10000, int(float32((1-width)*64000)+float32(width*44000)))
		if s.speech {
			least += 8000
		}
		if s.lastMode == modeMusic {
			least -= 4000
		} else if s.lastMode != 0 {
			least += 4000
		}
		s.mode = modeSpeech
		if rate >= least {
			s.mode = modeMusic
		}
		if s.copies && s.loss > (128-voice)>>4 || speechDTX && voice > 100 {
			s.mode = modeSpeech
		}
		if s.lastMode != 0 && s.resting {
			s.mode = modeSpeech
			if s.lastMode == modeMusic {
				s.mode = modeMusic
			}
		}
		least = 6000
		if frames > 50 {
			least = 9000
		}
		if most < perFrame(least, n)/8 {
			s.mode = modeMusic
		}
	}
	if n < 480 || s.low {
		s.mode = modeMusic
	}

	// A change of the codec needs a frame of the transform codec to hide it.
	f := frameOptions{most: most, sound: heard, silent: silent, dtx: speechDTX}
	if s.lastMode != 0 && (s.mode == modeMusic) != (s.lastMode == modeMusic) {
		f.bridge = true
		f.toSpeech = s.mode != modeMusic
		if !f.toSpeech {
			if n >= 480 && s.bridge(most, frames) != 0 {
				s.mode = s.lastMode
				f.toMusic = true
			} else {
				f.bridge = false
			}
		}
	}
	if s.coded == 1 && s.last == 2 && !s.toMono && s.mode != modeMusic && s.lastMode != modeMusic {
		s.toMono = true // the speech codec needs a packet for that
		s.coded = 2
	} else {
		s.toMono = false
	}
	rate = s.equivalent(s.bitrate, s.coded, n, s.mode)
	if s.mode != modeMusic && s.lastMode == modeMusic {
		s.talk.reset()
		s.talk.channels = 0
		f.prepare = refresh
	}
	s.chooseBand(rate, between, perSecond(most*8, n))
	s.copying = s.decideCopies(rate)
	if s.mode == modeMusic && s.band == medium {
		s.band = wide
	}
	if s.low {
		s.band = narrow
	}
	if s.mode == modeSpeech && s.band > wide {
		s.mode = modeHybrid
	}
	if s.mode == modeHybrid && s.band <= wide {
		s.mode = modeSpeech
	}
	if s.mode == modeHybrid && s.bitrate-s.speechShare(s.bitrate, s.band, n) <= 500 {
		s.mode, s.band = modeSpeech, wide
	}
	f.rate = rate

	step := n
	if n > 960 && s.mode != modeSpeech || n > 2880 {
		step = 960
		if s.mode == modeSpeech && n == 3840 {
			step = 1920
		} else if s.mode == modeSpeech && n == 5760 {
			step = 2880
		}
	}
	if step == n {
		s.more = false
		p := s.frame(s.buf[:], in, n, &f)
		return pack(dst, p[0], [][]byte{p[1:]}, most, s.constant && len(p) > 1, delimited)
	}

	// Several packets become one.
	count := n / step
	s.listener.read, s.listener.part = read, part
	overhead := 3
	if count > 2 {
		overhead = 2 + (count-1)*2
	}
	left := count + most - overhead
	each := min(perFrame(s.bitrate, step)/8, left/count)
	toMono, forced := s.toMono, s.channels
	if toMono {
		s.channels = 1
	} else {
		s.last = s.coded
	}
	var parts [6][]byte
	left0 := left
	skipped := 0
	for i := range count {
		g := f
		s.toMono = false
		s.more = i < count-1
		g.toMusic = f.toMusic && !s.more
		g.bridge = f.bridge && (g.toMusic || !f.toMusic && i == 0)
		g.most = min(each, left0)
		var x [2][]float32
		for j := range in {
			x[j] = in[j][i*step : (i+1)*step]
		}
		g.silent = true
		for _, x := range x[:len(in)] {
			for _, v := range x {
				g.silent = g.silent && absolute(v) <= 1/float32(int(1)<<uint(s.depth))
			}
		}
		if s.effort >= 7 {
			g.sound = s.listener.next(step)
		}
		p := s.frame(s.packets[i][:], x[:len(in)], step, &g)
		if len(p) == 1 {
			skipped++
		}
		parts[i] = p
		left0 -= len(p)
	}
	s.toMono, s.channels = toMono, forced
	head := parts[0][0]
	for i := range count {
		parts[i] = parts[i][1:]
	}
	return pack(dst, head, parts[:count], most, s.constant && skipped != count, delimited)
}

// chooseBand chooses the bandwidth.
func (s *streamEncoder) chooseBand(rate int, between func(music, speech int) int, limit int) {
	if s.mode == modeMusic || s.fresh || s.canChange {
		band := full
		for ; band > narrow; band-- {
			least := [...]int{0, between(9000, 9000), between(9000, 9000), between(11000, 13500), between(12000, 14000)}[band]
			slack := [...]int{0, 700, 700, 1000, 2000}[band]
			if !s.fresh {
				if s.wantedBand >= band {
					least -= slack
				} else {
					least += slack
				}
			}
			if rate >= least {
				break
			}
		}
		if band == medium {
			band = wide
		}
		s.band, s.wantedBand = band, band
		if !s.fresh && s.mode != modeMusic && !s.settled {
			s.band = min(s.band, wide)
		}
	}
	if s.settings.band >= 0 {
		s.band = s.settings.band
	}
	if s.mode != modeMusic && limit < 15000 {
		s.band = min(s.band, wide)
	}
	if s.heard >= 0 && s.settings.band < 0 {
		least := full
		switch {
		case rate <= 18000*s.coded && s.mode == modeMusic:
			least = narrow
		case rate <= 24000*s.coded && s.mode == modeMusic:
			least = medium
		case rate <= 30000*s.coded:
			least = wide
		case rate <= 44000*s.coded:
			least = superWide
		}
		s.band = min(s.band, max(s.heard, least))
	}
}

// head returns the first byte of a packet.
func head(mode, n, band, channels int) byte {
	k := 0
	for 120<<k < n {
		k++
	}
	b := 0
	switch mode {
	case modeSpeech:
		b = band<<5 | (k-2)<<3
	case modeMusic:
		b = 0x80 | max(band-medium, 0)<<5 | k<<3
	default:
		b = 0x60 | (band-superWide)<<4 | (k-2)<<3
	}
	return byte(b | (channels-1)<<2)
}

// nothing makes a packet that lets the decoder make something up, for lack of space.
func (s *streamEncoder) nothing(dst []byte, n, most int, delimited bool) []byte {
	mode, band, count := s.mode, s.band, 1
	if n < 480 {
		mode = modeMusic
	}
	if n > 2880 || n > 960 && mode != modeSpeech {
		count = n / 960
		if mode == modeSpeech && n == 3840 {
			count = 2
		} else if mode == modeSpeech && n == 5760 {
			count = 2
		}
		n /= count
	}
	switch {
	case mode == modeSpeech:
		band = min(band, wide)
	case mode == modeMusic && band == medium:
		band = narrow
	case mode == modeHybrid:
		band = max(band, superWide)
	}
	s.check = 0
	var none [6][]byte
	return pack(dst, head(mode, n, band, s.coded), none[:count], max(most, 2), s.constant, delimited)
}

// pack makes a packet of frames. If fill is set, it is as large as room.
func pack(dst []byte, head byte, frames [][]byte, room int, fill, delimited bool) []byte {
	count := len(frames)
	last := frames[count-1]
	same, sum := true, 0
	for _, f := range frames {
		same = same && len(f) == len(last)
		sum += len(f)
	}
	extra := 0
	if delimited {
		extra = 1 + oneIf(len(last) >= 252)
	}
	sizes := 0
	if !same {
		for _, f := range frames[:count-1] {
			sizes += 1 + oneIf(len(f) >= 252)
		}
	}
	head &^= 3
	total := 1 + sum + sizes + extra
	fill = fill && total < room
	switch {
	case count > 2 || fill:
		total++
		k := byte(count)
		if !same {
			k |= 0x80
		}
		padding := 0
		if fill {
			padding = room - total
		}
		if padding > 0 {
			k |= 0x40
		}
		dst = append(dst, head|3, k)
		if padding > 0 {
			more := (padding - 1) / 255 // each stands for 254 zeros and itself
			for range more {
				dst = append(dst, 255)
			}
			dst = append(dst, byte(padding-1-255*more))
			padding -= 1 + more
		}
		for i := range frames[:count-1] {
			if !same {
				dst = appendSize(dst, len(frames[i]))
			}
		}
		if delimited {
			dst = appendSize(dst, len(last))
		}
		for _, f := range frames {
			dst = append(dst, f...)
		}
		return append(dst, make([]byte, padding)...)
	case count == 1:
		dst = append(dst, head)
	case same:
		dst = append(dst, head|1)
	default:
		dst = appendSize(append(dst, head|2), len(frames[0]))
	}
	if delimited {
		dst = appendSize(dst, len(last))
	}
	for _, f := range frames {
		dst = append(dst, f...)
	}
	return dst
}

func appendSize(dst []byte, n int) []byte {
	if n < 252 {
		return append(dst, byte(n))
	}
	first := 252 + n&3
	return append(dst, byte(first), byte((n-first)>>2))
}

// frameOptions say how one frame is encoded.
type frameOptions struct {
	most     int // bytes
	rate     int // equivalent
	sound    sound
	silent   bool
	dtx      bool // of the speech codec
	bridge   bool // a frame of the transform codec hides a change
	toSpeech bool
	toMusic  bool
	prepare  int // the speech codec
}

// fadeGain multiplies x by a gain that goes from a to b.
func fadeGain(x []float32, a, b float32) {
	for i := range window {
		w := window[i] * window[i]
		x[i] *= float32(w*b) + float32((1-w)*a)
	}
	for i := len(window); i < len(x); i++ {
		x[i] *= b
	}
}

// fadeWidth makes the channels more alike.
func fadeWidth(x, y []float32, a, b float32) {
	a, b = 1-a, 1-b
	for i := range x {
		g := b
		if i < len(window) {
			w := window[i] * window[i]
			g = float32(w*b) + float32((1-w)*a)
		}
		d := float32(g * (0.5 * (x[i] - y[i])))
		x[i] -= d
		y[i] += d
	}
}

// highpass filters what is below the cutoff frequency, in Hz.
func (s *streamEncoder) highpass(dst, x []float32, channel int, cutoff int32) {
	fc := mulBB(2471, cutoff) / 48
	r := 1<<28 - 471*fc
	r22 := r >> 6
	const k = 1. / (1 << 28)
	b0, b1 := float32(r)*k, float32(-r<<1)*k
	a0 := float32(mulWW(r22, mulWW(fc, fc)-2<<22)) * k
	a1 := float32(mulWW(r22, r22)) * k
	s0, s1 := s.filter[channel][0], s.filter[channel][1]
	for i, v := range x {
		y := s0 + float32(b0*v)
		s0 = s1 - float32(y*a0) + float32(b1*v)
		s1 = -float32(y*a1) + float32(b0*v) + 1e-30
		dst[i] = y
	}
	s.filter[channel] = [2]float32{s0, s1}
}

// centre removes frequencies below 3 Hz.
func (s *streamEncoder) centre(dst, x []float32, channel int) {
	const hz = 3
	k := float32(float32(6.3)*hz) / Rate
	m := s.filter[channel][0]
	for len(x) > 0 {
		// What is remembered for each sample, from the one before on.
		n := min(len(x), maxFrame)
		var in, low [maxFrame + 16]float32
		copy(in[8:], x[:n])
		low[7] = m
		leak(low[8:][:(n+7)&^7], in[:], 1-k, k, m)
		subtract(dst[:n], x[:n], low[7:])
		m = low[7+n]
		dst, x = dst[n:], x[n:]
	}
	if absolute(m) < 1e-12 {
		m = 0 // no denormal numbers after silence, as they are slow
	}
	s.filter[channel][0] = m
}

// remember keeps the end of the frame.
func (s *streamEncoder) remember(n, delay int) {
	for j := range s.in {
		d, x := s.delay[j][:], s.pcm[j][:n+delay]
		if keep := encoderPast - len(x); keep > 0 {
			copy(d, d[n:n+keep])
			copy(d[keep:], x)
		} else {
			copy(d, x[len(x)-encoderPast:])
		}
	}
}

// frame encodes a frame into buf, with a head for a packet of its own. The result has
// one byte if there is nothing to send.
func (s *streamEncoder) frame(buf []byte, in [][]float32, n int, o *frameOptions) []byte {
	most := min(o.most, maxBytes+1)
	frames := Rate / n
	band := s.band
	delay := encoderDelay
	if s.fast {
		delay = 0
	}
	s.check = 0

	// Is there something to hear?
	known := unknown
	loud := func() bool {
		sum := float32(0)
		for _, x := range in {
			sum += dot(x[:n], x[:n])
		}
		return s.peak < 316.23*sum/float32(n*len(in))
	}
	if o.silent {
		known = silence
	} else if o.sound.valid {
		known = oneIf(o.sound.active >= 0.1 || loud())
	} else if s.mode == modeMusic {
		half := float32(0)
		for _, x := range in {
			half += dot(x[:n], x[:n])
		}
		known = oneIf(s.peak < 316.23*(0.5*(half/float32(n*len(in)))))
	}

	bridge, toSpeech, prepare := o.bridge, o.toSpeech, o.prepare
	if s.switched {
		bridge, toSpeech, prepare = true, true, rejoin
		s.switched = false
	}
	extra := 0 // bytes for the bridge
	if s.mode == modeMusic {
		bridge = false
	}
	if bridge {
		extra = s.bridge(most, frames)
		bridge = extra > 0
	}
	bits := min(8*(most-extra), perFrame(s.bitrate, n)) - 8

	data := buf[1:]
	var e rangeEncoder
	e.init(data[:min(o.most-1, maxBytes)])

	cutoff := (logarithm(60<<16) - 16<<7) << 8
	if s.mode != modeMusic {
		cutoff = s.talk.voices[0].cutoff
	}
	s.cutoff += mulWB(cutoff-s.cutoff, 983)
	var pcm, now [2][]float32
	for j, x := range in {
		pcm[j] = s.pcm[j][:n+delay]
		copy(pcm[j], s.delay[j][encoderPast-delay:])
		now[j] = pcm[j][delay:]
		if s.speech {
			s.highpass(now[j], x[:n], j, power(s.cutoff>>8))
		} else {
			s.centre(now[j], x[:n], j)
		}
	}
	sum := float32(0)
	for _, x := range now[:s.in] {
		sum += dot(x, x)
	}
	if !(sum < 1e9) {
		for j := range s.in {
			clear(now[j])
			s.filter[j] = [2]float32{}
		}
	}

	fade, share := float32(1), 0 // of the bitrate for speech
	voice := &s.talk.voices[0]
	if s.mode != modeMusic {
		total := perSecond(bits, n)
		q := speechOptions{channels: s.coded, least: 8, most: 16, ms: n / 48, effort: s.effort,
			loss: int32(s.loss), copies: s.copying, dtx: o.dtx, switchNow: s.switchNow, toMono: s.toMono}
		speech := total
		if s.mode == modeHybrid {
			speech = s.speechShare(total, band, n)
			fade = 1 - exp2(float32(speech-total)*(1./1024))
			q.least = 16
		}
		q.wanted = [...]int{8, 12, 16, 16, 16}[band]
		if s.mode == modeSpeech {
			limit := perSecond(most*8, n)
			if frames > 50 {
				limit = limit * 2 / 3
			}
			if limit < 8000 {
				q.most, q.wanted = 12, min(12, q.wanted)
			}
			if limit < 7000 {
				q.most, q.wanted = 8, min(8, q.wanted)
			}
		}
		q.constant = s.constant
		q.maxBits = (most - 1) * 8
		if bridge && extra >= 2 {
			q.maxBits -= extra*8 + 1
			if s.mode == modeHybrid {
				q.maxBits -= 20
			}
		}
		if s.mode == modeHybrid {
			if s.constant {
				// The transform codec makes up for it.
				other := int(int16(max(0, q.maxBits-speech*n/Rate)))
				q.maxBits = max(0, q.maxBits-other*3/4)
				q.constant = false
			} else {
				q.maxBits = perFrame(s.speechShare(q.maxBits*Rate/n, band, n), n)
			}
		}
		q.bits = int32(speech)
		share = speech

		if prepare != goOn {
			at := encoderPast - encoderDelay - quarter
			var past [2][]float32
			for j := range s.in {
				past[j] = s.delay[j][:]
				fadeGain(past[j][at:at+quarter], 0, 1)
				clear(past[j][:at])
			}
			s.talk.prepare(past[:s.in], q, prepare, known)
			q.switchNow, s.switchNow = false, false
		}
		size, ready := s.talk.encode(&e, now[:s.in], &q, known)
		s.canChange = s.talk.canSwitch
		s.settled = voice.rate == 16 && voice.lowpass.mode == 0
		if s.mode == modeSpeech {
			band = (voice.rate - 8) / 4
		}
		s.switchNow = ready && !s.more && !s.resting
		if known == unknown {
			known = oneIf(voice.symbols.kind != silenceOrNoise)
		}
		if size == 0 {
			s.remember(n, delay)
			s.lastMode = modeSpeech
			s.skipped = true
			buf[0] = head(s.mode, n, band, s.coded)
			return buf[:1]
		}
		if s.switchNow {
			extra = s.bridge(most, frames)
			bridge, toSpeech = extra != 0, false
			s.switched = true
		}
	}

	m := s.music
	m.end = [...]int{13, 17, 17, 19, 21}[band]
	m.coded = s.coded
	m.rate = 0
	alone := s.mode != modeSpeech && (s.fresh || s.skipped)
	m.alone = alone
	var before [2][quarter]float32
	changed := s.mode != s.lastMode && s.lastMode != 0
	if s.mode != modeSpeech && changed {
		for j := range s.in {
			copy(before[j][:], s.delay[j][encoderPast-delay-quarter:])
		}
	}
	s.remember(n, delay)
	if s.fade < 1 || fade < 1 {
		for j := range s.in {
			fadeGain(pcm[j][:n], s.fade, fade)
		}
	}
	s.fade = fade
	width := int32(0)
	if s.mode != modeHybrid || s.coded == 1 {
		if o.rate > 32000 {
			width = 1 << 14
		} else if o.rate >= 16000 {
			width = 1<<14 - 2048*int32(32000-o.rate)/int32(o.rate-14000)
		}
	} else if !s.toMono {
		width = s.talk.splitter.smooth
	}
	if s.in == 2 && (s.width < 1<<14 || width < 1<<14) {
		fadeWidth(pcm[0][:n], pcm[1][:n], float32(s.width)*(1./(1<<14)), float32(width)*(1./(1<<14)))
		s.width = width
	}

	if s.mode != modeMusic && e.tell()+17+20*oneIf(s.mode == modeHybrid) <= 8*(most-1) {
		if s.mode == modeHybrid {
			e.flag(bridge, 12)
		}
		if bridge {
			e.flag(toSpeech, 1)
			room := (most - 1) - (e.tell()+7)>>3
			if s.mode == modeHybrid {
				room = (most - 1) - (e.tell()+8+3+7)>>3
			}
			extra = min(257, max(2, min(room, extra)))
			if s.mode == modeHybrid {
				e.uniform(uint32(extra-2), 256)
			}
		}
	} else {
		bridge = false
	}
	if !bridge {
		s.switched = false
		extra = 0
	}
	size := 0
	if s.mode == modeSpeech {
		size = (e.tell() + 7) >> 3
		e.finish()
	} else {
		size = most - 1 - extra
		e.shrink(size)
	}
	if bridge || s.mode != modeSpeech {
		m.sound = o.sound
	}
	if s.mode == modeHybrid {
		m.voiced, m.level = voice.symbols.kind == voiced, offsetOf(&voice.symbols)
	}

	offset := func(x *[2][]float32, at, n int) [][]float32 {
		var y [2][]float32
		for j := range s.in {
			y[j] = x[j][at : at+n]
		}
		return y[:s.in]
	}
	var other uint32
	if bridge && toSpeech {
		m.start, m.variable = 0, false
		m.encode(offset(&pcm, 0, 2*quarter), 2*quarter, data[size:size+extra], nil)
		other = m.seed
		m.reset()
	}
	m.start = 0
	if s.mode == modeHybrid {
		m.start = 17
	}
	if s.mode != modeSpeech {
		m.variable = !s.constant
		if !s.constant {
			m.rate, m.constrained = s.bitrate, s.bounded
			if s.mode == modeHybrid {
				m.rate, m.constrained = max(501, s.bitrate-share), false
			}
		}
		m.alone = alone
		if changed {
			var none [2]byte
			m.reset()
			first := [2][]float32{before[0][:], before[1][:]}
			m.encode(first[:s.in], quarter, none[:], nil)
			m.alone = true
		}
		if e.tell() <= 8*size {
			used := m.encode(offset(&pcm, 0, n), n, data[:size], &e)
			if bridge && toSpeech && s.mode == modeHybrid && used != size {
				copy(data[used:], data[size:size+extra])
			}
			size = used
			s.check = m.seed
		}
	} else {
		s.check = e.size
	}

	if bridge && !toSpeech {
		var none [2]byte
		m.reset()
		m.start, m.alone, m.variable, m.rate = 0, true, false, 0
		m.encode(offset(&pcm, n-3*quarter, quarter), quarter, none[:], nil)
		m.alone = true
		m.encode(offset(&pcm, n-2*quarter, 2*quarter), 2*quarter, data[size:size+extra], nil)
		other = m.seed
	}
	buf[0] = head(s.mode, n, band, s.coded)
	s.check ^= other
	s.lastMode = s.mode
	if o.toMusic {
		s.lastMode = modeMusic
	}
	s.last = s.coded
	s.fresh, s.skipped = false, false

	if s.dtx && !o.dtx {
		if s.rests(known != silence, n) {
			s.skipped = true
			s.check = 0
			return buf[:1]
		}
	} else {
		s.still, s.resting = 0, false
	}
	if e.tell() > (most-1)*8 {
		// It did not fit. The decoder has to make something up.
		buf[1] = 0
		s.check = 0
		size = 1
	} else if s.mode == modeSpeech && !bridge {
		for size > 2 && data[size-1] == 0 {
			size--
		}
	}
	return buf[:1+size+extra]
}

// rests tells if a packet can be left out since it has been quiet for some time.
func (s *streamEncoder) rests(sounds bool, n int) bool {
	const before, longest = 10 * 40, 20 * 40
	skip := false
	if sounds {
		s.still = 0
	} else {
		s.still += n / 24
		if s.still > before {
			if s.still <= before+longest {
				skip = true
			} else {
				s.still = before
			}
		}
	}
	s.resting = s.still >= before
	return skip
}
