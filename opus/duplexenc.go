package opus

// speechEncoder encodes packets of the speech codec, with one or two channels.
type speechEncoder struct {
	voices   [2]voiceEncoder
	splitter splitter
	channels int // of the last packet
	noSide   bool

	exceeded   int32 // bits
	copyBits   int32 // of copies, smoothed
	canSwitch  bool  // the sampling rate can change unheard
	cantSwitch int32 // for ms
}

// speechOptions say how a packet is encoded.
type speechOptions struct {
	channels    int
	least, most int // kHz
	wanted      int
	ms          int
	bits        int32 // per second
	maxBits     int
	constant    bool
	effort      int
	loss        int32 // percent
	copies      bool
	dtx         bool
	switchNow   bool // the sampling rate may change with this packet
	toMono      bool // the next packet has one channel
}

func (s *speechEncoder) reset() {
	*s = speechEncoder{channels: 1}
	s.voices[0].reset()
	s.voices[1].reset()
}

// control returns the sampling rate for the next packet. It starts and ends the slow
// changes that hide a new rate. If ready is set, the packet must have a frame of the
// other codec, which hides the change instead.
func (v *voiceEncoder) control(o *speechOptions, canSwitch bool) (rate int, ready bool) {
	l := &v.lowpass
	rate = v.rate
	if rate == 0 {
		rate = l.rate
	}
	if rate == 0 {
		return o.wanted, false
	}
	if rate > o.most || rate < o.least {
		return max(o.most, o.least), false
	}
	if l.frame >= changeFrames {
		l.mode = 0
	}
	if !canSwitch && !o.switchNow {
		return rate, false
	}
	switch {
	case rate > o.wanted:
		if l.mode == 0 {
			l.frame = changeFrames
			l.state = [2]int32{}
		}
		switch {
		case o.switchNow:
			l.mode = 0
			rate -= 4
		case l.frame <= 0:
			ready = true
		default:
			l.mode = -2
		}
	case rate < o.wanted:
		switch {
		case o.switchNow:
			rate += 4
			l.frame = 0
			l.state = [2]int32{}
			l.mode = 1
		case l.mode == 0:
			ready = true
		default:
			l.mode = 1
		}
	case l.mode < 0:
		l.mode = 1
	}
	if ready {
		o.maxBits -= o.maxBits * 5 / (o.ms + 5)
	}
	return rate, ready
}

// How to start again after music.
const (
	goOn    = iota
	refresh // forget everything
	rejoin  // the same, but go on changing the sampling rate
)

// prepare encodes 10 ms to nowhere, so that the next packet has a past.
func (s *speechEncoder) prepare(in [][]float32, o speechOptions, how, known int) {
	l := s.voices[0].lowpass
	l.rate = s.voices[0].rate
	for i := range o.channels {
		v := &s.voices[i]
		v.reset()
		if how == rejoin {
			v.lowpass = l
		}
	}
	o.ms, o.effort = 10, 0
	s.run(nil, in, &o, known, false)
}

// encode encodes a packet of samples at 48 kHz. It returns the number of bytes, which
// is zero if nothing has to be sent. If ready is set, the sampling rate can change
// with the next packet.
func (s *speechEncoder) encode(e *rangeEncoder, in [][]float32, o *speechOptions, known int) (n int, ready bool) {
	return s.run(e, in, o, known, true)
}

func (s *speechEncoder) run(e *rangeEncoder, in [][]float32, o *speechOptions, known int, coding bool) (bytes int, ready bool) {
	v := &s.voices
	channels := o.channels
	last := s.channels
	if channels > last {
		v[1].reset()
		s.splitter.reset()
	}
	changed := o.ms != v[0].ms || channels != last
	s.channels = channels
	for i := range channels {
		v := &v[i]
		v.encoded = 0
		rate, r := v.control(o, s.canSwitch)
		ready = ready || r
		if i == 1 {
			rate = s.voices[0].rate
		}
		v.setRate(rate, o.ms)
		v.setEffort(o.effort)
		v.constant = o.constant
		v.loss = o.loss
		if o.copies {
			v.louder = 7
			if v.copies {
				v.louder = max(7-mulWB(o.loss, 13107), 3)
			}
		}
		v.copies = o.copies
		if v.fresh || changed {
			v.redundant = [3]bool{}
		}
		v.dtx = o.dtx
		v.resting = o.dtx
	}

	frames := v[0].perPacket
	size := v[0].size
	count := size * 48 / v[0].rate
	most := o.maxBits
	for frame := range frames {
		s.load(in, frame*count, count, last, frame)
		s.canSwitch = false
		if frame == 0 && coding {
			n := (frames + 1) * channels
			model := []uint8{uint8(256 - int(256)>>n), 0}
			e.symbol(0, model, 8)
			s.writeCopies(e)
		} else if frame > 0 {
			s.copyBits = 0 // the bits so far have them
		}
		v[0].followPitch()

		bits := o.bits * int32(o.ms) / 1000
		if coding {
			bits -= s.copyBits
		}
		bits /= int32(frames)
		target := mulBB(bits, 50)
		if o.ms == 10 {
			target = mulBB(bits, 100)
		}
		target -= s.exceeded * 1000 / 500
		if coding && frame > 0 {
			target -= (int32(e.tell()) - s.copyBits - bits*int32(frame)) * 1000 / 500
		}
		if o.bits > 5000 {
			target = min(max(target, 5000), o.bits)
		} else {
			target = min(max(target, o.bits), 5000)
		}

		rates := [2]int32{target, 0}
		if channels == 2 {
			p := &s.splitter
			rates = p.split(v[0].input[:size+2], v[1].input[:size+2], frame, target, v[0].activity, o.toMono, v[0].rate)
			if !p.noSide[frame] {
				if s.noSide {
					v[1].forget()
				}
				v[1].detect(known)
			} else {
				v[1].active[frame] = false
			}
			if coding {
				writeWeights(e, &p.symbols[frame])
				if !v[1].active[frame] {
					e.symbol(oneIf(p.noSide[frame]), []uint8{64, 0}, 8)
				}
			}
		} else {
			copy(v[0].input[:2], s.splitter.mid[:])
			copy(s.splitter.mid[:], v[0].input[size:])
		}
		v[0].detect(known)

		for i := range channels {
			v := &v[i]
			limit := most
			if frames == 2 && frame == 0 {
				limit = limit * 3 / 5
			} else if frames == 3 && frame == 0 {
				limit = limit * 2 / 5
			} else if frames == 3 && frame == 1 {
				limit = limit * 3 / 4
			}
			constant := o.constant && frame == frames-1
			if channels == 2 && i == 0 && rates[1] > 0 {
				constant = false
				limit -= most / (frames * 2)
			}
			if rates[i] > 0 {
				v.setTarget(rates[i])
				how := codedDelta
				if frame == 0 {
					how = coded
				} else if i > 0 && s.noSide {
					how = codedNoScale
				}
				bytes = v.encode(e, how, limit, constant, coding)
			}
			v.encoded++
		}
		s.noSide = channels == 2 && s.splitter.noSide[frame]
	}
	if !coding {
		return 0, ready
	}

	flags := uint32(0)
	for i := range channels {
		for _, a := range v[i].active[:frames] {
			flags = flags<<1 | uint32(oneIf(a))
		}
		flags = flags<<1 | uint32(oneIf(v[i].hasCopies))
	}
	e.patch(flags, uint((frames+1)*channels))
	if v[0].resting && (channels == 1 || v[1].resting) {
		bytes = 0
	}
	s.exceeded += int32(bytes*8) - o.bits*int32(o.ms)/1000
	s.exceeded = min(max(s.exceeded, 0), 10000)
	if v[0].activity < 13+mulWB(3188, s.cantSwitch) {
		s.canSwitch = true
		s.cantSwitch = 0
	} else {
		s.cantSwitch += int32(o.ms)
	}
	return bytes, ready
}

func oneIf(b bool) int {
	if b {
		return 1
	}
	return 0
}

// load resamples a frame.
func (s *speechEncoder) load(in [][]float32, at, n, last, frame int) {
	v := &s.voices
	var x [960]int16
	size := v[0].size
	if s.channels == 2 {
		if last == 1 && frame == 0 {
			v[1].downsampler = v[0].downsampler
		}
		for i := range v {
			for j, f := range in[i][at:][:n] {
				x[j] = nearest16(f * 32768)
			}
			v[i].downsampler.run(v[i].input[2:], x[:n])
		}
		return
	}
	for j, f := range in[0][at:][:n] {
		x[j] = nearest16(f * 32768)
		if len(in) == 2 {
			x[j] = int16(round(int32(x[j])+int32(nearest16(in[1][at+j]*32768)), 1))
		}
	}
	v[0].downsampler.run(v[0].input[2:], x[:n])
	if last == 2 && frame == 0 && v[1].rate == v[0].rate {
		v[1].downsampler.run(v[1].input[2:], x[:n])
		for i, a := range v[0].input[2:][:size] {
			v[0].input[2+i] = int16((int32(a) + int32(v[1].input[2+i])) >> 1)
		}
	}
}

// writeCopies writes the copies of the frames of the last packet.
func (s *speechEncoder) writeCopies(e *rangeEncoder) {
	v := s.voices[:s.channels]
	start := e.tell()
	for i := range v {
		v := &v[i]
		mask := 0
		for j, r := range v.redundant[:v.perPacket] {
			mask |= oneIf(r) << uint(j)
		}
		v.hasCopies = mask > 0
		if mask > 0 && v.perPacket == 2 {
			e.symbol(mask-1, []uint8{203, 150, 0}, 8)
		} else if mask > 0 && v.perPacket == 3 {
			e.symbol(mask-1, []uint8{215, 195, 166, 125, 110, 82, 0}, 8)
		}
	}
	for frame := range v[0].perPacket {
		for i := range v {
			v := &v[i]
			if !v.redundant[frame] {
				continue
			}
			if s.channels == 2 && i == 0 {
				writeWeights(e, &s.splitter.symbols[frame])
				if !s.voices[1].redundant[frame] {
					e.symbol(oneIf(s.splitter.noSide[frame]), []uint8{64, 0}, 8)
				}
			}
			how := coded
			if frame > 0 && v.redundant[frame-1] {
				how = codedDelta
			}
			x := &v.again[frame]
			v.writeSymbols(e, x, true, how)
			writePulses(e, &v.againBits[frame], x.kind, x.offset, v.size)
		}
	}
	for i := range v {
		v[i].redundant = [3]bool{}
	}
	switch bits := int32(e.tell() - start); {
	case bits < 10:
		s.copyBits = 0
	case s.copyBits < 10:
		s.copyBits = bits
	default:
		s.copyBits = (s.copyBits + bits) / 2
	}
}
