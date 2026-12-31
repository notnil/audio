package opus

// writeSymbols is the opposite of voice.readSymbols.
func (v *voiceEncoder) writeSymbols(e *rangeEncoder, s *speechSymbols, redundant bool, how int) {
	k := s.kind<<1 | s.offset
	if redundant || k >= 2 {
		e.symbol(k-2, []uint8{232, 158, 10, 0}, 8)
	} else {
		e.symbol(k, []uint8{230, 0}, 8)
	}

	if how == codedDelta {
		e.symbol(int(s.gains[0]), gainDeltaModel[:], 8)
	} else {
		e.symbol(int(s.gains[0]>>3), gainModel[s.kind][:], 8)
		e.symbol(int(s.gains[0]&7), uniform8, 8)
	}
	for _, g := range s.gains[1:v.parts] {
		e.symbol(int(g), gainDeltaModel[:], 8)
	}

	b := v.book
	first := s.shape[0]
	e.symbol(int(first), b.model[s.kind>>1][:], 8)
	for i := range b.order {
		model := b.residual[b.entropy(first, i):][:9]
		far := []uint8{100, 40, 16, 7, 3, 1, 0}
		switch k := int(s.shape[i+1]); {
		case k >= 4:
			e.symbol(8, model, 8)
			e.symbol(k-4, far, 8)
		case k <= -4:
			e.symbol(0, model, 8)
			e.symbol(-k-4, far, 8)
		default:
			e.symbol(k+4, model, 8)
		}
	}
	if v.parts == 4 {
		e.symbol(int(s.blend), []uint8{243, 221, 192, 181, 0}, 8)
	}

	if s.kind == voiced {
		delta := int32(0)
		if how == codedDelta && v.lastKind == voiced {
			if delta = s.lag - v.lastLag + 9; delta < 1 || delta > 20 {
				delta = 0
			}
			e.symbol(int(delta), lagDeltaModel[:], 8)
		}
		if delta == 0 {
			half := int32(v.rate >> 1)
			e.symbol(int(s.lag/half), lagModel[:], 8)
			e.symbol(int(s.lag%half), lagLowModel(v.rate), 8)
		}
		v.lastLag = s.lag
		e.symbol(s.contour, contourSymbols(v.rate, v.parts), 8)
		e.symbol(s.filter, filterChoiceModel[:], 8)
		model := [][]uint8{filterModel0[:], filterModel1[:], filterModel2[:]}[s.filter]
		for _, k := range s.filters[:v.parts] {
			e.symbol(k, model, 8)
		}
		if how == coded {
			e.symbol(s.scale, []uint8{128, 64, 0}, 8)
		}
	}
	v.lastKind = s.kind
	e.symbol(int(s.seed), uniform4, 8)
}

// writePulses is the opposite of readPulses.
func writePulses(e *rangeEncoder, x *[maxSpeech]int8, kind, offset, size int) {
	blocks := (size + 15) >> 4
	clear(x[size : 16*blocks])
	var sums, shifts [maxSpeech / 16]int
	var amounts [maxSpeech]uint8
	for i := range blocks {
		b := (*[16]uint8)(amounts[16*i:])
		for j, v := range x[16*i:][:16] {
			b[j] = uint8(max(v, -v))
		}
		for {
			var ok bool
			if sums[i], ok = addPulses(b); ok {
				break
			}
			shifts[i]++
			for j := range b {
				b[j] >>= 1
			}
		}
	}
	rate, least := 0, 1<<30
	for k := range pulsesCosts {
		cost := int(ratesCosts[kind>>1][k])
		for i, n := range sums[:blocks] {
			if shifts[i] > 0 {
				n = 17
			}
			cost += int(pulsesCosts[k][n])
		}
		if cost < least {
			rate, least = k, cost
		}
	}
	e.symbol(rate, ratesModel[kind>>1][:], 8)
	for i, n := range sums[:blocks] {
		model := pulsesModel[rate][:]
		for range shifts[i] {
			e.symbol(17, model, 8)
			model = pulsesModel[9][:]
		}
		e.symbol(n, model, 8)
	}
	for i, n := range sums[:blocks] {
		if n > 0 {
			writeBlock(e, (*[16]uint8)(amounts[16*i:]), n)
		}
	}
	for i, n := range shifts[:blocks] {
		if n == 0 {
			continue
		}
		for _, v := range x[16*i:][:16] {
			v = max(v, -v)
			for j := n - 1; j >= 0; j-- {
				e.symbol(int(v>>uint(j)&1), []uint8{120, 0}, 8)
			}
		}
	}
	signs := signModel[7*(offset+kind<<1):][:7]
	for i, n := range sums[:blocks] {
		if n == 0 {
			continue
		}
		model := [2]uint8{signs[min(n&31, 6)]}
		for _, v := range x[16*i:][:16] {
			if v != 0 {
				e.symbol(int(v>>7+1), model[:], 8)
			}
		}
	}
}

// addPulses adds up a block. It fails if a half, a quarter or so on has more pulses than
// can be written.
func addPulses(x *[16]uint8) (int, bool) {
	sum := 0
	for i := 0; i < 16; i += 8 {
		eight := 0
		for j := i; j < i+8; j += 4 {
			a, b := int(x[j])+int(x[j+1]), int(x[j+2])+int(x[j+3])
			if a > 8 || b > 8 || a+b > 10 {
				return 0, false
			}
			eight += a + b
		}
		if eight > 12 {
			return 0, false
		}
		sum += eight
	}
	return sum, sum <= 16
}

// writeBlock is the opposite of readBlock.
func writeBlock(e *rangeEncoder, x *[16]uint8, n int) {
	var s2 [8]int
	var s4 [4]int
	for i := range s2 {
		s2[i] = int(x[2*i]) + int(x[2*i+1])
		s4[i/2] += s2[i]
	}
	half := func(n, a int, model *[152]uint8) {
		if n > 0 {
			e.symbol(a, model[shellOffsets[n]:], 8)
		}
	}
	eight := [2]int{s4[0] + s4[1], s4[2] + s4[3]}
	half(n, eight[0], &shellModel3)
	for i, n := range eight {
		half(n, s4[2*i], &shellModel2)
		for j := 2 * i; j < 2*i+2; j++ {
			half(s4[j], s2[2*j], &shellModel1)
			half(s2[2*j], int(x[4*j]), &shellModel0)
			half(s2[2*j+1], int(x[4*j+2]), &shellModel0)
		}
	}
}
