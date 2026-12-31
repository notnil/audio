package opus

var intensityBits = [24]int{0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37}

func bandWidth(i int) int { return int(bandEdges[i+1] - bandEdges[i]) }

// limits returns the most bits that bands can use, in 1/8.
func (f *celtFrame) limits() (limits [bandCount]int) {
	for i := range limits {
		limits[i] = (int(cacheCaps[2*f.size+f.channels-1][i]) + 64) * f.channels * (bandWidth(i) << uint(f.size)) >> 2
	}
	return limits
}

// allocate reads what a frame says about its use of bits, and shares them out between
// the bands. It returns the bits held back for the flag of fillBlocks.
func (f *celtFrame) allocate(d *rangeDecoder, all int) (reserved int) {
	size, channels := uint(f.size), f.channels
	var boosts [bandCount]int
	limits := f.limits()
	total := all << 3
	log := uint(6)
	for i := f.start; i < f.end; i++ {
		w := channels * bandWidth(i) << size
		step := min(w<<3, max(6<<3, w))
		loop := log
		for d.tellFine()+int(loop)<<3 < total && boosts[i] < limits[i] {
			if !d.flag(loop) {
				break
			}
			boosts[i] += step
			total -= step
			loop = 1
		}
		if boosts[i] > 0 {
			log = max(2, log-1)
		}
	}
	trim := 5
	if d.tellFine()+6<<3 <= total {
		trim = d.symbol(trimModel[:], 7)
	}
	return f.share(&d.coder, d, nil, all, &boosts, &limits, trim)
}

// wishes is what an encoder wants a frame to use.
type wishes struct {
	intensity int
	dual      bool
	coded     int // bands with bits in the frame before
	top       int // bands that are not empty
}

// share shares out the bits. It reads some choices from d or, without it, makes them and
// writes them to e.
func (f *celtFrame) share(c *coder, d *rangeDecoder, e *rangeEncoder, all int, boosts, limits *[bandCount]int, trim int) (reserved int) {
	size, channels := uint(f.size), f.channels
	start, end := f.start, f.end
	var floor, tilt, low, high, width [bandCount]int
	for i := range width {
		width[i] = bandWidth(i)
	}
	left := all<<3 - c.tellFine() - 1
	if f.transient && size >= 2 && left >= (f.size+2)<<3 {
		reserved = 1 << 3
	}
	left = max(left-reserved, 0)

	skip := 0
	if left >= 1<<3 {
		skip = 1 << 3
	}
	left -= skip
	intensity, dual := 0, 0
	if channels == 2 {
		intensity = intensityBits[end-start]
		if intensity > left {
			intensity = 0
		} else {
			left -= intensity
			if left >= 1<<3 {
				dual = 1 << 3
			}
			left -= dual
		}
	}
	for i := start; i < end; i++ {
		floor[i] = max(channels<<3, 3*width[i]<<size<<3>>4)
		tilt[i] = channels * width[i] * (trim - 5 - f.size) * (end - i - 1) * (1 << (size + 3)) >> 6
		if width[i]<<size == 1 {
			tilt[i] -= channels << 3
		}
	}

	// Find the two qualities of the table that the bits are between.
	at := func(q, i int) int {
		b := channels * width[i] * int(allocation[q][i]) << size >> 2
		if b > 0 {
			b = max(0, b+tilt[i])
		}
		return b
	}
	lo, hi := 1, len(allocation)-1
	for lo <= hi {
		q := (lo + hi) >> 1
		sum, done := 0, false
		for i := end - 1; i >= start; i-- {
			b := at(q, i) + boosts[i]
			if b >= floor[i] || done {
				done = true
				sum += min(b, limits[i])
			} else if b >= channels<<3 {
				sum += channels << 3
			}
		}
		if sum > left {
			hi = q - 1
		} else {
			lo = q + 1
		}
	}
	hi = lo
	lo--
	first := start // bands up to here are never skipped
	for i := start; i < end; i++ {
		a := at(lo, i)
		b := limits[i]
		if hi < len(allocation) {
			b = channels * width[i] * int(allocation[hi][i]) << size >> 2
		}
		if b > 0 {
			b = max(0, b+tilt[i])
		}
		if lo > 0 {
			a += boosts[i]
		}
		b += boosts[i]
		if boosts[i] > 0 {
			first = i
		}
		low[i], high[i] = a, max(0, b-a)
	}

	// Go on between the two in 64 steps.
	lo, hi = 0, 1<<6
	for range 6 {
		q := (lo + hi) >> 1
		sum, done := 0, false
		for i := end - 1; i >= start; i-- {
			b := low[i] + q*high[i]>>6
			if b >= floor[i] || done {
				done = true
				sum += min(b, limits[i])
			} else if b >= channels<<3 {
				sum += channels << 3
			}
		}
		if sum > left {
			hi = q
		} else {
			lo = q
		}
	}
	sum, done := 0, false
	bits := &f.pulses
	for i := end - 1; i >= start; i-- {
		b := low[i] + lo*high[i]>>6
		if b < floor[i] && !done {
			if b >= channels<<3 {
				b = channels << 3
			} else {
				b = 0
			}
		} else {
			done = true
		}
		bits[i] = min(b, limits[i])
		sum += bits[i]
	}

	// Skip bands from the top.
	edge := func(i int) int { return int(bandEdges[i] - bandEdges[start]) }
	coded := end
	for ; ; coded-- {
		i := coded - 1
		if i <= first {
			left += skip
			break
		}
		rest := left - sum
		each := rest / edge(coded)
		rest -= edge(coded) * each
		b := bits[i] + each*width[i] + max(rest-edge(i), 0)
		if b >= max(floor[i], (channels+1)<<3) {
			stop := false
			if d != nil {
				stop = d.flag(1)
			} else {
				depth := 0
				if coded > 17 {
					depth = 9
					if i < f.wish.coded {
						depth = 7
					}
				}
				stop = coded <= start+2 || b > (depth*width[i]<<size<<3)>>4 && i < f.wish.top
				e.flag(stop, 1)
			}
			if stop {
				break
			}
			sum += 1 << 3
			b -= 1 << 3
		}
		sum -= bits[i] + intensity
		if intensity > 0 {
			intensity = intensityBits[i-start]
		}
		sum += intensity
		if b >= channels<<3 {
			sum += channels << 3
			bits[i] = channels << 3
		} else {
			bits[i] = 0
		}
	}
	f.coded = coded
	f.intensity = 0
	if intensity > 0 {
		if d != nil {
			f.intensity = start + int(d.uniform(uint32(coded+1-start)))
		} else {
			f.intensity = min(f.wish.intensity, coded)
			e.uniform(uint32(f.intensity-start), uint32(coded+1-start))
		}
	}
	if f.intensity <= start {
		left += dual
		dual = 0
	}
	f.dual = false
	if dual > 0 {
		if d != nil {
			f.dual = d.flag(1)
		} else {
			f.dual = f.wish.dual
			e.flag(f.dual, 1)
		}
	}

	rest := left - sum
	each := rest / edge(coded)
	rest -= edge(coded) * each
	for i := start; i < coded; i++ {
		bits[i] += each * width[i]
	}
	for i := start; i < coded; i++ {
		n := min(rest, width[i])
		bits[i] += n
		rest -= n
	}

	// Split the bits of each band between its energy and its shape.
	balance := 0
	stereo := uint(channels - 1)
	i := start
	for ; i < coded; i++ {
		n := width[i] << size
		b := bits[i] + balance
		excess := 0
		if n > 1 {
			excess = max(b-limits[i], 0)
			b -= excess
			den := channels * n
			if channels == 2 && n > 2 && !f.dual && i < f.intensity {
				den++
			}
			cost := den * (int(logWidth[i]) + f.size<<3)
			offset := cost>>1 - den*21
			if n == 2 {
				offset += den << 3 >> 2
			}
			if b+offset < den*2<<3 {
				offset += cost >> 2
			} else if b+offset < den*3<<3 {
				offset += cost >> 3
			}
			fine := max(0, b+offset+den<<2) / den >> 3
			if channels*fine > b>>3 {
				fine = b >> stereo >> 3
			}
			fine = min(fine, 8)
			f.fine[i] = fine
			f.late[i] = fine*(den<<3) >= b+offset
			b -= channels * fine << 3
		} else {
			excess = max(0, b-channels<<3)
			b -= excess
			f.fine[i] = 0
			f.late[i] = true
		}
		if excess > 0 {
			extra := min(excess>>(stereo+3), 8-f.fine[i])
			f.fine[i] += extra
			f.late[i] = extra*channels<<3 >= excess-balance
			excess -= extra * channels << 3
		}
		bits[i] = b
		balance = excess
	}
	f.balance = balance
	for ; i < end; i++ {
		f.fine[i] = bits[i] >> stereo >> 3
		bits[i] = 0
		f.late[i] = f.fine[i] < 1
	}
	return reserved
}
