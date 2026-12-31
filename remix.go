package audio

import "math"

// Remix writes the samples of src to dst with other speakers. Speakers that both
// layouts have keep their sound, and that of the others goes to those next to
// them, at the levels that broadcasting uses. The low frequency channel is left
// out if dst has none. The volume goes down where the sum could be too loud.
//
// Dst and src must be different buffers. It uses the memory of dst again if it
// can.
func Remix(dst, src *Buffer, to Layout) {
	f := src.Format
	f.Channels, f.Layout = to.Channels(), to
	dst.Reset(f, src.Len())
	dst.Pos = src.Pos
	for c, row := range mixMatrix(src.Speakers(), src.Channels, to) {
		if src.Bits == 0 {
			mixFloat(dst.Float[c], src.Float, row)
		} else {
			mixInt(dst.Int[c], src.Int, row, src.Bits)
		}
	}
}

// mixMatrix returns the share of each input channel in each output channel.
func mixMatrix(from Layout, channels int, to Layout) [][]float32 {
	m := make([][]float32, to.Channels())
	for i := range m {
		m[i] = make([]float32, channels)
	}
	if from == 0 {
		// The speakers are not known, so keep the channels in order.
		for i := range min(len(m), channels) {
			m[i][i] = 1
		}
		return m
	}
	const half = math.Sqrt2 / 2 // the same power on two speakers
	add := func(s Layout, c int, level float32) bool {
		i := to.Index(s)
		if i < 0 {
			return false
		}
		m[i][c] += level
		return true
	}
	// Each speaker has a list of places to go to, the best one first.
	type share struct {
		speakers Layout
		level    float32
	}
	left := []share{{FrontLeft, 1}, {FrontCenter, half}}
	right := []share{{FrontRight, 1}, {FrontCenter, half}}
	routes := map[Layout][]share{
		FrontLeft:          left,
		FrontRight:         right,
		FrontCenter:        {{Stereo, half}},
		BackLeft:           {{SideLeft, 1}, {BackCenter, half}, {FrontLeft, half}, {FrontCenter, 0.5}},
		BackRight:          {{SideRight, 1}, {BackCenter, half}, {FrontRight, half}, {FrontCenter, 0.5}},
		SideLeft:           {{BackLeft, 1}, {BackCenter, half}, {FrontLeft, half}, {FrontCenter, 0.5}},
		SideRight:          {{BackRight, 1}, {BackCenter, half}, {FrontRight, half}, {FrontCenter, 0.5}},
		BackCenter:         {{BackLeft | BackRight, half}, {SideLeft | SideRight, half}, {Stereo, 0.5}, {FrontCenter, half}},
		FrontLeftOfCenter:  left,
		FrontRightOfCenter: right,
		TopCenter:          {{Stereo, 0.5}, {FrontCenter, half}},
		TopFrontLeft:       left,
		TopFrontCenter:     {{FrontCenter, 1}, {Stereo, half}},
		TopFrontRight:      right,
		TopBackLeft:        {{BackLeft, 1}, {SideLeft, 1}, {FrontLeft, half}, {FrontCenter, 0.5}},
		TopBackCenter:      {{BackCenter, 1}, {BackLeft | BackRight, half}, {SideLeft | SideRight, half}, {Stereo, 0.5}, {FrontCenter, half}},
		TopBackRight:       {{BackRight, 1}, {SideRight, 1}, {FrontRight, half}, {FrontCenter, 0.5}},
	}
	if from == Mono && to&Stereo == Stereo && to&FrontCenter == 0 {
		// A single channel keeps its volume on two speakers.
		routes[FrontCenter] = []share{{Stereo, 1}}
	}
	c := 0
	for s := Layout(1); s != 0 && c < channels; s <<= 1 {
		if from&s == 0 {
			continue
		}
		if !add(s, c, 1) {
			for _, r := range routes[s] {
				if to&r.speakers != r.speakers {
					continue
				}
				for t := Layout(1); t != 0; t <<= 1 {
					if r.speakers&t != 0 {
						add(t, c, r.level)
					}
				}
				break
			}
		}
		c++
	}
	// One factor for all channels keeps the balance.
	var peak float32
	for _, row := range m {
		var sum float32
		for _, v := range row {
			sum += v
		}
		peak = max(peak, sum)
	}
	if peak > 1 {
		for _, row := range m {
			for i := range row {
				row[i] /= peak
			}
		}
	}
	return m
}

func mixFloat(dst []float32, src [][]float32, row []float32) {
	first := true
	for c, k := range row {
		switch s := src[c][:len(dst)]; {
		case k == 0:
			continue
		case first && k == 1:
			copy(dst, s)
		case first:
			for i, v := range s {
				dst[i] = v * k
			}
		default:
			for i, v := range s {
				dst[i] += float32(v * k)
			}
		}
		first = false
	}
	if first {
		clear(dst)
	}
}

func mixInt(dst []int32, src [][]int32, row []float32, bits int) {
	only := -1
	n := 0
	for c, k := range row {
		if k != 0 {
			only = c
			n++
		}
	}
	if n == 0 {
		clear(dst)
		return
	}
	if n == 1 && row[only] == 1 {
		copy(dst, src[only])
		return
	}
	hi := float64(uint64(1)<<(bits-1)) - 1
	for i := range dst {
		var sum float64
		for c, k := range row {
			sum += float64(float64(src[c][i]) * float64(k))
		}
		dst[i] = int32(math.RoundToEven(min(max(sum, -hi-1), hi)))
	}
}
