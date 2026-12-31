package aac

import (
	"bytes"
	"encoding/binary"
	"hash/crc32"
	"io"
	"math"
	mathbits "math/bits"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/notnil/audio"
)

// highWriter makes up valid data for HE-AAC that uses all features, which encoders do not.
type highWriter struct {
	bitWriter
	r      *rand.Rand
	rate   int // of the output
	header sbrHeader
	bands  *sbrBands
	ch     [2]sbrChannel
	end    [2]int // where the last envelope ended, in the packet after it
	stereo *parametric
	phases bool // some that FFmpeg gets wrong
}

func (w *highWriter) chance(p float64) bool { return w.r.Float64() < p }

func (w *highWriter) choose(n int) uint32 { return uint32(w.r.Intn(n)) }

// value writes a value whose code is in codes, which has the same number for both signs.
func (w *highWriter) value(codes []uint32, v int) {
	c := codes[v+len(codes)/2]
	w.put(c>>5, uint(c&31))
}

func (w *highWriter) writeHeader() {
	h := &w.header
	for {
		f := frequencies{start: w.r.Intn(16), stop: w.r.Intn(16), crossover: w.r.Intn(8), scale: 2, alter: true, noise: 2}
		if w.chance(0.7) {
			f.scale, f.alter, f.noise = w.r.Intn(4), w.chance(0.5), w.r.Intn(4)
		}
		b, err := newBands(f, w.rate)
		// FFmpeg leaves subbands without a patch undefined.
		if err == nil && b.from[b.first+b.count-1] >= 0 {
			h.frequencies, w.bands = f, b
			break
		}
	}
	h.coarse = w.chance(0.5)
	w.flag(h.coarse)
	w.put(uint32(h.start), 4)
	w.put(uint32(h.stop), 4)
	w.put(uint32(h.crossover), 3)
	w.put(0, 2)
	more := h.scale != 2 || !h.alter || h.noise != 2
	limiter := w.chance(0.7)
	w.flag(more)
	w.flag(limiter)
	if more {
		w.put(uint32(h.scale), 2)
		w.flag(h.alter)
		w.put(uint32(h.noise), 2)
	}
	if limiter {
		w.put(w.choose(4), 2)
		w.put(w.choose(4), 2)
		w.put(w.choose(2), 1)
		w.put(w.choose(2), 1)
	}
}

func (w *highWriter) grid(ch int) {
	c := &w.ch[ch]
	start := w.end[ch]
	classes := []int{fixFix, fixVar}
	if start > 0 {
		classes = []int{varFix, varVar}
	}
	c.class = classes[w.r.Intn(2)]
	if w.chance(0.1) && start == 0 {
		c.class += 2
	}
	c.coarse = w.header.coarse
	if c.class == fixFix {
		n := w.r.Intn(3)
		c.envelopes = 1 << n
		if n == 0 {
			c.coarse = false
		}
		fine := w.chance(0.5)
		for i := range c.envelopes {
			c.fine[i] = fine
		}
		w.put(fixFix, 2)
		w.put(uint32(n), 2)
		w.flag(fine)
		c.noises, w.end[ch] = min(c.envelopes, 2), 0
		return
	}
	for {
		last := 16
		if c.class != varFix {
			last += w.r.Intn(4)
		}
		var before, after []int
		if c.class != fixVar {
			before = make([]int, w.r.Intn(4))
		}
		if c.class != varFix {
			after = make([]int, w.r.Intn(4))
		}
		c.envelopes = len(before) + len(after) + 1
		a, b := start, last
		for i := range before {
			before[i] = 2 + 2*w.r.Intn(4)
			a += before[i]
		}
		for i := range after {
			after[i] = 2 + 2*w.r.Intn(4)
			b -= after[i]
		}
		if c.envelopes > maxEnvelopes || a >= b {
			continue
		}
		w.put(uint32(c.class), 2)
		if c.class != fixVar {
			w.put(uint32(start), 2)
		}
		if c.class != varFix {
			w.put(uint32(last-16), 2)
		}
		if c.class != fixVar {
			w.put(uint32(len(before)), 2)
		}
		if c.class != varFix {
			w.put(uint32(len(after)), 2)
		}
		for _, v := range slices.Concat(before, after) {
			w.put(uint32(v/2-1), 2)
		}
		w.end[ch] = last - 16
		break
	}
	n := mathbits.Len(uint(c.envelopes))
	w.put(w.choose(min(c.envelopes+2, 1<<n)), uint(n))
	for i := range c.envelopes {
		c.fine[i] = w.chance(0.5)
	}
	for i := range c.envelopes {
		if c.class == fixVar {
			i = c.envelopes - 1 - i
		}
		w.flag(c.fine[i])
	}
	c.noises = min(c.envelopes, 2)
}

func (w *highWriter) envelope(c *sbrChannel, balance bool) {
	books := [2][]uint32{envelopeBandFineCodes, envelopeTimeFineCodes}
	low, high, factor, bits := 0, 40, 1, uint(7)
	switch {
	case balance && c.coarse:
		books, high, factor, bits = [2][]uint32{balanceBandCodes, balanceTimeCodes}, 12, 2, 5
	case balance:
		books, high, factor, bits = [2][]uint32{balanceBandFineCodes, balanceTimeFineCodes}, 24, 2, 6
	case c.coarse:
		books, high, bits = [2][]uint32{envelopeBandCodes, envelopeTimeCodes}, 20, 6
	}
	odd := (len(w.bands.fine) - 1) & 1
	for e := range c.envelopes {
		n := len(w.bands.rough) - 1
		if c.fine[e] {
			n = len(w.bands.fine) - 1
		}
		now := &c.energies[e+1]
		center := low + w.r.Intn(high-low+1)
		for k := range n {
			now[k] = int16(factor * min(max(center+w.r.Intn(7)-3, low), high))
		}
		if !c.timeCoded[e] {
			w.put(uint32(int(now[0])/factor), bits)
			for k := 1; k < n; k++ {
				w.value(books[0], int(now[k]-now[k-1])/factor)
			}
			continue
		}
		fine := c.lastFine
		if e > 0 {
			fine = c.fine[e-1]
		}
		for k := range n {
			j := k
			switch {
			case fine && !c.fine[e] && k > 0:
				j = 2*k - odd
			case !fine && c.fine[e]:
				j = (k + odd) / 2
			}
			most := len(books[1]) / 2
			d := min(max(int(now[k]-c.energies[e][j])/factor, -most), most)
			now[k] = c.energies[e][j] + int16(d*factor)
			w.value(books[1], d)
		}
	}
}

func (w *highWriter) floor(c *sbrChannel, balance bool) {
	books, factor, high := [2][]uint32{envelopeBandCodes, noiseTimeCodes}, 1, 30
	if balance {
		books, factor, high = [2][]uint32{balanceBandCodes, noiseBalanceCodes}, 2, 12
	}
	for e := range c.noises {
		n := len(w.bands.noise) - 1
		now := &c.noise[e+1]
		for k := range n {
			now[k] = int16(factor * w.r.Intn(high+1))
		}
		if !c.noiseTimeCoded[e] {
			w.put(uint32(int(now[0])/factor), 5)
			for k := 1; k < n; k++ {
				w.value(books[0], int(now[k]-now[k-1])/factor)
			}
			continue
		}
		for k := range n {
			w.value(books[1], int(now[k]-c.noise[e][k])/factor)
		}
	}
}

// packet writes the data for an element.
func (w *highWriter) packet(channels int, first bool) {
	// FFmpeg stops the echoes of parametric stereo above a new limit.
	header := first || w.stereo == nil && w.chance(0.1)
	w.flag(header)
	if header {
		w.writeHeader()
	}
	w.flag(false)
	coupled := false
	if channels == 2 {
		// Values over time cannot refer to others with another meaning.
		coupled = w.chance(0.5) && w.end[0] == w.end[1]
		w.flag(coupled)
	}
	w.grid(0)
	if coupled {
		a, b := &w.ch[0], &w.ch[1]
		b.envelopes, b.noises, b.coarse, b.fine, w.end[1] = a.envelopes, a.noises, a.coarse, a.fine, w.end[0]
	} else if channels == 2 {
		w.grid(1)
	}
	for i := range channels {
		c := &w.ch[i]
		for e := range c.envelopes {
			c.timeCoded[e] = w.chance(0.5) && (e > 0 || channels == 1 && !header && c.lastCoarse == c.coarse)
			w.flag(c.timeCoded[e])
		}
		for e := range c.noises {
			c.noiseTimeCoded[e] = w.chance(0.5) && (e > 0 || channels == 1 && !header)
			w.flag(c.noiseTimeCoded[e])
		}
	}
	for i := range channels {
		if i == 0 || !coupled {
			for range len(w.bands.noise) - 1 {
				w.put(w.choose(4), 2)
			}
		}
	}
	for i := range channels {
		w.envelope(&w.ch[i], coupled && i == 1)
		if coupled {
			w.floor(&w.ch[i], i == 1)
		}
	}
	for i := range channels {
		if !coupled {
			w.floor(&w.ch[i], false)
		}
	}
	for range channels {
		// FFmpeg confuses old and new sines when the first subband changes.
		sines := w.chance(0.4) && !header
		w.flag(sines)
		if sines {
			for range len(w.bands.fine) - 1 {
				w.flag(w.chance(0.2))
			}
		}
	}
	for i := range channels {
		w.ch[i].keep()
	}
	if w.stereo == nil {
		w.flag(false)
		return
	}
	extra := &highWriter{r: w.r, stereo: w.stereo, phases: w.phases}
	extra.put(2, 2)
	extra.writeStereo(first)
	data := extra.finish()
	w.flag(true)
	if len(data) < 15 {
		w.put(uint32(len(data)), 4)
	} else {
		w.put(15, 4)
		w.put(uint32(len(data)-15), 8)
	}
	for _, v := range data {
		w.put(uint32(v), 8)
	}
}

func (w *highWriter) writeStereo(first bool) {
	p := w.stereo
	header := first || w.chance(0.1)
	w.flag(header)
	if header {
		p.levels, p.likenesses = w.chance(0.9), w.chance(0.9)
		if first {
			p.ext, p.phases = w.chance(0.5), w.phases && w.chance(0.8)
		}
		w.flag(p.levels)
		if p.levels {
			p.levelMode = w.r.Intn(6)
			w.put(uint32(p.levelMode), 3)
		}
		w.flag(p.likenesses)
		if p.likenesses {
			p.likenessMode = w.r.Intn(6)
			w.put(uint32(p.likenessMode), 3)
		}
		w.flag(p.ext)
	}
	variable := w.chance(0.5)
	w.flag(variable)
	n := w.r.Intn(4)
	if header {
		n = max(n, 1)
	}
	w.put(uint32(n), 2)
	p.envelopes = [4]int{0, 1, 2, 4}[n]
	if variable {
		p.envelopes = n + 1
		at := w.r.Perm(32)[:n+1]
		slices.Sort(at)
		for _, v := range at {
			w.put(uint32(v), 5)
		}
	}
	list := func(all *[6][maxBands]int8, bands, low, high int, books [2][]uint32, first int) {
		for e := range p.envelopes {
			overTime := w.chance(0.5) && (!header || e > 0)
			w.flag(overTime)
			last := 0
			for k := range bands {
				v := low + w.r.Intn(high-low+1)
				if w.chance(0.5) {
					v = 0
				}
				book := books[0]
				if overTime {
					last, book = int(all[e][k]), books[1]
				}
				d := v - last
				if first == 0 {
					d &= 7
				}
				c := book[d+first]
				w.put(c>>5, uint(c&31))
				all[e+1][k] = int8(v)
				last = v
			}
		}
		all[0] = all[p.envelopes]
	}
	if p.levels {
		if p.levelMode < 3 {
			list(&p.level, psBands(p.levelMode), -7, 7, [2][]uint32{levelBandCodes, levelTimeCodes}, 14)
		} else {
			list(&p.level, psBands(p.levelMode), -15, 15, [2][]uint32{levelBandFineCodes, levelTimeFineCodes}, 30)
		}
	}
	if p.likenesses {
		list(&p.likeness, psBands(p.likenessMode), 0, 7, [2][]uint32{likenessBandCodes, likenessTimeCodes}, 7)
	}
	if !p.ext {
		return
	}
	x := &highWriter{r: w.r, stereo: p}
	x.put(0, 2)
	x.flag(p.phases)
	if p.phases {
		n := [3]int{5, 11, 17}[p.levelMode%3]
		for range p.envelopes {
			for _, books := range [2][2][]uint32{{phaseBandCodes, phaseTimeCodes}, {totalBandCodes, totalTimeCodes}} {
				overTime := w.chance(0.5)
				x.flag(overTime)
				b := books[0]
				if overTime {
					b = books[1]
				}
				for range n {
					c := b[w.r.Intn(8)]
					x.put(c>>5, uint(c&31))
				}
			}
		}
		x.flag(false)
	}
	data := x.finish()
	if len(data) < 15 {
		w.put(uint32(len(data)), 4)
	} else {
		w.put(15, 4)
		w.put(uint32(len(data)-15), 8)
	}
	for _, v := range data {
		w.put(uint32(v), 8)
	}
}

// randomHigh makes an ADTS file. The core is a real one, at half the rate.
func randomHigh(r *rand.Rand, rate, channels, packets int, stereo, phases bool) []byte {
	b := &audio.Buffer{Format: audio.Format{SampleRate: rate / 2, Channels: channels}}
	for c := range channels {
		x := make([]float32, packets*1024)
		var low float64
		for i := range x {
			low = 0.7*low + 0.02*r.NormFloat64()
			x[i] = float32(low + 0.1*math.Sin(float64(i)*0.05*float64(c+1)) + 0.05*math.Sin(float64(i)*0.8))
		}
		b.Float = append(b.Float, x)
	}
	e, err := NewEncoder(b.Format, &Options{Bitrate: 2 * rate * channels}) // without made up noise
	if err != nil {
		panic(err)
	}
	core, _ := e.Encode(b)
	w := &highWriter{r: r, rate: rate, phases: phases}
	if stereo {
		w.stereo = new(parametric)
	}
	var out []byte
	for i, p := range core {
		var high []byte
		for state := *w; high == nil || len(high) > 260; {
			*w = state
			if stereo {
				w.stereo = new(*state.stereo)
			}
			w.packet(channels, i == 0)
			high = w.finish()
		}
		w.bitWriter = bitWriter{}
		data := highPacket(p, high)
		index := slices.Index(rates[:], rate/2)
		n := len(data) + 7
		out = append(out, 0xff, 0xf1, byte(1<<6|index<<2), byte(channels<<6|n>>11), byte(n>>3), byte(n<<5|31), 0xfc)
		out = append(out, data...)
	}
	return out
}

// highPacket puts data for high frequencies at the end of a packet.
func highPacket(core, data []byte) []byte {
	last := len(core) - 1
	for core[last] == 0 {
		last--
	}
	end := 8*(last+1) - mathbits.TrailingZeros8(core[last]) - 3
	var w bitWriter
	b := newBits(core)
	for b.pos < end {
		n := min(end-b.pos, 24)
		w.put(uint32(b.read(uint(n))), uint(n))
	}
	w.put(idFIL, 3)
	size := len(data) + 1 // with the kind and half a byte at the end
	if size < 15 {
		w.put(uint32(size), 4)
	} else {
		w.put(15, 4)
		w.put(uint32(size-14), 8)
	}
	w.put(13, 4)
	for _, v := range data {
		w.put(uint32(v), 8)
	}
	w.put(0, 4)
	w.put(idEND, 3)
	return w.finish()
}

// TestRandomHigh compares made up files with what FFmpeg makes of them, if it is there. They leave
// out what FFmpeg does in another way than the standard: phases of subbands with negative
// frequencies go to the wrong side there, and those of bands that are not in use any more stay.
func TestRandomHigh(t *testing.T) {
	program, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("no ffmpeg")
	}
	seeds := 120
	if testing.Short() {
		seeds = 12
	}
	for seed := range seeds {
		r := rand.New(rand.NewSource(int64(seed)))
		rate := []int{16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000}[r.Intn(8)]
		channels, stereo := 1+seed%2, seed%4 == 2
		file := randomHigh(r, rate, channels, 40, stereo, false)
		name := filepath.Join(t.TempDir(), "x.aac")
		if err := os.WriteFile(name, file, 0o644); err != nil {
			t.Fatal(err)
		}
		var messages bytes.Buffer
		c := exec.Command(program, "-v", "error", "-i", name, "-f", "f32le", "-")
		c.Stderr = &messages
		raw, err := c.Output()
		if err != nil || messages.Len() > 0 {
			t.Errorf("%d: %v: %s", seed, err, messages.Bytes())
			continue
		}
		got, err := Decode(bytes.NewReader(file))
		if err != nil {
			t.Errorf("%d: %v", seed, err)
			continue
		}
		if got.SampleRate != rate || len(raw) != 8*got.Len() {
			t.Errorf("%d: %d samples at %d Hz, not %d at %d Hz", seed, got.Len(), got.SampleRate, len(raw)/8, rate)
			continue
		}
		for c := range got.Float {
			var error, all float64
			first := -1
			for i, v := range got.Float[c] {
				at := 4 * (i*2 + c)
				w := math.Float32frombits(uint32(raw[at]) | uint32(raw[at+1])<<8 | uint32(raw[at+2])<<16 | uint32(raw[at+3])<<24)
				d := float64(v) - float64(w)
				error += d * d
				all += float64(w) * float64(w)
				if math.Abs(d) > 1e-3 && first < 0 {
					first = i
				}
			}
			if db := 10 * math.Log10(error/all); !(db < -80) {
				t.Errorf("%d: %d Hz, %d channels, stereo %v: channel %d differs by %.1f dB, from packet %.2f on", seed, rate, channels, stereo, c, db, float64(first)/2048)
			}
		}
	}
}

// TestHighWorkers checks that files of HE-AAC are the same with any number of goroutines, and after
// seeking.
func TestHighWorkers(t *testing.T) {
	for seed, channels := range []int{1, 2, 2, 1} {
		r := rand.New(rand.NewSource(int64(seed)))
		file := randomHigh(r, 44100, channels, 300, seed == 3, true)
		if seed == 2 {
			for range 20 { // in some packets, but not in their headers
				at := r.Intn(len(file) - 200)
				for file[at] != 0xff || file[at+1] != 0xf1 || file[at+2] != 1<<6|7<<2 {
					at++
				}
				file[at+7+r.Intn(100)] ^= 1 << r.Intn(8)
			}
		}
		decode := func(workers int, from int64) (*audio.Buffer, int) {
			d, err := NewReader(bytes.NewReader(file))
			if err != nil {
				t.Fatal(err)
			}
			d.Workers = workers
			if from > 0 {
				d.Next()
				if err := d.SeekTo(from); err != nil {
					t.Fatal(err)
				}
			}
			all, damaged := &audio.Buffer{Format: d.Format()}, 0
			for {
				b, err := d.Next()
				if err == io.EOF {
					break
				}
				if err != nil {
					damaged++
					continue
				}
				all.Append(b)
			}
			return all, damaged
		}
		want, damaged := decode(1, 0)
		if seed == 2 && damaged == 0 || seed != 2 && damaged > 0 {
			t.Errorf("%d: %d packets are damaged", seed, damaged)
		}
		for _, workers := range []int{2, 3, 7} {
			got, n := decode(workers, 0)
			if n != damaged || got.Len() != want.Len() {
				t.Fatalf("%d: %d samples and %d damaged packets with %d workers, not %d and %d", seed, got.Len(), n, workers, want.Len(), damaged)
			}
			for c := range got.Float {
				for i, v := range got.Float[c] {
					if v != want.Float[c][i] {
						t.Fatalf("%d: with %d workers, sample %d is %g, not %g", seed, workers, i, v, want.Float[c][i])
					}
				}
			}
		}
		if seed == 2 {
			continue
		}
		// Close to the start there is no difference.
		for _, workers := range []int{1, 4} {
			got, _ := decode(workers, 40000)
			if got.Len() != want.Len()-40000 {
				t.Fatalf("%d: %d samples after seeking, not %d", seed, got.Len(), want.Len()-40000)
			}
			for c := range got.Float {
				if !slices.Equal(got.Float[c], want.Float[c][40000:]) {
					t.Errorf("%d: other samples after seeking with %d workers", seed, workers)
				}
			}
			if got, _ = decode(workers, 400001); got.Len() != want.Len()-400001 {
				t.Errorf("%d: %d samples after seeking, not %d", seed, got.Len(), want.Len()-400001)
			}
		}
	}
}

func TestDetect(t *testing.T) {
	plain := (&Config{Object: 2, SampleRate: 22050, ChannelConfig: 1, FrameLen: 1024}).Append(nil)
	r := rand.New(rand.NewSource(1))
	for _, stereo := range []bool{false, true} {
		file := randomHigh(r, 44100, 1, 40, stereo, false)
		h, _ := parseHeader(file)
		config := Detect(plain, file[7:h.length])
		d, err := NewDecoder(config)
		if err != nil {
			t.Fatal(err)
		}
		if f := d.Format(); f.SampleRate != 44100 || f.Channels == 2 != stereo {
			t.Errorf("stereo %v: the format is %v", stereo, f)
		}
		if again := Detect(config, file[7:h.length]); &again[0] != &config[0] {
			t.Error("Detect changes a full configuration")
		}
		b, err := d.Decode(file[7:h.length])
		if err != nil || b.Len() != 2048 {
			t.Errorf("stereo %v: %v", stereo, err)
		}

		// Without the first packets, which have headers, the others still tell.
		var cut []byte
		for p, i := file, 0; len(p) > 0; i++ {
			h, _ := parseHeader(p)
			if i > 0 {
				cut = append(cut, p[:h.length]...)
			}
			p = p[h.length:]
		}
		if x, err := NewReader(bytes.NewReader(cut)); err != nil || x.Format().SampleRate != 44100 {
			t.Errorf("stereo %v: a cut file has the wrong format", stereo)
		} else if b, err := audio.ReadAll(x); err != nil || b.Len() == 0 {
			t.Error(err)
		}
	}
	if c := Detect(plain, []byte{1, 2, 3}); &c[0] != &plain[0] {
		t.Error("Detect changes the configuration for a damaged packet")
	}
}

func FuzzHigh(f *testing.F) {
	configs := []Config{
		{SampleRate: 22050, ChannelConfig: 1, FrameLen: 1024, PS: true, ExtensionRate: 44100},
		{SampleRate: 24000, ChannelConfig: 1, FrameLen: 960, PS: true, ExtensionRate: 48000},
		{SampleRate: 48000, ChannelConfig: 2, FrameLen: 1024, ExtensionRate: 96000},
		{SampleRate: 32000, ChannelConfig: 2, FrameLen: 960, ExtensionRate: 32000},
		{SampleRate: 16000, ChannelConfig: 6, FrameLen: 1024, ExtensionRate: 32000},
		{SampleRate: 22050, ChannelConfig: 1, FrameLen: 1024, PS: true, ExtensionRate: 22050},
	}
	for i := range configs {
		channels := min(configs[i].ChannelConfig, 2)
		file := randomHigh(rand.New(rand.NewSource(int64(i))), 2*configs[i].SampleRate, channels, 12, channels == 1, true)
		for range 3 {
			h, _ := parseHeader(file)
			file = file[h.length:]
		}
		var packets []byte
		for range 3 {
			h, _ := parseHeader(file)
			packets = append(packets, byte(h.length-7), byte((h.length-7)>>8))
			packets = append(packets, file[7:h.length]...)
			file = file[h.length:]
		}
		f.Add(byte(i), packets)
	}
	f.Fuzz(func(t *testing.T, kind byte, data []byte) {
		c := configs[int(kind)%len(configs)]
		c.Object, c.SBR = 2, true
		if err := c.check(); err != nil {
			t.Fatal(err)
		}
		d, err := newDecoder(&c)
		if err != nil {
			t.Fatal(err)
		}
		for range 6 {
			if len(data) < 2 {
				break
			}
			n := min(int(data[0])|int(data[1])<<8, len(data)-2)
			b, err := d.Decode(data[2:][:n])
			data = data[2+n:]
			if err != nil {
				continue
			}
			for _, x := range b.Float {
				for _, v := range x {
					if v != v || v > 1e30 || v < -1e30 {
						t.Fatalf("a sample of %g", v)
					}
				}
			}
		}
	})
}

// TestHighSame checks that vectors change nothing, and neither does anything else.
func TestHighSame(t *testing.T) {
	sum := crc32.NewIEEE()
	for seed := range 6 {
		file := randomHigh(rand.New(rand.NewSource(int64(seed))), 48000, 1+seed%2, 20, seed%4 == 0, true)
		b, err := Decode(bytes.NewReader(file))
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range b.Float {
			binary.Write(sum, binary.LittleEndian, x)
		}
	}
	if got := sum.Sum32(); got != 0xd4680efc && runtime.GOARCH == "amd64" {
		t.Errorf("the output has changed: its check sum is %#x", got)
	}
}
