package audio

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestConvertKernels(t *testing.T) {
	rnd := rand.New(rand.NewPCG(3, 4))
	src := make([]float32, 1003)
	for i := range src {
		src[i] = float32(rnd.NormFloat64())
	}
	src[3], src[4], src[5] = float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1))
	src[1], src[2] = 0.5/32768, 1.5/32768
	for bits := 1; bits <= 24; bits++ {
		a, b := make([]int32, len(src)), make([]int32, len(src))
		floatToInt(a, src, bits)
		floatToIntGo(b, src, bits)
		if !slices.Equal(a, b) {
			t.Fatalf("floatToInt differs at %d bits", bits)
		}
		x, y := make([]float32, len(src)), make([]float32, len(src))
		intToFloat(x, a, 1/float32(uint32(1)<<(bits-1)))
		intToFloatGo(y, a, 1/float32(uint32(1)<<(bits-1)))
		if !slices.Equal(x, y) {
			t.Fatalf("intToFloat differs at %d bits", bits)
		}
	}
}

func buffer(bits int, samples ...int32) *Buffer {
	return &Buffer{Format: Format{SampleRate: 8000, Channels: 1, Bits: bits}, Int: [][]int32{samples}}
}

func TestConvert(t *testing.T) {
	src := buffer(16, -32768, -1, 0, 1, 127, 128, 32767)
	var f, back, small, wide Buffer
	Convert(&f, src, 0)
	if !slices.Equal(f.Float[0], []float32{-1, -1. / 32768, 0, 1. / 32768, 127. / 32768, 128. / 32768, 32767. / 32768}) {
		t.Error("to float:", f.Float[0])
	}
	Convert(&back, &f, 16)
	if !slices.Equal(back.Int[0], src.Int[0]) {
		t.Error("back to 16 bits:", back.Int[0])
	}
	Convert(&small, src, 8)
	if !slices.Equal(small.Int[0], []int32{-128, 0, 0, 0, 0, 1, 127}) {
		t.Error("to 8 bits:", small.Int[0])
	}
	Convert(&wide, src, 32)
	Convert(&back, &wide, 16)
	if !slices.Equal(back.Int[0], src.Int[0]) {
		t.Error("over 32 bits:", back.Int[0])
	}
	Convert(&f, &wide, 0)
	Convert(&back, &f, 32)
	if !slices.Equal(back.Int[0], wide.Int[0]) {
		t.Error("over float and 32 bits:", back.Int[0])
	}
}

// Dither must keep the average of a constant that lies between two steps.
func TestDither(t *testing.T) {
	const n = 200000
	src := NewBuffer(Format{SampleRate: 8000, Channels: 1, Bits: 24}, n)
	for i := range src.Int[0] {
		src.Int[0][i] = 1000*256 + 77
	}
	var d Ditherer
	var f, out Buffer
	Convert(&f, src, 0)
	for _, b := range []*Buffer{src, &f} {
		d.Convert(&out, b, 16)
		var sum, square float64
		for _, v := range out.Int[0] {
			e := float64(v) - 1000 - 77./256
			sum += e
			square += e * e
		}
		if mean, power := sum/n, square/n; math.Abs(mean) > 0.01 || math.Abs(power-0.25) > 0.01 {
			t.Errorf("mean error %.4f, want 0; power %.4f, want 0.25", mean, power)
		}
	}
}

func TestRemix(t *testing.T) {
	f := Format{SampleRate: 48000, Channels: 6, Bits: 16}
	src := NewBuffer(f, 3)
	for c := range src.Int {
		for i := range src.Int[c] {
			src.Int[c][i] = 32767
		}
	}
	var out, float, mono Buffer
	Remix(&out, src, Stereo)
	if out.Channels != 2 || out.Int[0][0] != 32767 || out.Int[1][2] != 32767 {
		t.Error("full scale 5.1 to stereo:", out.Int)
	}
	clear(src.Int[0])
	Remix(&out, src, Stereo)
	// The left channel lacks 1 of 1 + 0.7071 + 0.7071.
	if want := int32(math.Round(32767 * math.Sqrt2 / (1 + math.Sqrt2))); out.Int[0][0] != want {
		t.Errorf("left channel is %d, want %d", out.Int[0][0], want)
	}
	Convert(&float, src, 0)
	var fo, back Buffer
	Remix(&fo, &float, Stereo)
	Convert(&back, &fo, 16)
	if d := back.Int[0][0] - out.Int[0][0]; d < -1 || d > 1 {
		t.Error("float and integer differ by", d)
	}
	Remix(&mono, buffer(16, 1, 2, 3), Stereo)
	if !slices.Equal(mono.Int[0], []int32{1, 2, 3}) || !slices.Equal(mono.Int[1], []int32{1, 2, 3}) {
		t.Error("mono to stereo:", mono.Int)
	}
	// Every known layout must reach every other one without losing a channel
	// other than the low frequencies.
	for from := 1; from <= 8; from++ {
		for to := 1; to <= 8; to++ {
			a, b := DefaultLayout(from), DefaultLayout(to)
			m := mixMatrix(a, from, b)
			for c := range from {
				var sum float32
				for _, row := range m {
					sum += row[c]
				}
				if sum == 0 && c != a.Index(LowFrequency) {
					t.Errorf("%d to %d channels: channel %d is lost", from, to, c)
				}
			}
		}
	}
}

func TestLayout(t *testing.T) {
	if i := Surround51.Index(LowFrequency); i != 3 {
		t.Error("LowFrequency is channel", i)
	}
	if Stereo.Index(FrontCenter) != -1 || Stereo.Index(Stereo) != -1 {
		t.Error("Index finds speakers that are not there")
	}
	f := Format{SampleRate: 44100, Channels: 2}
	for _, n := range []int64{0, 1, 44099, 44100, 1 << 40} {
		if d := f.Duration(n); f.Samples(d+1) != n {
			t.Errorf("%d samples last %v, which is %d samples", n, d, f.Samples(d+1))
		}
	}
}
