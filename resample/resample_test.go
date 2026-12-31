package resample

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/wav"
)

func tone(rate, n int, freq float64) *audio.Buffer {
	b := audio.NewBuffer(audio.Format{SampleRate: rate, Channels: 1}, n)
	for i := range b.Float[0] {
		b.Float[0][i] = float32(0.5 * math.Sin(2*math.Pi*freq*float64(i)/float64(rate)))
	}
	return b
}

// level returns the power of the difference from a tone in dB, relative to it.
// The ends do not count.
func level(b *audio.Buffer, freq, amplitude float64) float64 {
	n := b.Len()
	sum, count := 0.0, 0
	for i := n / 4; i < 3*n/4; i++ {
		want := amplitude * math.Sin(2*math.Pi*freq*float64(i)/float64(b.SampleRate))
		d := float64(b.Float[0][i]) - want
		sum += d * d
		count++
	}
	return 10 * math.Log10(sum/float64(count)/0.125+1e-20)
}

func TestTones(t *testing.T) {
	limits := []float64{High: -118, Fast: -88, Best: -133}
	for _, rates := range [][2]int{{44100, 48000}, {48000, 44100}, {8000, 48000}, {96000, 44100}, {44100, 44101}, {48000, 47999}, {11025, 16000}, {192000, 8000}} {
		for q, p := range qualities {
			from, to := rates[0], rates[1]
			low := float64(min(from, to)) / 2
			for _, share := range []float64{0.01, 0.5, p.keep} {
				freq := low * share
				out, err := Buffer(tone(from, from/2, freq), to, &Options{Quality: Quality(q)})
				if err != nil {
					t.Fatal(err)
				}
				if want := (from/2*to + from - 1) / from; out.Len() != want {
					t.Fatalf("%d to %d Hz: %d samples, want %d", from, to, out.Len(), want)
				}
				if l := level(out, freq, 0.5); l > limits[q] {
					t.Errorf("%d to %d Hz, quality %d, %.0f Hz: error at %.1f dB", from, to, q, freq, l)
				}
			}
			if from > to*11/10 {
				// What the new rate cannot have must be gone.
				out, err := Buffer(tone(from, from/2, low*1.02), to, &Options{Quality: Quality(q)})
				if err != nil {
					t.Fatal(err)
				}
				if l := level(out, 0, 0); l > limits[q] {
					t.Errorf("%d to %d Hz, quality %d: alias at %.1f dB", from, to, q, l)
				}
			}
		}
	}
}

func noise(f audio.Format, n int) *audio.Buffer {
	rnd := rand.New(rand.NewPCG(1, 2))
	b := audio.NewBuffer(f, n)
	for _, s := range b.Int {
		for i := range s {
			s[i] = int32(rnd.Uint32()) >> (34 - f.Bits)
		}
	}
	for _, s := range b.Float {
		for i := range s {
			s[i] = rnd.Float32() - 0.5
		}
	}
	return b
}

// The output must not depend on how the input is split or on the workers.
func TestSame(t *testing.T) {
	rnd := rand.New(rand.NewPCG(3, 4))
	for _, rate := range []int{44100, 8000, 192000, 48001} {
		for _, bits := range []int{0, 16} {
			src := noise(audio.Format{SampleRate: 48000, Channels: 2, Bits: bits}, 60000)
			want, err := Buffer(src, rate, &Options{Workers: 1})
			if err != nil {
				t.Fatal(err)
			}
			r, err := New(src.Format, rate, nil)
			if err != nil {
				t.Fatal(err)
			}
			var got, part audio.Buffer
			got.Format = r.Format()
			for lo := 0; lo < src.Len(); {
				hi := min(src.Len(), lo+rnd.IntN(3000))
				if err := r.Convert(&part, src.Slice(lo, hi)); err != nil {
					t.Fatal(err)
				}
				if part.Pos != int64(got.Len()) {
					t.Fatalf("position %d, want %d", part.Pos, got.Len())
				}
				got.Append(&part)
				lo = hi
			}
			r.Flush(&part)
			got.Append(&part)
			for c := range 2 {
				if bits == 0 && !slices.Equal(got.Float[c], want.Float[c]) || bits != 0 && !slices.Equal(got.Int[c], want.Int[c]) {
					t.Fatalf("%d Hz, %d bits: the output depends on the split", rate, bits)
				}
			}
		}
	}
}

func TestReader(t *testing.T) {
	for _, rate := range []int{44100, 96000, 48000} {
		src := noise(audio.Format{SampleRate: 48000, Channels: 2, Bits: 24}, 100000)
		want, err := Buffer(src, rate, nil)
		if err != nil {
			t.Fatal(err)
		}
		var file bytes.Buffer
		if err := wav.Encode(&file, src, nil); err != nil {
			t.Fatal(err)
		}
		w, err := wav.NewReader(bytes.NewReader(file.Bytes()))
		if err != nil {
			t.Fatal(err)
		}
		r, err := NewReader(w, rate, nil)
		if err != nil {
			t.Fatal(err)
		}
		if r.Len() != int64(want.Len()) {
			t.Fatalf("length %d, want %d", r.Len(), want.Len())
		}
		for _, at := range []int64{0, 1, 5000, 50001, r.Len() - 1} {
			if err := r.SeekTo(at); err != nil {
				t.Fatal(err)
			}
			got, err := audio.ReadAll(r)
			if err != nil {
				t.Fatal(err)
			}
			if got.Pos != at || !slices.Equal(got.Int[1], want.Int[1][at:]) {
				t.Fatalf("%d Hz from %d: wrong samples", rate, at)
			}
		}
	}
}

func TestDot(t *testing.T) {
	b := noise(audio.Format{SampleRate: 1, Channels: 2}, 512)
	for n := 32; n <= 512; n += 32 {
		if got, want := dot(b.Float[0][:n], b.Float[1][:n]), dotGo(b.Float[0][:n], b.Float[1][:n]); got != want {
			t.Fatalf("%d values: %v, want %v", n, got, want)
		}
		x, y := dot2(b.Float[0][:n], b.Float[1][:n], b.Float[1][:n])
		if x != dotGo(b.Float[0][:n], b.Float[1][:n]) || y != dotGo(b.Float[1][:n], b.Float[1][:n]) {
			t.Fatalf("%d values: two channels differ from one", n)
		}
	}
}

func BenchmarkDot(b *testing.B) {
	s := noise(audio.Format{SampleRate: 1, Channels: 2}, 192)
	b.SetBytes(192 * 4)
	for b.Loop() {
		dot(s.Float[0], s.Float[1])
	}
}

func BenchmarkBuffer(b *testing.B) {
	for q := range qualities {
		for _, to := range []int{48000, 16000} {
			b.Run(fmt.Sprintf("quality%d/%d", q, to), func(b *testing.B) {
				src := noise(audio.Format{SampleRate: 44100, Channels: 2}, 441000)
				b.ReportAllocs()
				for b.Loop() {
					if _, err := Buffer(src, to, &Options{Quality: Quality(q)}); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(10*float64(b.N)/b.Elapsed().Seconds(), "x-realtime")
			})
		}
	}
}
