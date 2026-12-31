package aac

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/notnil/audio"
)

// signal is music of a kind: chords with a beat and some noise.
func signal(rate, channels, n int) *audio.Buffer {
	b := audio.NewBuffer(audio.Format{SampleRate: rate, Channels: channels}, n)
	seed := uint32(7)
	for c := range b.Float {
		for i := range b.Float[c] {
			t := float64(i) / float64(rate)
			v := 0.
			for k, f := range []float64{220, 277.18, 329.63, 1760, 5000} {
				v += math.Sin(2*math.Pi*f*t+float64(c*k)) / float64(k+3)
			}
			beat := math.Mod(t, 0.25)
			seed = seed*1664525 + 1013904223
			noise := float64(int32(seed)) / (1 << 31)
			b.Float[c][i] = float32(0.3*v + 0.4*noise*math.Exp(-beat*60) + 0.003*noise)
		}
	}
	return b
}

// level returns how far the error is below the sound in dB.
func level(t *testing.T, got, want *audio.Buffer) float64 {
	t.Helper()
	if got.Channels != want.Channels || got.SampleRate != want.SampleRate || got.Len() < want.Len()+Delay {
		t.Fatalf("%v with %d samples became %v with %d", want.Format, want.Len(), got.Format, got.Len())
	}
	worst := math.Inf(1)
	for c := range want.Float {
		if c == 3 && want.Channels >= 6 {
			continue // this channel only has low frequencies
		}
		db, _ := difference(want.Float[c], got.Float[c][Delay:][:want.Len()])
		worst = min(worst, -db)
	}
	return worst
}

func TestEncode(t *testing.T) {
	for channels := 1; channels <= 6; channels++ {
		for _, rate := range []int{8000, 16000, 22050, 32000, 44100, 48000, 64000, 96000} {
			src := signal(rate, channels, rate)
			before := 0.
			for _, k := range []float64{0.75, 1.5, 3} {
				bitrate := int(k * float64(rate*channels))
				var file bytes.Buffer
				if err := Encode(&file, src, &Options{Bitrate: bitrate}); err != nil {
					t.Fatal(err)
				}
				if got := file.Len() * 8; float64(got) > float64(bitrate)*1.25+8000 {
					t.Errorf("%d channels, %d Hz: %d bits instead of %d", channels, rate, got, bitrate)
				}
				got, err := Decode(&file)
				if err != nil {
					t.Fatal(err)
				}
				db := level(t, got, src)
				if db < before || k == 3 && db < 14 {
					t.Errorf("%d channels, %d Hz, %d bit/s: only %.1f dB", channels, rate, bitrate, db)
				}
				before = db
			}
		}
	}
}

// TestPackets checks the encoder and decoder without files, with seven and eight
// channels as well.
func TestPackets(t *testing.T) {
	for channels := 1; channels <= 8; channels++ {
		src := signal(48000, channels, 30000)
		e, err := NewEncoder(src.Format, nil)
		if err != nil {
			t.Fatal(err)
		}
		d, err := NewDecoder(e.Config())
		if err != nil {
			t.Fatal(err)
		}
		a, err := e.Encode(src)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := e.Flush()
		all := &audio.Buffer{Format: src.Format}
		for _, p := range append(a, b...) {
			x, err := d.Decode(p)
			if err != nil {
				t.Fatal(err)
			}
			all.Append(x)
		}
		if db := level(t, all, src); db < 6 {
			t.Errorf("%d channels: only %.1f dB", channels, db)
		}
	}
}

// TestSame checks that the output depends on nothing but the sound.
func TestSame(t *testing.T) {
	src := signal(44100, 2, 100000)
	hash := sha256.New()
	for _, bitrate := range []int{32000, 128000, 320000} {
		var want []byte
		for i, size := range []int{100000, 100000, 1000, 5000, 77777} {
			var file bytes.Buffer
			w, err := NewWriter(&file, src.Format, &Options{Bitrate: bitrate, Workers: 1 + i*i})
			if err != nil {
				t.Fatal(err)
			}
			for at := 0; at < src.Len(); at += size {
				if err := w.Write(src.Slice(at, min(at+size, src.Len()))); err != nil {
					t.Fatal(err)
				}
			}
			if err := w.Close(); err != nil {
				t.Fatal(err)
			}
			if want == nil {
				want = file.Bytes()
				hash.Write(want)
			} else if !bytes.Equal(file.Bytes(), want) {
				t.Fatalf("%d bit/s: %d samples at a time change the output", bitrate, size)
			}
		}
	}
	// Other processors fuse operations on floating point numbers. A change of the
	// encoder that changes its output needs another value here.
	const want = "5d992a8735caaf32"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want && runtime.GOARCH == "amd64" {
		t.Errorf("the output has changed: its hash is %s", got)
	}
}

func TestStrange(t *testing.T) {
	f := audio.Format{SampleRate: 48000, Channels: 2}
	for name, fn := range map[string]func(i int) float32{
		"silence": func(int) float32 { return 0 },
		"loud":    func(i int) float32 { return float32(i/50%2)*40 - 20 },
		"pulses": func(i int) float32 {
			if i%3000 == 0 {
				return 1
			}
			return 0
		},
		"tiny":       func(i int) float32 { return float32(i%7) * 1e-12 },
		"infinite":   func(i int) float32 { return float32(math.Inf(i%2*2 - 1)) },
		"no numbers": func(i int) float32 { return float32(math.NaN()) },
	} {
		b := audio.NewBuffer(f, 20000)
		for i := range b.Float[0] {
			b.Float[0][i] = fn(i)
		}
		var file bytes.Buffer
		if err := Encode(&file, b, nil); err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if _, err := Decode(&file); err != nil {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := NewEncoder(audio.Format{SampleRate: 48000, Channels: 6, Layout: audio.Surround30 | audio.LowFrequency | audio.BackLeft | audio.BackRight}, nil); err != nil {
		t.Error(err)
	}
	var file bytes.Buffer
	if err := Encode(&file, audio.NewBuffer(f, 0), nil); err != nil || file.Len() != 0 {
		t.Errorf("no samples: %v, %d bytes", err, file.Len())
	}
	for _, n := range []int{1, 1023, 1024, 1025} {
		file.Reset()
		if err := Encode(&file, signal(48000, 2, n), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() < n+Delay {
			t.Errorf("%d samples became %d, %v", n, b.Len(), err)
		}
	}
}

// TestFFmpeg compares what FFmpeg makes of the files, if it is there.
func TestFFmpeg(t *testing.T) {
	program, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("no ffmpeg")
	}
	for channels := 1; channels <= 6; channels++ {
		for _, bitrate := range []int{24000 * channels, 192000 * channels} {
			src := signal(44100, channels, 100000)
			name := filepath.Join(t.TempDir(), "x.aac")
			var file bytes.Buffer
			if err := Encode(&file, src, &Options{Bitrate: bitrate}); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(name, file.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
			var messages bytes.Buffer
			c := exec.Command(program, "-v", "error", "-i", name, "-f", "f32le", "-")
			c.Stderr = &messages
			raw, err := c.Output()
			if err != nil || messages.Len() > 0 {
				t.Fatalf("%v: %s", err, messages.Bytes())
			}
			got, err := Decode(&file)
			if err != nil {
				t.Fatal(err)
			}
			if len(raw) != 4*channels*got.Len() {
				t.Fatalf("FFmpeg gives %d bytes for %d samples", len(raw), got.Len())
			}
			for c := range channels {
				var ours, theirs, most float64
				for i, v := range got.Float[c] {
					at := 4 * (i*channels + c)
					w := math.Float32frombits(uint32(raw[at]) | uint32(raw[at+1])<<8 | uint32(raw[at+2])<<16 | uint32(raw[at+3])<<24)
					ours += float64(v * v)
					theirs += float64(w * w)
					most = max(most, math.Abs(float64(v-w)))
				}
				// Only the noise that replaces sound differs. There is none at high
				// rates.
				limit := 1e-5
				if bitrate < 50000*channels {
					limit = 1
				}
				if db := 10 * math.Log10(ours/theirs); math.Abs(db) > 0.05 || most > limit {
					t.Errorf("%d channels, %d bit/s, channel %d: %.3f dB louder, difference of %g", channels, bitrate, c, db, most)
				}
			}
		}
	}
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples to begin with, just enough of them"), uint8(1), uint16(400))
	f.Fuzz(func(t *testing.T, data []byte, kind uint8, step uint16) {
		if len(data) == 0 {
			return
		}
		// Stretch the data so that there are several frames.
		src := audio.NewBuffer(audio.Format{SampleRate: rates[kind>>4%12], Channels: 1 + int(kind)&3%2}, 5000)
		for c, s := range src.Float {
			for i := range s {
				s[i] = float32(int8(data[(i*int(step)/997+c)%len(data)])) / 100
			}
		}
		var file bytes.Buffer
		if err := Encode(&file, src, &Options{Bitrate: 8000 + int(step)*4, Workers: 1}); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() < src.Len()+Delay {
			t.Fatal(err)
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	src := signal(44100, 2, 10*44100)
	for b.Loop() {
		if err := Encode(new(bytes.Buffer), src, &Options{Workers: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(10*float64(b.N)/b.Elapsed().Seconds(), "xrealtime")
}
