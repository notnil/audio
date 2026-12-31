package vorbis

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
)

// signal is music of a kind: chords with a beat and some noise.
func signal(rate, channels, n int) *audio.Buffer {
	b := audio.NewBuffer(audio.Format{SampleRate: rate, Channels: channels}, n)
	seed := uint32(7)
	for c := range b.Float {
		for i := range b.Float[c] {
			t := float64(i) / float64(rate)
			v := 0.
			for k, f := range []float64{220, 277.18, 329.63, 1760, 3000} {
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

// song returns real music.
func song(t testing.TB, channels, n int) *audio.Buffer {
	t.Helper()
	b, err := flac.Decode(bytes.NewReader(read(t, "../opus/testdata/song.flac")))
	if err != nil {
		t.Fatal(err)
	}
	out := audio.NewBuffer(audio.Format{SampleRate: b.SampleRate, Channels: channels}, n)
	for c, s := range out.Float {
		for i := range s {
			s[i] = float32(b.Int[c%b.Channels][(i+c/2*77)%b.Len()]) / float32(int(1)<<(b.Bits-1))
		}
	}
	return out
}

// level returns how far the error is below the sound in dB, for the worst channel.
func level(got, want *audio.Buffer) float64 {
	worst := math.Inf(1)
	for c := range want.Float {
		var sound, noise float64
		for i, v := range want.Float[c] {
			d := float64(got.Float[c][i] - v)
			sound += float64(v) * float64(v)
			noise += d * d
		}
		worst = min(worst, 10*math.Log10(sound/noise))
	}
	return worst
}

func TestEncode(t *testing.T) {
	for _, channels := range []int{1, 2, 3, 6, 8} {
		for _, rate := range []int{8000, 11025, 16000, 22050, 32000, 44100, 48000, 96000, 192000} {
			if testing.Short() && (channels+rate/1000)%4 != 0 {
				continue
			}
			t.Run(fmt.Sprint(channels, rate), func(t *testing.T) {
				t.Parallel()
				src := signal(rate, channels, 2*rate+17)
				before := 0.
				for _, k := range []float64{1, 2, 4} {
					bitrate := int(k * float64(min(rate, 48000)*channels))
					var file bytes.Buffer
					if err := Encode(&file, src, &Options{Bitrate: bitrate}); err != nil {
						t.Fatal(err)
					}
					size := 0
					_, list := packets(t, file.Bytes())
					for _, p := range list {
						size += len(p)
					}
					if float64(size*4) > float64(bitrate)*1.15+float64(2600*channels) {
						t.Errorf("%d bit/s instead of %d", size*4, bitrate)
					}
					got, err := Decode(&file)
					if err != nil {
						t.Fatal(err)
					}
					if got.Len() != src.Len() || got.SampleRate != rate || got.Channels != channels {
						t.Fatalf("%v with %d samples instead of %v with %d", got.Format, got.Len(), src.Format, src.Len())
					}
					db := level(got, src)
					if db < before {
						t.Errorf("%.1f dB at %d bit/s, but %.1f dB with less", db, bitrate, before)
					}
					before = db
				}
				if before < 9 {
					t.Errorf("only %.1f dB", before)
				}
			})
		}
	}
}

// TestFormats makes headers for everything that is allowed.
func TestFormats(t *testing.T) {
	step := 20
	if testing.Short() {
		step = 3
	}
	for rate := 1000; rate <= 768000; rate += rate/step + 1 {
		for _, bitrate := range []int{0, 1, 30000, 100000, 1 << 30} {
			for channels := 1; channels <= 2; channels++ {
				if _, err := NewEncoder(audio.Format{SampleRate: rate, Channels: channels}, &Options{Bitrate: bitrate}); err != nil {
					t.Error(err)
				}
			}
		}
	}
	for channels := 1; channels <= 255; channels += 1 + channels/9 {
		var file bytes.Buffer
		src := signal(48000, channels, 1500)
		if err := Encode(&file, src, nil); err != nil {
			t.Fatal(channels, err)
		}
		if got, err := Decode(&file); err != nil || got.Len() != src.Len() || got.Channels != channels {
			t.Fatal(channels, got.Format, err)
		}
	}
}

// TestSame checks that the output depends on nothing but the sound.
func TestSame(t *testing.T) {
	hash := sha256.New()
	for i, o := range []Options{{}, {Bitrate: 60000}, {Bitrate: 250000}, {Bitrate: 200000}} {
		src := song(t, []int{2, 1, 2, 6}[i], 700001)
		if i == 0 {
			src = signal(44100, 2, 700001)
		}
		var want []byte
		for j, size := range []int{src.Len(), src.Len(), 1000, 77777} {
			var file bytes.Buffer
			o.Workers = 1 + j*j
			w, err := NewWriter(&file, src.Format, &o)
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
				t.Fatalf("%+v: %d samples at a time change the output", o, size)
			}
		}
	}
	// Other processors fuse operations on floating point numbers. A change of the
	// encoder that changes its output needs another value here.
	const want = "1767127bb2c3f961"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want && (runtime.GOARCH == "amd64" || runtime.GOARCH == "386") {
		t.Errorf("the output has changed: its hash is %s", got)
	}
}

// TestPackets uses the encoder without files.
func TestPackets(t *testing.T) {
	src := signal(48000, 2, 100000)
	e, err := NewEncoder(src.Format, nil)
	if err != nil {
		t.Fatal(err)
	}
	c, err := ParseConfig(e.Config().Append(nil))
	if err != nil {
		t.Fatal(err)
	}
	d, err := NewDecoder(c)
	if err != nil {
		t.Fatal(err)
	}
	a, err := e.Encode(src)
	if err != nil {
		t.Fatal(err)
	}
	b, err := e.Flush()
	if err != nil {
		t.Fatal(err)
	}
	all := &audio.Buffer{Format: d.Format()}
	for _, p := range slices.Concat(a, b) {
		x, err := d.Decode(p)
		if err != nil {
			t.Fatal(err)
		}
		all.Append(x)
	}
	if all.Len() < src.Len() || all.Len() > src.Len()+4096 {
		t.Errorf("%d samples from %d", all.Len(), src.Len())
	}
	if db := level(all.Slice(0, src.Len()), src); db < 9 {
		t.Errorf("only %.1f dB", db)
	}
	if _, err := e.Encode(src); err == nil {
		t.Error("Encode after Flush works")
	}
}

func TestStrange(t *testing.T) {
	f := audio.Format{SampleRate: 44100, Channels: 2}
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
		"noise":      func(i int) float32 { return float32(int32(uint32(i*i)*2654435761)) / (1 << 31) },
	} {
		b := audio.NewBuffer(f, 60000)
		for i := range b.Float[0] {
			b.Float[0][i] = fn(i)
			if i%2 == 0 {
				b.Float[1][i] = -fn(i / 2)
			}
		}
		for _, bitrate := range []int{1, 24000, 128000, 1 << 30} {
			var file bytes.Buffer
			if err := Encode(&file, b, &Options{Bitrate: bitrate}); err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if got, err := Decode(&file); err != nil || got.Len() != b.Len() {
				t.Errorf("%s: %d samples, %v", name, got.Len(), err)
			}
		}
	}
	for _, n := range []int{0, 1, 127, 128, 129, 1023, 1024, 1025, 2048, 5760} {
		var file bytes.Buffer
		if err := Encode(&file, signal(44100, 2, n), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() != n {
			t.Errorf("%d samples: %v", n, err)
		}
	}
	for _, bad := range []audio.Format{{SampleRate: 48000, Channels: 256}, {Channels: 2}, {SampleRate: 48000}, {SampleRate: 999, Channels: 1}, {SampleRate: 1 << 30, Channels: 1}} {
		if _, err := NewEncoder(bad, nil); err == nil {
			t.Errorf("%v is fine", bad)
		}
	}
	for _, rate := range []int{1000, 1500, 4000, 384000, 768000} {
		var file bytes.Buffer
		src := signal(rate, 1, 5000)
		if err := Encode(&file, src, nil); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() != src.Len() {
			t.Errorf("%d Hz: %v", rate, err)
		}
	}
}

func TestWriter(t *testing.T) {
	src := signal(44100, 2, 200000)
	m := &audio.Metadata{
		Tags:     []audio.Tag{{Name: "TITLE", Value: "Ein Stück"}},
		Pictures: []audio.Picture{{MIME: "image/png", Data: bytes.Repeat([]byte{1, 2, 3}, 40000)}},
	}
	var file bytes.Buffer
	w, err := NewWriter(&file, src.Format, &Options{Metadata: m})
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(signal(48000, 2, 10)); err == nil {
		t.Error("another sample rate works")
	}
	if err := w.Write(src); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		if err := w.Close(); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Write(src); err == nil {
		t.Error("Write after Close works")
	}
	r, err := audio.Open(bytes.NewReader(file.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if r.Len() != int64(src.Len()) {
		t.Errorf("%d samples instead of %d", r.Len(), src.Len())
	}
	if got := r.(*Reader).Metadata(); got.Get("TITLE") != "Ein Stück" || len(got.Pictures) != 1 || !bytes.Equal(got.Pictures[0].Data, m.Pictures[0].Data) {
		t.Errorf("other tags or pictures: %q, %d", got.Tags, len(got.Pictures))
	}
	w, _ = NewWriter(failing{}, src.Format, nil)
	if err := w.Write(src); err == nil {
		t.Error("no error from the writer underneath")
	}
	if err := w.Close(); err == nil {
		t.Error("the error is lost")
	}

	// Samples of integers are the same sound.
	ints := &audio.Buffer{}
	audio.Convert(ints, src, 16)
	back := &audio.Buffer{}
	audio.Convert(back, ints, 0)
	var a, b bytes.Buffer
	if err := Encode(&a, ints, nil); err != nil {
		t.Fatal(err)
	}
	if err := Encode(&b, back, nil); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a.Bytes(), b.Bytes()) {
		t.Error("integers make another file")
	}
}

type failing struct{}

func (failing) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }

// TestPrograms decodes with other programs, where they are installed.
func TestPrograms(t *testing.T) {
	dir := t.TempDir()
	for channels := 1; channels <= 8; channels++ {
		for _, rate := range []int{8000, 22050, 44100, 48000} {
			src := signal(rate, channels, rate+123)
			var file bytes.Buffer
			if err := Encode(&file, src, nil); err != nil {
				t.Fatal(err)
			}
			name := filepath.Join(dir, "x.ogg")
			if err := os.WriteFile(name, file.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
			ours, err := Decode(&file)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range [][]string{
				{"oggdec", "-Q", "-R", "-b", "16", "-o", filepath.Join(dir, "x.raw"), name},
				{"ffmpeg", "-v", "error", "-y", "-i", name, "-f", "s16le", filepath.Join(dir, "x.raw")},
			} {
				if _, err := exec.LookPath(c[0]); err != nil {
					continue
				}
				if out, err := exec.Command(c[0], c[1:]...).CombinedOutput(); err != nil || len(out) > 0 {
					t.Fatalf("%s: %v: %s", c[0], err, out)
				}
				b := read(t, filepath.Join(dir, "x.raw"))
				if len(b) != ours.Len()*channels*2 {
					t.Fatalf("%s has %d samples, not %d", c[0], len(b)/channels/2, ours.Len())
				}
				if channels > 2 {
					continue // other order of channels
				}
				for i := range ours.Len() * channels {
					theirs := float64(int16(uint16(b[2*i]) | uint16(b[2*i+1])<<8))
					if mine := float64(ours.Float[i%channels][i/channels]) * 32768; math.Abs(mine-theirs) > 1.1 && math.Abs(mine) < 32766 {
						t.Fatalf("%s, %d channels, %d Hz: %v at %d instead of %v", c[0], channels, rate, theirs, i/channels, mine)
					}
				}
			}
		}
	}
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples to begin with, just enough of them"), uint32(0), uint16(400))
	f.Add([]byte("\x00\x10\x20\x30\x40\x30\x20\x10\x00\xf0\xe0\xd0\xc0\xd0\xe0\xf0"), uint32(0x12345678), uint16(2000))
	f.Fuzz(func(t *testing.T, data []byte, kind uint32, step uint16) {
		if len(data) == 0 {
			return
		}
		bit := func(n int) int { v := int(kind) & (1<<n - 1); kind >>= n; return v }
		o := Options{Bitrate: 200 * bit(12), Workers: 1 + bit(1)}
		format := audio.Format{SampleRate: []int{8000, 22050, 44100, 96000}[bit(2)], Channels: 1 + bit(2)}
		size := 1 + bit(13)
		src := audio.NewBuffer(format, 12000+bit(2))
		for c, s := range src.Float {
			for i := range s {
				s[i] = float32(int8(data[(i*int(step)/9970+c)%len(data)])) / 100
			}
		}
		var file bytes.Buffer
		w, err := NewWriter(&file, src.Format, &o)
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
		r, err := NewReader(&file)
		if err != nil {
			t.Fatal(err)
		}
		r.Workers = 1
		if got, err := audio.ReadAll(r); err != nil || got.Len() != src.Len() {
			t.Fatalf("%+v: %d samples instead of %d: %v", o, got.Len(), src.Len(), err)
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	src := song(b, 2, 10*48000)
	b.ReportAllocs()
	for b.Loop() {
		if err := Encode(io.Discard, src, &Options{Workers: 1}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(src.Len())/float64(src.SampleRate)*float64(b.N)/b.Elapsed().Seconds(), "xrealtime")
}
