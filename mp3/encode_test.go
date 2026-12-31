package mp3

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"

	"github.com/notnil/audio"
)

var rates = []int{8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000}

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
	for _, channels := range []int{1, 2} {
		for _, rate := range rates {
			t.Run(fmt.Sprint(channels, rate), func(t *testing.T) {
				t.Parallel()
				src := signal(rate, channels, 2*rate+17)
				for _, constant := range []bool{false, true} {
					before := 0.
					for _, k := range []float64{0.75, 1.5, 3} {
						bitrate := int(k * float64(rate*channels))
						var file bytes.Buffer
						if err := Encode(&file, src, &Options{Bitrate: bitrate, Constant: constant}); err != nil {
							t.Fatal(err)
						}
						least := 8000
						if rate >= 32000 {
							least = 32000
						}
						if got := file.Len() * 4; float64(got) > float64(max(bitrate, least))*1.2+8000 {
							t.Errorf("%d bit/s instead of %d, constant %v", got, bitrate, constant)
						}
						got, err := Decode(&file)
						if err != nil {
							t.Fatal(err)
						}
						if got.Len() != src.Len() || got.Channels != channels || got.SampleRate != rate {
							t.Fatalf("%v with %d samples became %v with %d", src.Format, src.Len(), got.Format, got.Len())
						}
						db := level(got, src)
						if db < before-1 || k == 3 && db < 13 {
							t.Errorf("%d bit/s, constant %v: only %.1f dB after %.1f", bitrate, constant, db, before)
						}
						before = db
					}
				}
			})
		}
	}
}

// TestPackets checks the encoder and decoder without files.
func TestPackets(t *testing.T) {
	src := signal(44100, 2, 50000)
	e, err := NewEncoder(src.Format, &Options{Bitrate: 128000, Constant: true})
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
	d := NewDecoder()
	all := &audio.Buffer{Format: src.Format}
	for _, p := range append(a, b...) {
		if len(p) != 417 && len(p) != 418 {
			t.Fatalf("a frame of %d bytes", len(p))
		}
		x, err := d.Decode(p)
		if err != nil {
			t.Fatal(err)
		}
		all.Append(x)
	}
	if n := all.Len() - src.Len(); n < delay {
		t.Fatalf("%d samples more", n)
	}
	if db := level(all.Slice(delay, delay+src.Len()), src); db < 12 {
		t.Errorf("only %.1f dB", db)
	}
	if _, err := e.Encode(src); err == nil {
		t.Error("Encode after Flush works")
	}
}

// TestSame checks that the output depends on nothing but the sound.
func TestSame(t *testing.T) {
	src := signal(44100, 2, 100000)
	hash := sha256.New()
	for _, o := range []Options{{Bitrate: 48000}, {Bitrate: 128000}, {Bitrate: 128000, Constant: true}, {Bitrate: 320000}} {
		var want []byte
		for i, size := range []int{100000, 100000, 1000, 5000, 77777} {
			var file memory
			o.Workers = 1 + i*i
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
				want = file.b
				hash.Write(want)
			} else if !bytes.Equal(file.b, want) {
				t.Fatalf("%+v: %d samples at a time change the output", o, size)
			}
		}
	}
	// Other processors fuse operations on floating point numbers. A change of the
	// encoder that changes its output needs another value here.
	const want = "fe73ce4f58c8676e"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want && (runtime.GOARCH == "amd64" || runtime.GOARCH == "386") {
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
		"noise":      func(i int) float32 { return float32(int32(uint32(i)*2654435761*uint32(i))) / (1 << 31) },
		"tiny":       func(i int) float32 { return float32(i%7) * 1e-12 },
		"huge":       func(i int) float32 { return float32(i%7) * 1e37 },
		"infinite":   func(i int) float32 { return float32(math.Inf(i%2*2 - 1)) },
		"no numbers": func(i int) float32 { return float32(math.NaN()) },
	} {
		b := audio.NewBuffer(f, 20000)
		for i := range b.Float[0] {
			b.Float[0][i] = fn(i)
		}
		for _, o := range []Options{{}, {Bitrate: 32000}, {Bitrate: 32000, Constant: true}, {Bitrate: 320000}, {Bitrate: 320000, Constant: true}} {
			var file bytes.Buffer
			if err := Encode(&file, b, &o); err != nil {
				t.Errorf("%s: %v", name, err)
				continue
			}
			if got, err := Decode(&file); err != nil || got.Len() != b.Len() {
				t.Errorf("%s, %+v: %v", name, o, err)
			}
		}
	}
	for _, f := range []audio.Format{{SampleRate: 96000, Channels: 2}, {SampleRate: 48000, Channels: 3}, {}} {
		if _, err := NewEncoder(f, nil); err == nil {
			t.Errorf("%v is fine", f)
		}
	}
	for _, n := range []int{0, 1, 46, 47, 48, 575, 576, 1151, 1152, 1153} {
		var file bytes.Buffer
		if err := Encode(&file, signal(48000, 2, n), nil); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() != n {
			t.Errorf("%d samples became %d, %v", n, b.Len(), err)
		}
	}
}

// TestWriter checks what is around the frames.
func TestWriter(t *testing.T) {
	src := signal(44100, 2, 60000)
	m := &audio.Metadata{Tags: []audio.Tag{{Name: "TITLE", Value: "Größe"}, {Name: "ARTIST", Value: "Nobody"}}}
	var file bytes.Buffer
	if err := Encode(&file, src, &Options{Metadata: m}); err != nil {
		t.Fatal(err)
	}
	r, err := NewReader(bytes.NewReader(file.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if got := r.Metadata(); got == nil || !reflect.DeepEqual(got.Tags, m.Tags) {
		t.Errorf("the tags are now %+v", got)
	}
	if r.Len() != int64(src.Len()) {
		t.Errorf("%d samples", r.Len())
	}

	// A writer that cannot seek.
	var stream bytes.Buffer
	w, err := NewWriter(&stream, src.Format, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(src); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	got, err := Decode(&stream)
	if err != nil || got.Len() < src.Len() || got.Len() > src.Len()+4000 {
		t.Fatalf("%d samples became %d, %v", src.Len(), got.Len(), err)
	}
	if db := level(got.Slice(0, src.Len()), src); db < 15 {
		t.Errorf("only %.1f dB", db)
	}
	if w.Write(src) == nil {
		t.Error("Write after Close works")
	}
}

// TestFFmpeg compares what FFmpeg makes of the files, if it is there.
func TestFFmpeg(t *testing.T) {
	program, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("no ffmpeg")
	}
	for i, rate := range rates {
		t.Run(fmt.Sprint(rate), func(t *testing.T) {
			t.Parallel()
			for _, bitrate := range []int{24000, 64000, 160000, 320000} {
				channels := 1 + i%2
				src := signal(rate, channels, 60000)
				var file bytes.Buffer
				if err := Encode(&file, src, &Options{Bitrate: bitrate, Constant: bitrate == 64000}); err != nil {
					t.Fatal(err)
				}
				name := filepath.Join(t.TempDir(), "x.mp3")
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
				if len(raw) != 4*channels*src.Len() {
					t.Fatalf("FFmpeg gives %d bytes for %d samples", len(raw), src.Len())
				}
				got, err := Decode(&file)
				if err != nil {
					t.Fatal(err)
				}
				most := 0.
				for c := range channels {
					for i, v := range got.Float[c] {
						at := 4 * (i*channels + c)
						w := math.Float32frombits(uint32(raw[at]) | uint32(raw[at+1])<<8 | uint32(raw[at+2])<<16 | uint32(raw[at+3])<<24)
						most = max(most, math.Abs(float64(v-w)))
					}
				}
				if most > 1e-5 {
					t.Errorf("%d bit/s: a difference of %g", bitrate, most)
				}
			}
		})
	}
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples to begin with, just enough of them"), uint8(1), uint16(400))
	f.Fuzz(func(t *testing.T, data []byte, kind uint8, step uint16) {
		if len(data) == 0 {
			return
		}
		// Stretch the data so that there are several frames.
		src := audio.NewBuffer(audio.Format{SampleRate: rates[kind>>4%9], Channels: 1 + int(kind)&1}, 5000)
		for c, s := range src.Float {
			for i := range s {
				s[i] = float32(int8(data[(i*int(step)/997+c)%len(data)])) / 100
			}
		}
		o := &Options{Bitrate: 8000 + int(step)*5, Constant: kind&2 != 0, Workers: 1}
		var file bytes.Buffer
		if err := Encode(&file, src, o); err != nil {
			t.Fatal(err)
		}
		if b, err := Decode(&file); err != nil || b.Len() != src.Len() {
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
