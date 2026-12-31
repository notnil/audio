package opus

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
)

// scene returns speech and music in turns, a second and a half of each.
func scene(t testing.TB, channels, seconds int) *audio.Buffer {
	all := audio.NewBuffer(audio.Format{SampleRate: Rate, Channels: channels}, 0)
	var parts [3]audio.Buffer
	for i, name := range []string{"speech", "music", "song"} {
		b, err := flac.Decode(bytes.NewReader(read(t, "testdata/"+name+".flac")))
		if err != nil {
			t.Fatal(err)
		}
		audio.Convert(&parts[i], b, 0)
	}
	n := seconds * Rate
	for i := 0; all.Len() < n; i++ {
		p := &parts[i%3]
		for c := range all.Float {
			all.Float[c] = append(all.Float[c], p.Float[c%2]...)
		}
	}
	return all.Slice(0, n)
}

// steady is a chord with other notes for each channel.
func steady(f audio.Format, n int) *audio.Buffer {
	b := audio.NewBuffer(f, n)
	for c := range b.Float {
		for i := range b.Float[c] {
			t := float64(i) / float64(f.SampleRate)
			for k := 1; k < 4; k++ {
				b.Float[c][i] += float32(0.2 * math.Sin(2*math.Pi*t*float64(40*k+17*c)))
			}
		}
	}
	return b
}

func level(got, want []float32) float64 {
	var signal, noise float64
	for i, v := range want {
		d := float64(got[i] - v)
		signal += float64(v) * float64(v)
		noise += d * d
	}
	return 10 * math.Log10(signal/(noise+1e-20))
}

// TestState checks that the decoder has the state of the encoder after each packet, for
// all lengths, codecs and bandwidths.
func TestState(t *testing.T) {
	var lock sync.Mutex
	kinds := map[byte]int{}
	t.Run("all", func(t *testing.T) {
		for channels := 1; channels <= 2; channels++ {
			src := scene(t, channels, 5)
			for _, tenths := range []int{25, 50, 100, 200, 400, 600, 800, 1000, 1200} {
				t.Run(fmt.Sprint(channels, tenths), func(t *testing.T) {
					t.Parallel()
					mine := map[byte]int{}
					for i, bitrate := range []int{6000, 9000, 12000, 16000, 20000, 24000, 32000, 40000, 64000, 128000, 300000} {
						if testing.Short() && (tenths/25+i)%3 != 0 {
							continue
						}
						o := Options{
							Live: true, Bitrate: bitrate, Duration: time.Duration(tenths) * 100 * time.Microsecond,
							Constant: (tenths/25+i)%4 == 1, Speech: i%2 == 0, LowDelay: i == 7, Loss: i % 3 * 10, Pause: i%5 == 0,
							Effort: 1 + (tenths/25+i*7)%10,
						}
						e, err := NewEncoder(src.Format, &o)
						if err != nil {
							t.Fatal(err)
						}
						d, err := NewDecoder(e.Config())
						if err != nil {
							t.Fatal(err)
						}
						n, bits := tenths*Rate/10000, 0
						for at := 0; at+n <= src.Len(); at += n {
							list, err := e.Encode(src.Slice(at, at+n))
							if err != nil || len(list) != 1 {
								t.Fatalf("%d packets, %v", len(list), err)
							}
							p := list[0]
							bits += len(p) * 8
							mine[p[0]>>3]++
							b, err := d.Decode(p)
							if err != nil {
								t.Fatalf("%d channels, %+v: packet of %d bytes at %d, %x: %v", channels, o, len(p), at, p[:min(len(p), 10)], err)
							}
							if b.Len() != n {
								t.Fatalf("a packet has %d samples instead of %d", b.Len(), n)
							}
							if a, b := e.streams[0].check, d.streams[0].check; a != b {
								t.Fatalf("%d channels, %+v: at %d, the state is %x instead of %x after %x", channels, o, at, b, a, p)
							}
						}
						if got, most := bits/5, max(float64(bitrate)*1.55, 80*float64(Rate/n)); float64(got) > most {
							t.Errorf("%d channels, %+v: %d bit/s", channels, o, got)
						}
					}
					lock.Lock()
					defer lock.Unlock()
					maps.Copy(kinds, mine)
				})
			}
		}
	})
	if len(kinds) < 22 && !testing.Short() {
		t.Errorf("only %d of the 32 kinds of packets", len(kinds))
	}
}

// TestLayouts checks files of all channels and sample rates.
func TestLayouts(t *testing.T) {
	for channels := 1; channels <= 8; channels++ {
		for i, rate := range []int{8000, 22050, 44100, 48000, 96000} {
			src := steady(audio.Format{SampleRate: rate, Channels: channels}, rate+77)
			var file bytes.Buffer
			m := &audio.Metadata{
				Tags:     []audio.Tag{{Name: "TITLE", Value: "Ein Stück"}},
				Pictures: []audio.Picture{{MIME: "image/png", Data: bytes.Repeat([]byte{1, 2, 3}, 40000)}},
			}
			if err := Encode(&file, src, &Options{Bitrate: 100000 * channels, Metadata: m, Live: i%2 == 0}); err != nil {
				t.Fatal(err)
			}
			r, err := NewReader(bytes.NewReader(file.Bytes()))
			if err != nil {
				t.Fatal(err)
			}
			if want := (int64(src.Len())*Rate + int64(rate) - 1) / int64(rate); r.Len() != want {
				t.Errorf("%d Hz: %d samples instead of %d", rate, r.Len(), want)
			}
			if got := r.Metadata(); got.Get("TITLE") != "Ein Stück" || len(got.Pictures) != 1 || !bytes.Equal(got.Pictures[0].Data, m.Pictures[0].Data) {
				t.Fatalf("other tags or pictures: %q, %d, %q", got.Tags, len(got.Pictures), got.Get("TITLE"))
			}
			got, err := audio.ReadAll(r)
			if err != nil {
				t.Fatal(err)
			}
			want := steady(audio.Format{SampleRate: Rate, Channels: channels}, got.Len())
			for c := range got.Float {
				if db := level(got.Float[c][:Rate], want.Float[c][:Rate]); db < 15 {
					t.Errorf("%d Hz, channel %d of %d: only %.1f dB", rate, c, channels, db)
				}
			}
		}
	}
}

// TestSame checks that the output depends on nothing but the sound.
func TestSame(t *testing.T) {
	hash := sha256.New()
	for i, o := range []Options{{}, {Bitrate: 30000, Speech: true}, {Bitrate: 28000, Duration: 60 * time.Millisecond}, {Bitrate: 260000}} {
		channels := 1 + (i+1)%2
		if i == 3 {
			channels = 6
		}
		src := scene(t, channels, 38)
		if i == 0 {
			copy(src.Float[0][9*Rate:25*Rate], steady(src.Format, 16*Rate).Float[0]) // music on both sides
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
				r, err := NewReader(bytes.NewReader(want))
				if err != nil {
					t.Fatal(err)
				}
				r.Workers = 1
				if _, err := audio.ReadAll(r); err != nil {
					t.Fatal(err)
				}
			} else if !bytes.Equal(file.Bytes(), want) {
				t.Fatalf("%+v: %d samples at a time change the output", o, size)
			}
		}
	}
	// Other processors fuse operations on floating point numbers. A change of the
	// encoder that changes its output needs another value here.
	const want = "350f587998d42b3a"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want && runtime.GOARCH == "amd64" {
		t.Errorf("the output has changed: its hash is %s", got)
	}
}

// TestParts checks where two encoders meet.
func TestParts(t *testing.T) {
	src := scene(t, 2, 24)
	for c := range src.Float {
		copy(src.Float[c][8*Rate:], steady(src.Format, 16*Rate).Float[c])
	}
	e, err := NewEncoder(src.Format, &Options{Bitrate: 128000})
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
	d, err := NewDecoder(e.Config())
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
	if e.streams[0].check != d.streams[0].check {
		t.Error("the state at the end is another one")
	}
	skip := e.Config().PreSkip
	for c := range src.Float {
		for at := 9 * Rate; at < 23*Rate; at += 960 {
			if db := level(all.Float[c][skip+at:], src.Float[c][at:at+960]); db < 22 {
				t.Errorf("only %.1f dB at %d ms", db, at/48)
			}
		}
	}
}

func TestStrange(t *testing.T) {
	f := audio.Format{SampleRate: Rate, Channels: 2}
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
		b := audio.NewBuffer(f, 60000)
		for i := range b.Float[0] {
			b.Float[0][i] = fn(i)
		}
		for _, bitrate := range []int{1, 12000, 24000, 64000, 1 << 30} {
			for _, speech := range []bool{false, true} {
				var file bytes.Buffer
				if err := Encode(&file, b, &Options{Bitrate: bitrate, Speech: speech, Pause: speech, Constant: bitrate == 64000}); err != nil {
					t.Errorf("%s: %v", name, err)
					continue
				}
				if got, err := Decode(&file); err != nil || got.Len() != b.Len() {
					t.Errorf("%s: %d samples, %v", name, got.Len(), err)
				}
			}
		}
	}
	for _, n := range []int{0, 1, 647, 648, 649, 960, 5760} {
		for _, live := range []bool{false, true} {
			var file bytes.Buffer
			if err := Encode(&file, steady(f, n), &Options{Live: live}); err != nil {
				t.Fatal(err)
			}
			if b, err := Decode(&file); err != nil || b.Len() != n {
				t.Errorf("%d samples: %v", n, err)
			}
		}
	}
	for _, bad := range []audio.Format{{SampleRate: Rate, Channels: 9}, {Channels: 2}, {SampleRate: Rate, Channels: 4, Layout: audio.Surround30 | audio.LowFrequency}} {
		if _, err := NewEncoder(bad, nil); err == nil {
			t.Errorf("%v is fine", bad)
		}
	}
	if _, err := NewEncoder(f, &Options{Duration: 7 * time.Millisecond}); err == nil {
		t.Error("packets of 7 ms are fine")
	}
	if _, err := NewEncoder(audio.Format{SampleRate: Rate, Channels: 6, Layout: audio.Surround30 | audio.LowFrequency | audio.SideLeft | audio.SideRight}, nil); err != nil {
		t.Error(err)
	}
}

// TestCopies checks that lost packets of speech can be made up from the next ones.
func TestCopies(t *testing.T) {
	src := scene(t, 1, 1)
	e, err := NewEncoder(src.Format, &Options{Bitrate: 24000, Speech: true, Loss: 20, Live: true})
	if err != nil {
		t.Fatal(err)
	}
	list, _ := e.Encode(src)
	decode := func(every int, copies bool) (x []float32) {
		d, _ := NewDecoder(e.Config())
		for i, p := range list[:len(list)-1] {
			var b *audio.Buffer
			var err error
			if i%every == every-1 {
				var next []byte
				if copies {
					next = list[i+1]
				}
				b, err = d.Conceal(960, next)
			} else {
				b, err = d.Decode(p)
			}
			if err != nil {
				t.Fatal(err)
			}
			x = append(x, b.Float[0]...)
		}
		return x
	}
	whole := decode(1000, false)
	with, without := level(decode(5, true), whole), level(decode(5, false), whole)
	if with < without+3 {
		t.Errorf("%.1f dB with copies, %.1f dB without", with, without)
	}
}

// TestPrograms has other decoders read the files, if they are there.
func TestPrograms(t *testing.T) {
	dir := t.TempDir()
	for channels := 1; channels <= 8; channels++ {
		for _, bitrate := range []int{14000, 40000, 100000} {
			src := scene(t, channels, 5)
			var file bytes.Buffer
			if err := Encode(&file, src, &Options{Bitrate: bitrate * (channels + 1) / 2, Speech: channels == 1}); err != nil {
				t.Fatal(err)
			}
			name := filepath.Join(dir, "x.opus")
			if err := os.WriteFile(name, file.Bytes(), 0o644); err != nil {
				t.Fatal(err)
			}
			ours, err := Decode(&file)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range [][]string{
				{"opusdec", "--quiet", "--float", "--rate", "48000", name, filepath.Join(dir, "x.wav")},
				{"ffmpeg", "-v", "error", "-y", "-c:a", "libopus", "-i", name, "-c:a", "pcm_f32le", filepath.Join(dir, "x.wav")},
			} {
				if _, err := exec.LookPath(c[0]); err != nil {
					continue
				}
				if out, err := exec.Command(c[0], c[1:]...).CombinedOutput(); err != nil || len(out) > 0 {
					t.Fatalf("%s: %v: %s", c[0], err, out)
				}
				theirs := readWAV(t, filepath.Join(dir, "x.wav"), channels)
				if len(theirs) != ours.Len()*channels {
					t.Fatalf("%s has %d samples, not %d", c[0], len(theirs)/channels, ours.Len())
				}
				if c[0] == "ffmpeg" && channels > 2 {
					continue // other order of channels
				}
				var mine []float32
				for i := range ours.Len() {
					for k := range channels {
						mine = append(mine, ours.Float[k][i])
					}
				}
				if db := level(theirs, mine); db < 80 {
					t.Errorf("%s, %d channels, %d bit/s: only %.1f dB", c[0], channels, bitrate, db)
				}
			}
		}
	}
}

// readWAV returns the floats at the end of a file.
func readWAV(t *testing.T, name string, channels int) []float32 {
	b := read(t, name)
	at := bytes.Index(b, []byte("data"))
	if at < 0 {
		t.Fatal("no samples")
	}
	b = b[at+8:]
	x := make([]float32, len(b)/4)
	for i := range x {
		x[i] = math.Float32frombits(uint32(b[4*i]) | uint32(b[4*i+1])<<8 | uint32(b[4*i+2])<<16 | uint32(b[4*i+3])<<24)
	}
	return x
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples to begin with, just enough of them"), uint32(0), uint16(400))
	f.Add([]byte("\x00\x10\x20\x30\x40\x30\x20\x10\x00\xf0\xe0\xd0\xc0\xd0\xe0\xf0"), uint32(0x12345678), uint16(2000))
	f.Fuzz(func(t *testing.T, data []byte, kind uint32, step uint16) {
		if len(data) == 0 {
			return
		}
		bit := func(n int) int { v := int(kind) & (1<<n - 1); kind >>= n; return v }
		durations := [16]int{3: 1, 4: 2, 5: 4, 6: 16, 7: 24, 8: 32, 9: 40, 10: 48}
		o := Options{
			Live: true, Speech: bit(1) > 0, Constant: bit(1) > 0, LowDelay: bit(3) == 0, Pause: bit(1) > 0,
			Effort: bit(4), Loss: bit(2) * 10, Duration: time.Duration(durations[bit(4)]) * 2500 * time.Microsecond,
			Bitrate: 100 * (40 + bit(10)),
		}
		src := audio.NewBuffer(audio.Format{SampleRate: Rate, Channels: 1 + bit(1)}, 6*5760)
		for c, s := range src.Float {
			for i := range s {
				s[i] = float32(int8(data[(i*int(step)/9970+c)%len(data)])) / 100
			}
		}
		e, err := NewEncoder(src.Format, &o)
		if err != nil {
			t.Fatal(err)
		}
		d, _ := NewDecoder(e.Config())
		for at := 0; at < src.Len(); at += e.size {
			list, err := e.Encode(src.Slice(at, at+e.size))
			if err != nil || len(list) != 1 {
				t.Fatal(len(list), err)
			}
			if _, err := d.Decode(list[0]); err != nil {
				t.Fatal(err)
			}
			if e.streams[0].check != d.streams[0].check {
				t.Fatalf("%+v: another state", o)
			}
		}
	})
}

func BenchmarkEncode(b *testing.B) {
	for _, bitrate := range []int{16000, 32000, 128000} {
		src := scene(b, 2, 9)
		b.Run(fmt.Sprint(bitrate), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if err := Encode(io.Discard, src, &Options{Bitrate: bitrate, Workers: 1}); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(9*float64(b.N)/b.Elapsed().Seconds(), "xrealtime")
		})
	}
}
