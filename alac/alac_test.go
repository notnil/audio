package alac

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/notnil/audio"
)

var kinds = []string{"tone", "noise", "quiet", "walk", "clicks", "silence", "loud"}

func signalOf(kind string, f audio.Format, n int) *audio.Buffer {
	r := rand.New(rand.NewPCG(uint64(n), uint64(f.Bits)))
	f.Layout = orders[f.Channels-1].layout
	b := audio.NewBuffer(f, n)
	hi := float64(uint64(1)<<(f.Bits-1)) - 1
	for c, s := range b.Int {
		walk := 0.0
		for i := range s {
			v := 0.0
			switch kind {
			case "tone":
				v = math.Round(hi*0.5*float64(float32(math.Sin(float64(i)*0.05+float64(c)*0.1)))) + float64(r.IntN(int(hi/400)))
			case "noise":
				v = hi * (r.Float64()*2 - 1)
			case "quiet":
				v = float64(r.IntN(3) - 1)
			case "walk":
				walk = min(max(walk+float64((r.Float64()-0.5)*hi/50), -hi), hi)
				v = walk
			case "clicks":
				if r.IntN(700) == 0 {
					v = -hi - 1
				}
			case "loud":
				v = hi
				if i/50%2 == 0 {
					v = -hi - 1
				}
			}
			s[i] = int32(v)
		}
	}
	return b
}

func check(t *testing.T, r audio.Reader, want *audio.Buffer) {
	t.Helper()
	got, err := audio.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	if r.Format() != want.Format || r.Len() != int64(want.Len()) {
		t.Fatalf("format %+v with %d samples, want %+v with %d", r.Format(), r.Len(), want.Format, want.Len())
	}
	for c := range got.Int {
		if !slices.Equal(got.Int[c], want.Int[c]) {
			t.Fatalf("channel %d differs", c)
		}
	}
}

func encode(t testing.TB, src *audio.Buffer, o *Options) []byte {
	t.Helper()
	var file bytes.Buffer
	if err := Encode(&file, src, o); err != nil {
		t.Fatal(err)
	}
	return file.Bytes()
}

func open(t testing.TB, file []byte) *Reader {
	t.Helper()
	r, err := NewReader(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestRoundTrip(t *testing.T) {
	i := 0
	for _, kind := range kinds {
		for _, bits := range []int{16, 20, 24, 32} {
			for _, n := range []int{0, 1, 5, 33, 4096, 10000} {
				i++
				src := signalOf(kind, audio.Format{SampleRate: 44100, Channels: 1 + i%8, Bits: bits}, n)
				check(t, open(t, encode(t, src, &Options{Effort: 1 + i%9})), src)
			}
		}
	}
}

// The output does not depend on the number of workers, and not on the processor.
func TestSame(t *testing.T) {
	hash := sha256.New()
	for _, kind := range kinds {
		for effort := 1; effort <= 9; effort += 2 {
			src := signalOf(kind, audio.Format{SampleRate: 48000, Channels: 2, Bits: 16 + 8*(effort/2%2)}, 30000)
			var want []byte
			for _, workers := range []int{1, 3} {
				file, err := os.Create(filepath.Join(t.TempDir(), "x.caf"))
				if err != nil {
					t.Fatal(err)
				}
				w, err := NewWriter(file, src.Format, &Options{Effort: effort, Workers: workers})
				if err != nil {
					t.Fatal(err)
				}
				for lo := 0; lo < src.Len(); lo += 7000 * workers {
					if err := w.Write(src.Slice(lo, min(lo+7000*workers, src.Len()))); err != nil {
						t.Fatal(err)
					}
				}
				if err := w.Close(); err != nil {
					t.Fatal(err)
				}
				got, _ := os.ReadFile(file.Name())
				file.Close()
				if want == nil {
					want = got
					hash.Write(got)
					r := open(t, got)
					r.Workers = workers
					check(t, r, src)
				} else if !bytes.Equal(got, want) {
					t.Fatalf("%s, effort %d: the output depends on the number of workers", kind, effort)
				}
			}
		}
	}
	// A change of the encoder that changes its output needs another value here.
	const want = "e072cfe289867ab0"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want {
		t.Errorf("the output has changed: its hash is %s", got)
	}
}

func TestMetadata(t *testing.T) {
	src := signalOf("tone", audio.Format{SampleRate: 44100, Channels: 6, Bits: 16}, 5000)
	tags := []audio.Tag{{Name: "TITLE", Value: "Ünïcode"}, {Name: "TRACKNUMBER", Value: "3"}, {Name: "DATE", Value: "2020"}, {Name: "MOOD", Value: "x"}}
	file := encode(t, src, &Options{Metadata: &audio.Metadata{Tags: tags}})
	// This also reads without seeking.
	r, err := audio.Open(struct{ io.Reader }{bytes.NewReader(file)})
	if err != nil {
		t.Fatal(err)
	}
	if got := r.Metadata().Tags; !reflect.DeepEqual(got, tags) {
		t.Error(got)
	}
	check(t, r, src)
}

func TestSeek(t *testing.T) {
	src := signalOf("walk", audio.Format{SampleRate: 44100, Channels: 2, Bits: 16}, 200000)
	r := open(t, encode(t, src, nil))
	rnd := rand.New(rand.NewPCG(1, 2))
	for i := range 100 {
		at := rnd.Int64N(200000)
		if i < 5 {
			at = []int64{0, 199999, 4096, 4095, 199680}[i]
		}
		if err := r.SeekTo(at); err != nil {
			t.Fatal(err)
		}
		for range 2 {
			b, err := r.Next()
			if err == io.EOF && at == 200000 {
				break
			}
			if err != nil || b.Pos != at || !slices.Equal(b.Int[1], src.Int[1][at:at+int64(b.Len())]) {
				t.Fatal(at, err)
			}
			at += int64(b.Len())
		}
	}
	r.SeekTo(300000)
	if _, err := r.Next(); err != io.EOF {
		t.Fatal(err)
	}
}

func TestErrors(t *testing.T) {
	for _, f := range []audio.Format{
		{SampleRate: 44100, Channels: 2, Bits: 8}, {SampleRate: 44100, Channels: 2}, {SampleRate: 44100, Channels: 9, Bits: 16},
		{SampleRate: 44100, Channels: 4, Bits: 16}, {SampleRate: 0, Channels: 2, Bits: 16},
	} {
		if _, err := NewEncoder(f, nil); err == nil {
			t.Error("no error for", f)
		}
	}
	src := signalOf("walk", audio.Format{SampleRate: 44100, Channels: 2, Bits: 16}, 50000)
	file := encode(t, src, nil)
	for n := range len(file) {
		if n > 400 && n%997 != 0 {
			continue
		}
		b, err := Decode(bytes.NewReader(file[:n]))
		var damage *audio.FormatError
		if !errors.As(err, &damage) {
			t.Fatal(n, err)
		}
		if b != nil && b.Len() > 0 && !slices.Equal(b.Int[0], src.Int[0][:b.Len()]) {
			t.Fatal("wrong samples before the end of the file")
		}
	}
	src.Int[0][3] = 40000
	if err := Encode(io.Discard, src, nil); err == nil {
		t.Error("no error for samples that are too large")
	}
}

// ffmpeg decodes a file to samples of 32 bits.
func ffmpeg(t *testing.T, file []byte) []byte {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	name := filepath.Join(t.TempDir(), "x.caf")
	if err := os.WriteFile(name, file, 0o644); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("ffmpeg", "-v", "error", "-i", name, "-f", "s32le", "-")
	var bad bytes.Buffer
	cmd.Stderr = &bad
	out, err := cmd.Output()
	if err != nil || bad.Len() > 0 {
		t.Fatal(err, bad.String())
	}
	return out
}

func raw(b *audio.Buffer) []byte {
	var out []byte
	for i := range b.Len() {
		for _, s := range b.Int {
			v := uint32(s[i]) << (32 - b.Bits)
			out = append(out, byte(v), byte(v>>8), byte(v>>16), byte(v>>24))
		}
	}
	return out
}

func TestFFmpeg(t *testing.T) {
	for i, kind := range kinds {
		for _, bits := range []int{16, 24, 32} {
			if bits == 32 && kind == "noise" {
				continue // FFmpeg does not decode this without compression
			}
			src := signalOf(kind, audio.Format{SampleRate: 44100, Channels: 1 + i%6, Bits: bits}, 10000)
			if got := ffmpeg(t, encode(t, src, &Options{Effort: 9 - i})); !bytes.Equal(got, raw(src)) {
				t.Errorf("%s with %d bits: FFmpeg gets other samples", kind, bits)
			}
		}
	}
}

// randomFile makes a file that uses everything that the format allows.
// Extra also adds what FFmpeg does not know.
func randomFile(r *rand.Rand, channels, depth, n int, extra bool) []byte {
	c := Config{SampleRate: 44100, Channels: channels, Bits: depth, PacketSamples: 256 + r.IntN(4000), mean: uint8(r.IntN(100)), rate: uint8(10 + r.IntN(80)), limit: uint8(8 + r.IntN(7))}
	w := Writer{w: io.Discard, e: &Encoder{config: c}}
	w.head = w.header(nil)
	for i := range n {
		var b bitWriter
		size := c.PacketSamples
		if i == n-1 {
			size = 1 + r.IntN(size)
		}
		for _, count := range orders[channels-1].elements {
			for extra && r.IntN(3) == 0 {
				k := r.IntN(20)
				if r.IntN(2) == 0 { // a fill element
					b.put(elementFill, 3)
					if k < 15 {
						b.put(uint64(k), 4)
					} else {
						b.put(15<<8|uint64(k-14), 12)
					}
				} else {
					b.put(elementData, 3)
					b.put(uint64(k), 13)
				}
				for range k {
					b.put(uint64(r.IntN(256)), 8)
				}
			}
			b.put(uint64(count-1), 3)
			b.put(uint64(r.IntN(16)), 4)
			b.put(0, 12)
			low := uint(0)
			if depth > 16 {
				low = 8 * uint(1+r.IntN(depth/8-2))
			}
			partial := uint64(0)
			if size != c.PacketSamples || r.IntN(4) == 0 {
				partial = 8
			}
			plain := uint64(0)
			if r.IntN(8) == 0 && (extra || depth < 32) {
				plain, low = 1, 0
			}
			b.put(partial|uint64(low/8)<<1|plain, 4)
			if partial != 0 {
				b.put(uint64(size), 32)
			}
			if plain != 0 {
				for range size * count {
					b.put(r.Uint64()>>(64-depth), uint(depth))
				}
				continue
			}
			mixShift := r.IntN(8)
			b.put(uint64(mixShift), 8)
			b.put(uint64(r.IntN(1<<mixShift+1)*r.IntN(2)), 8)
			width := uint(depth) - low + uint(count-1)
			rates := [2]uint{}
			for j := range count {
				twice := uint64(0)
				if r.IntN(5) == 0 {
					twice = 15 // the only value that FFmpeg knows
				}
				shift := 4 + r.IntN(8)
				b.put(twice<<4|uint64(shift), 8)
				order := r.IntN(32)
				if r.IntN(2) == 0 {
					order = []int{4, 5, 6, 8}[r.IntN(4)]
				}
				rates[j] = uint(1 + r.IntN(7))
				b.put(uint64(rates[j]<<5|uint(order)), 8)
				left := 1 << shift
				for range order {
					v := left / 2
					left -= v
					b.put(uint64(uint16(v+r.IntN(9)-4)), 16)
				}
			}
			for range size * count {
				if low > 0 {
					b.put(r.Uint64()>>(64-low), low)
				}
			}
			for j := range count {
				x := make([]int32, size)
				scale := math.Exp2(r.Float64()*float64(width-3)) / 4
				quiet := r.IntN(2) == 0
				for k := range x {
					if !quiet || k/300%2 == 0 {
						x[k] = int32(min(max(r.NormFloat64()*scale, -math.Exp2(float64(width-1))), math.Exp2(float64(width-1))-1))
					}
				}
				b.residual(x, width, &c, rates[j])
			}
		}
		b.put(elementEnd, 3)
		w.packets([][]byte{b.bytes()})
		w.e.samples += int64(size)
	}
	var out bytes.Buffer
	w.w = &out
	w.finish()
	return out.Bytes()
}

func TestRandom(t *testing.T) {
	n := 60
	if testing.Short() {
		n = 10
	}
	for seed := range n {
		t.Run(fmt.Sprint(seed), func(t *testing.T) {
			t.Parallel()
			r := rand.New(rand.NewPCG(uint64(seed), 1))
			file := randomFile(r, 1+r.IntN(6), []int{16, 24, 32}[r.IntN(3)], 1+r.IntN(5), false)
			b, err := audio.ReadAll(open(t, file))
			if err != nil {
				t.Fatal(err)
			}
			got := ffmpeg(t, file)
			want := raw(b)
			for i := range want {
				if i >= len(got) || got[i] != want[i] {
					t.Fatalf("sample %d differs from that of FFmpeg", i/4/b.Channels)
				}
			}
		})
	}
}

// A file of FFmpeg, whose table is at the end.
func TestReference(t *testing.T) {
	data, err := os.ReadFile("testdata/ffmpeg.caf")
	if err != nil {
		t.Fatal(err)
	}
	b, err := audio.ReadAll(open(t, data))
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprintf("%x", sha256.Sum256(raw(b)))[:16]; got != "49ec8c5929e3751c" || b.Len() != 12000 {
		t.Error(got, b.Len())
	}
}

func FuzzDecode(f *testing.F) {
	r := rand.New(rand.NewPCG(3, 4))
	for i := range 6 {
		f.Add(randomFile(r, 1+i, 16+i%2*8, 2, true))
	}
	f.Add(encode(f, signalOf("tone", audio.Format{SampleRate: 8000, Channels: 2, Bits: 16}, 5000), nil))
	f.Fuzz(func(t *testing.T, data []byte) {
		var logs [2]string
		for i, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				return
			}
			r.Workers = workers
			for {
				b, err := r.Next()
				if err == io.EOF {
					break
				}
				if err != nil {
					logs[i] += err.Error()
					continue
				}
				if err := b.Validate(); err != nil {
					t.Fatal(err)
				}
				logs[i] += fmt.Sprint(b.Pos, b.Int[0][0], b.Int[b.Channels-1][b.Len()-1])
			}
			r.SeekTo(4100)
			r.Next()
		}
		if logs[0] != logs[1] {
			t.Fatalf("the result depends on the number of workers:\n%s\n%s", logs[0], logs[1])
		}
	})
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples, some samples, some samples, some samples"), uint8(3), uint8(16), uint8(2))
	f.Add(bytes.Repeat([]byte{0, 128, 255, 127}, 50), uint8(8), uint8(1), uint8(1))
	f.Add(make([]byte, 9000), uint8(5), uint8(2), uint8(0))
	f.Fuzz(func(t *testing.T, data []byte, effort, bits, channels uint8) {
		f := audio.Format{SampleRate: 48000, Channels: 1 + int(channels%8), Bits: []int{16, 20, 24, 32}[bits%4]}
		f.Layout = orders[f.Channels-1].layout
		n := len(data) / 2 / f.Channels
		b := audio.NewBuffer(f, n)
		for i := range n * f.Channels {
			v := int32(data[2*i])<<24 | int32(data[2*i+1])<<8
			b.Int[i%f.Channels][i/f.Channels] = v >> (32 - f.Bits)
		}
		check(t, open(t, encode(t, b, &Options{Effort: 1 + int(effort%9)})), b)
	})
}
