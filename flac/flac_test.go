package flac

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/notnil/audio"
)

// signalOf makes samples of a kind that the encoder treats in its own way.
func signalOf(kind string, f audio.Format, n int) *audio.Buffer {
	rnd := rand.New(rand.NewPCG(uint64(n), uint64(f.Bits)))
	b := audio.NewBuffer(f, n)
	hi := float64(uint64(1)<<(f.Bits-1)) - 1
	for c, s := range b.Int {
		walk := 0.0
		for i := range s {
			var v float64
			switch kind {
			case "tone":
				v = hi * (0.6*math.Sin(float64(i)*0.05+float64(c)*0.1) + 0.2*math.Sin(float64(i)*0.31) + 0.01*rnd.NormFloat64())
			case "loud":
				v = math.Copysign(hi+0.5, math.Sin(float64(i)*0.3)) - 0.5
			case "noise":
				v = hi * (rnd.Float64()*2 - 1)
			case "quiet":
				v = math.Round(rnd.NormFloat64() * 0.6)
			case "steps":
				v = float64(int64(hi*rnd.Float64()) &^ 7)
			case "walk":
				walk = min(max(walk+rnd.NormFloat64()*hi/200, -hi), hi)
				v = walk
			case "clicks":
				if rnd.IntN(700) == 0 {
					v = -hi - 1
				}
			case "silence":
			}
			s[i] = int32(min(max(v, -hi-1), hi))
		}
	}
	return b
}

var kinds = []string{"tone", "loud", "noise", "quiet", "steps", "walk", "clicks", "silence"}

// check decodes a file and compares it with the samples that it should have.
func check(t *testing.T, file []byte, want *audio.Buffer) {
	t.Helper()
	r, err := NewReader(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	r.VerifyMD5()
	got, err := audio.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	if r.Format() != want.Format {
		t.Fatalf("format %+v, want %+v", r.Format(), want.Format)
	}
	if r.Len() != int64(want.Len()) && want.Len() > 0 {
		t.Fatalf("the file says %d samples, want %d", r.Len(), want.Len())
	}
	for c := range want.Int {
		if want.Len() > 0 && !slices.Equal(got.Int[c], want.Int[c]) {
			t.Fatalf("channel %d differs", c)
		}
	}
}

func TestRoundTrip(t *testing.T) {
	for _, kind := range kinds {
		t.Run(kind, func(t *testing.T) {
			t.Parallel()
			step := 1
			if testing.Short() {
				step = 5
			}
			for bits := 4; bits <= 32; bits += step {
				for effort := 1; effort <= 9; effort++ {
					channels := 1 + (bits+effort)%3
					n := []int{4096, 9000, 5555}[(bits+effort)%3]
					f := audio.Format{SampleRate: 44100, Channels: channels, Bits: bits}
					want := signalOf(kind, f, n)
					var file bytes.Buffer
					if err := Encode(&file, want, &Options{Effort: effort}); err != nil {
						t.Fatal(err)
					}
					check(t, file.Bytes(), want)
				}
			}
		})
	}
}

func TestSizes(t *testing.T) {
	sizes := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 191, 192, 193, 255, 256, 257, 576, 1000, 4095, 4097, 8192}
	if testing.Short() {
		sizes = []int{0, 1, 5, 33, 4097}
	}
	for _, n := range sizes {
		for _, rate := range []int{1, 8000, 44100, 35467, 39000, 384000, 768000, 1<<20 - 1} {
			for channels := 1; channels <= 8; channels += 1 + channels&1 {
				want := signalOf("tone", audio.Format{SampleRate: rate, Channels: channels, Bits: 16}, n)
				var file bytes.Buffer
				if err := Encode(&file, want, &Options{Effort: 1 + (n+rate)%9}); err != nil {
					t.Fatal(err)
				}
				check(t, file.Bytes(), want)
			}
		}
	}
}

// The output must not depend on the number of workers, on how the samples are
// split into buffers, or on whether the vector code runs.
func TestSame(t *testing.T) {
	hash := sha256.New()
	kinds := kinds
	if testing.Short() {
		kinds = kinds[:2]
	}
	for _, kind := range kinds {
		for effort := 1; effort <= 9; effort++ {
			for _, bits := range []int{16, 24} {
				src := signalOf(kind, audio.Format{SampleRate: 48000, Channels: 2, Bits: bits}, 30000)
				var want []byte
				for _, workers := range []int{1, 2, 5} {
					file, err := os.Create(filepath.Join(t.TempDir(), "x.flac"))
					if err != nil {
						t.Fatal(err)
					}
					w, err := NewWriter(file, src.Format, &Options{Effort: effort, Workers: workers})
					if err != nil {
						t.Fatal(err)
					}
					for lo := 0; lo < src.Len(); lo += 1111 * workers {
						if err := w.Write(src.Slice(lo, min(lo+1111*workers, src.Len()))); err != nil {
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
						check(t, got, src)
					} else if !bytes.Equal(got, want) {
						t.Fatalf("%s, effort %d: the output depends on the number of workers", kind, effort)
					}
				}
			}
		}
	}
	// Other processors fuse operations on floating point numbers. A change of the
	// encoder that changes its output needs another value here.
	const want = "09909bc71b8363b9"
	if got := fmt.Sprintf("%x", hash.Sum(nil)[:8]); got != want && !testing.Short() && (runtime.GOARCH == "amd64" || runtime.GOARCH == "386") {
		t.Errorf("the output has changed: its hash is %s", got)
	}
}

func TestStream(t *testing.T) {
	src := signalOf("tone", audio.Format{SampleRate: 44100, Channels: 2, Bits: 16}, 20000)
	var file bytes.Buffer
	w, err := NewWriter(&file, src.Format, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := w.Write(src); err != nil {
		t.Fatal(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	r, err := NewReader(struct{ io.Reader }{&file})
	if err != nil {
		t.Fatal(err)
	}
	got, err := audio.ReadAll(r)
	if err != nil || r.Len() != -1 || !reflect.DeepEqual(got.Int, src.Int) {
		t.Fatal(err, r.Len())
	}
	if err := r.SeekTo(0); err != audio.ErrNotSeekable {
		t.Fatal("seek in a stream:", err)
	}
}

func TestBadInput(t *testing.T) {
	src := signalOf("tone", audio.Format{SampleRate: 44100, Channels: 1, Bits: 16}, 5000)
	src.Int[0][4500] = 32768
	if err := Encode(io.Discard, src, nil); err == nil {
		t.Error("samples that do not fit were accepted")
	}
	for _, f := range []audio.Format{{SampleRate: 44100, Channels: 1}, {SampleRate: 44100, Channels: 9, Bits: 16},
		{SampleRate: 1 << 20, Channels: 1, Bits: 16}, {SampleRate: 44100, Channels: 1, Bits: 3}} {
		if _, err := NewWriter(io.Discard, f, nil); err == nil {
			t.Errorf("%+v was accepted", f)
		}
	}
	for _, s := range []string{"", "fLaC", "RIFF", "ID3\x04\x00\x00\x7f\x7f\x7f\x7f", strings.Repeat("\xff\xf8", 50000)} {
		if _, err := NewReader(strings.NewReader(s)); err == nil {
			t.Errorf("%.10q was accepted", s)
		}
	}
}

func TestMetadata(t *testing.T) {
	f := audio.Format{SampleRate: 44100, Channels: 2, Bits: 16, Layout: audio.SideLeft | audio.SideRight}
	src := signalOf("tone", f, 100)
	meta := &audio.Metadata{
		Tags: []audio.Tag{{Name: "TITLE", Value: "Ünïcode = fine"}, {Name: "ARTIST", Value: "a"}, {Name: "ARTIST", Value: "b"}},
		Pictures: []audio.Picture{{Type: 3, MIME: "image/png", Description: "Cover", Width: 3, Height: 4, Depth: 24,
			Data: bytes.Repeat([]byte("x"), 300000)}},
	}
	var file bytes.Buffer
	if err := Encode(&file, src, &Options{Metadata: meta}); err != nil {
		t.Fatal(err)
	}
	check(t, file.Bytes(), src)
	r, err := audio.Open(&file)
	if err != nil {
		t.Fatal(err)
	}
	got := r.Metadata()
	if n := len(got.Tags) - 1; !slices.Equal(got.Tags[:n], meta.Tags) || got.Tags[n].Name != layoutTag {
		t.Error("tags:", got.Tags)
	}
	if !reflect.DeepEqual(got.Pictures, meta.Pictures) {
		t.Error("the picture differs")
	}
}

// Files of the reference encoder. Their samples have a check sum.
func TestReference(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.flac")
	if len(files) < 4 {
		t.Fatal("no files")
	}
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		if r.VerifyMD5(); r.hash == nil {
			t.Fatal(name, "has no check sum")
		}
		b, err := audio.ReadAll(r)
		if err != nil || int64(b.Len()) != r.Len() {
			t.Error(name, err)
		}
	}
}

func seekFile(t *testing.T, effort int, table bool) (*audio.Buffer, []byte) {
	src := signalOf("walk", audio.Format{SampleRate: 1000, Channels: 2, Bits: 16}, 300000)
	src.Int[0][7] = 5
	var file bytes.Buffer
	if err := Encode(&file, src, &Options{Effort: effort}); err != nil {
		t.Fatal(err)
	}
	data := file.Bytes()
	if !table {
		// Turn the block into padding.
		if data[42]&0x7f != blockSeekTable {
			t.Fatal("no seek table")
		}
		data[42] = blockPadding
	}
	return src, data
}

func TestSeek(t *testing.T) {
	for _, effort := range []int{1, 9} {
		for _, table := range []bool{false, true} {
			src, data := seekFile(t, effort, table)
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			rnd := rand.New(rand.NewPCG(8, 9))
			for i := range 200 {
				at := rnd.Int64N(300000)
				switch i {
				case 0:
					at = 299999
				case 1:
					at = 0
				}
				if err := r.SeekTo(at); err != nil {
					t.Fatal(err)
				}
				for n := range 3 {
					b, err := r.Next()
					if err == io.EOF && at == 300000 {
						break
					}
					if err != nil || b.Pos != at {
						t.Fatalf("effort %d, seek to %d, buffer %d: %v", effort, at, n, err)
					}
					if !slices.Equal(b.Int[1], src.Int[1][at:at+int64(b.Len())]) {
						t.Fatalf("effort %d, seek to %d: wrong samples", effort, at)
					}
					at += int64(b.Len())
				}
			}
			if err := r.SeekTo(300000); err != nil {
				t.Fatal(err)
			}
			if _, err := r.Next(); err != io.EOF {
				t.Fatal("behind the end:", err)
			}
		}
	}
}

// Damage must cost no more than the frames that have it, and what comes behind
// must have the right position.
func TestDamage(t *testing.T) {
	for _, effort := range []int{1, 9} {
		src, data := seekFile(t, effort, false)
		rnd := rand.New(rand.NewPCG(3, 1))
		rounds := 60
		if testing.Short() {
			rounds = 10
		}
		for range rounds {
			bad := slices.Clone(data)
			hits := 1 + rnd.IntN(3)
			for range hits {
				at := 3000 + rnd.IntN(len(bad)-3000)
				switch rnd.IntN(3) {
				case 0:
					bad[at] ^= 1 << rnd.IntN(8)
				case 1:
					bad = slices.Delete(bad, at, min(at+rnd.IntN(3000), len(bad)))
				case 2:
					bad = slices.Insert(bad, at, bad[1000:1000+rnd.IntN(1500)]...)
				}
			}
			var all []string
			for _, workers := range []int{1, 4} {
				r, err := NewReader(bytes.NewReader(bad))
				if err != nil {
					t.Fatal(err)
				}
				r.workers = workers
				right, log := 0, ""
				for {
					b, err := r.Next()
					if err == io.EOF {
						break
					}
					if err != nil {
						var f *audio.FormatError
						if !errors.As(err, &f) {
							t.Fatal(err)
						}
						log += "error "
						continue
					}
					log += fmt.Sprint(b.Pos, " ")
					if !slices.Equal(b.Int[0], src.Int[0][b.Pos:b.Pos+int64(b.Len())]) {
						t.Fatalf("effort %d: wrong samples at %d", effort, b.Pos)
					}
					right += b.Len()
				}
				all = append(all, log)
				if lost := 300000 - right; lost > hits*2*4096 {
					t.Fatalf("effort %d: %d samples are lost after %d faults", effort, lost, hits)
				}
			}
			if all[0] != all[1] {
				t.Fatalf("the result depends on the number of workers:\n%s\n%s", all[0], all[1])
			}
		}
	}
}

func TestCRC(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	b := make([]byte, 1000)
	for i := range b {
		b[i] = byte(rnd.Uint32())
	}
	if c := crc16Go(0, []byte("123456789")); c != 0xfee8 {
		t.Errorf("CRC-16 is %x", c)
	}
	if c := crc8([]byte("123456789")); c != 0xf4 {
		t.Errorf("CRC-8 is %x", c)
	}
	for n := range b {
		c := uint16(n * 77)
		if got, want := crc16(c, b[:n]), crc16Go(c, b[:n]); got != want {
			t.Fatalf("%d bytes: %x, want %x", n, got, want)
		}
	}
}

// The vector code must do exactly what the plain code does.
func TestKernels(t *testing.T) {
	rnd := rand.New(rand.NewPCG(4, 5))
	for range 3000 {
		size := uint(4 + rnd.IntN(29))
		x, y := make([]int32, 40+rnd.IntN(300)), []int32(nil)
		for i := range x {
			x[i] = int32(rnd.Uint32()) >> (32 - size)
			if rnd.IntN(20) == 0 {
				x[i] = math.MinInt32 >> (32 - size)
			}
			y = append(y, int32(rnd.Uint32())>>(32-size))
		}
		order := 1 + rnd.IntN(maxOrder)
		var a, b predictor
		for _, p := range []*predictor{&a, &b} {
			p.order, p.shift = 1+rnd.IntN(order), uint(rnd.IntN(16))
			for i := range p.coefs[:p.order] {
				p.coefs[i] = int32(rnd.Uint32()) >> (17 + rnd.IntN(12))
			}
		}
		same := func(name string, got, want any) {
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("%s differs with %d bits, order %d", name, size, a.order)
			}
		}
		got, want := make([]int32, len(x)), make([]int32, len(x))
		predict(got, x, a.coefs[:a.order], a.shift, size)
		predictGo(want, x, a.coefs[:a.order], a.shift)
		same("predict", got, want)

		// Undoing it must also give the samples back.
		a.out, b.out = got, make([]int32, len(y))
		copy(got[:a.order], x)
		predict(b.out, y, b.coefs[:b.order], b.shift, size)
		copy(b.out[:b.order], y)
		if rnd.IntN(3) == 0 {
			restore(&a, nil)
		} else {
			restore(&a, &b)
			same("the second channel", b.out, y)
		}
		same("the first channel", a.out, x)

		same("fixedSums", fixedSums(x, size), fixedSumsGo(x))
		a1, d1, s1 := usedBits(x)
		a2, d2, s2 := usedBitsGo(x)
		same("usedBits", [3]int32{a1, d1, s1}, [3]int32{a2, d2, s2})

		parts := 1 << rnd.IntN(3)
		part := len(x) / parts
		g, w := make([]uint64, parts), make([]uint64, parts)
		skip := rnd.IntN(min(part, 10))
		k := uint(rnd.IntN(20))
		foldShiftSums(g, x, part, skip, k)
		foldShiftSumsGo(w, x, part, skip, k)
		same("foldShiftSums", g, w)

		if size < 32 {
			var m [2][4][]int32
			for i, fn := range []func(mid, side, l, r []int32){split, splitGo} {
				for j := range m[i] {
					m[i][j] = make([]int32, len(x))
				}
				fn(m[i][0], m[i][1], x, y)
				copy(m[i][2], m[i][0])
				copy(m[i][3], m[i][1])
				[]func(a, b []int32, mode byte){join, joinGo}[i](m[i][2], m[i][3], midSide)
			}
			same("split and join", m[0], m[1])
			same("the left channel", m[0][2], x)
			for _, mode := range []byte{leftSide, rightSide} {
				p, q := slices.Clone(x), slices.Clone(y)
				p2, q2 := slices.Clone(x), slices.Clone(y)
				join(p, q, mode)
				joinGo(p2, q2, mode)
				same("join", [2][]int32{p, q}, [2][]int32{p2, q2})
			}
		}

		n := len(x) &^ 3
		flat, flat2 := make([]float64, lead+n), make([]float64, lead+n)
		win := window(n, 0, n, 0.5)
		applyWindow(flat[lead:], x[:n], win)
		applyWindowGo(flat2[lead:], x[:n], win)
		same("applyWindow", flat, flat2)
		r1, r2 := make([]float64, order+1), make([]float64, order+1)
		correlate(r1, flat, lead)
		correlateGo(r2, flat, lead)
		same("correlate", r1, r2)

		var bw bitWriter
		bw.put(1, 1)
		k = uint(max(int(size)-rnd.IntN(8), 0))
		if k > 30 {
			k = 30
		}
		bw.rice(x, k)
		bw.flush()
		br := bitReader{data: bw.b}
		br.bits(1)
		back := make([]int32, len(x))
		br.rice(back, k)
		same("rice", back, x)
	}
}

// The official test files, from github.com/ietf-wg-cellar/flac-test-files, are
// too large for this repository. FLAC_TEST_FILES names their directory.
func TestOfficial(t *testing.T) {
	dir := os.Getenv("FLAC_TEST_FILES")
	if dir == "" {
		t.Skip("FLAC_TEST_FILES is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*", "*.flac"))
	if len(files) < 80 {
		t.Fatal("found only", len(files), "files")
	}
	// Those without a check sum of all samples have one in each frame.
	samples := map[string]int{
		"01 - changing samplerate":                555747,
		"02 - increasing number of channels":      638856,
		"03 - decreasing number of channels":      375226,
		"04 - changing bitdepth":                  495232,
		"10 - file starting at frame header":      664669,
		"11 - file starting with unparsable data": 568394,
		"06 - missing streaminfo metadata block":  69743,
		"05 - wrong total number of samples":      109487,
	}
	broken := []string{"08 - blocksize 65536", "11 - incorrect metadata block length"}
	for _, path := range files {
		name := strings.TrimSuffix(filepath.Base(path), ".flac")
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				t.Fatal(err)
			}
			r.VerifyMD5()
			n := 0
			for {
				b, err := r.Next()
				if err == io.EOF {
					break
				}
				if err != nil {
					if slices.Contains(broken, name) {
						return
					}
					t.Fatal(err)
				}
				if b.Pos != int64(n) && samples[name] != 664669 && samples[name] != 568394 {
					t.Fatalf("position %d, want %d", b.Pos, n)
				}
				n += b.Len()
			}
			if want := samples[name]; want != 0 && n != want || want == 0 && (r.hash == nil || r.Len() >= 0 && int64(n) != r.Len()) {
				t.Errorf("%d samples, want %d; the file says %d", n, want, r.Len())
			}
		})
	}
}

func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.flac")
	for _, name := range files {
		data, err := os.ReadFile(name)
		if err != nil {
			f.Fatal(err)
		}
		f.Add(data[:min(len(data), 9000)])
	}
	for i, kind := range kinds {
		var file bytes.Buffer
		Encode(&file, signalOf(kind, audio.Format{SampleRate: 8000, Channels: 1 + i%2, Bits: 8 * (1 + i%4)}, 700), &Options{Effort: 1 + i})
		f.Add(file.Bytes())
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		var logs [2]string
		for i, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				return
			}
			r.workers = workers
			r.VerifyMD5()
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
				logs[i] += fmt.Sprint(b.Format, b.Pos, b.Int[0][0], b.Int[b.Channels-1][b.Len()-1])
			}
			r.SeekTo(300)
			r.Next()
			r.SeekTo(5)
			r.Next()
		}
		if logs[0] != logs[1] {
			t.Fatalf("the result depends on the number of workers:\n%s\n%s", logs[0], logs[1])
		}
	})
}

func FuzzEncode(f *testing.F) {
	f.Add([]byte("some samples, some samples, some samples, some samples"), uint8(3), uint8(16), uint8(2))
	f.Add(bytes.Repeat([]byte{0, 128, 255, 127}, 50), uint8(5), uint8(24), uint8(1))
	f.Fuzz(func(t *testing.T, data []byte, effort, bits, channels uint8) {
		format := audio.Format{SampleRate: 48000, Channels: 1 + int(channels%8), Bits: 4 + int(bits%29)}
		// Each sample takes two bytes, whose bits are spread over the range.
		n := len(data) / 2 / format.Channels
		b := audio.NewBuffer(format, n)
		for i := range n * format.Channels {
			v := int32(data[2*i])<<24 | int32(data[2*i+1])<<8
			b.Int[i%format.Channels][i/format.Channels] = v >> (32 - format.Bits)
		}
		var file bytes.Buffer
		if err := Encode(&file, b, &Options{Effort: 1 + int(effort%9)}); err != nil {
			t.Fatal(err)
		}
		check(t, file.Bytes(), b)
	})
}
