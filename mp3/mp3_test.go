package mp3

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
)

func read(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// frames splits a file, without tags and the frame with information.
func frames(t testing.TB, file []byte) (list [][]byte) {
	d, err := NewReader(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	for {
		data, _, _, err := d.frame()
		if err != nil {
			return list
		}
		list = append(list, bytes.Clone(data))
	}
}

// loop makes a long file from the frames of a short one.
func loop(t testing.TB, name string, times int) []byte {
	return bytes.Repeat(slices.Concat(frames(t, read(t, "testdata/"+name))...), times)
}

func equal(t *testing.T, name string, got, want *audio.Buffer) {
	t.Helper()
	if got.Format != want.Format || got.Len() != want.Len() {
		t.Fatalf("%s: %v with %d samples instead of %v with %d", name, got.Format, got.Len(), want.Format, want.Len())
	}
	for c := range got.Float {
		for i, v := range got.Float[c] {
			if math.Float32bits(v) != math.Float32bits(want.Float[c][i]) {
				t.Fatalf("%s: channel %d differs at %d: %v instead of %v", name, c, i, v, want.Float[c][i])
			}
		}
	}
}

// TestDecode compares with mpg123.
func TestDecode(t *testing.T) {
	for _, name := range []string{"joint.mp3", "vbr.mp3", "mpeg2.mp3", "mpeg25.mp3", "free.mp3", "two.mp2", "two24.mp2"} {
		want, err := flac.Decode(bytes.NewReader(read(t, "testdata/"+strings.TrimSuffix(name, filepath.Ext(name))+".flac")))
		if err != nil {
			t.Fatal(err)
		}
		r, err := audio.Open(bytes.NewReader(read(t, "testdata/"+name)))
		if err != nil {
			t.Fatal(name, err)
		}
		if f := r.Format(); f.SampleRate != want.SampleRate || f.Channels != want.Channels || !f.Float() {
			t.Errorf("%s: format %v, want %v", name, f, want.Format)
		}
		if n := r.Len(); n != int64(want.Len()) && (n != -1 || name == "vbr.mp3" || name == "joint.mp3") {
			t.Errorf("%s: length %d, want %d", name, n, want.Len())
		}
		got, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(name, err)
		}
		if got.Len() != want.Len() {
			t.Fatalf("%s: %d samples, want %d", name, got.Len(), want.Len())
		}
		for c := range got.Float {
			for i, v := range got.Float[c] {
				v := min(float64(v)*32768, 32767)
				if d := math.Abs(v - float64(want.Int[c][i])); d > 0.6 {
					t.Fatalf("%s: channel %d is %.2f at %d, want %d", name, c, v, i, want.Int[c][i])
				}
			}
		}
	}
}

// TestOfficial decodes the files of the minimp3 project, some of which are those of the
// standard, if MP3_TEST_FILES has the directory.
func TestOfficial(t *testing.T) {
	dir := os.Getenv("MP3_TEST_FILES")
	if dir == "" {
		t.Skip("MP3_TEST_FILES is not set")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.bit"))
	n := 0
	for _, name := range files {
		base := strings.TrimSuffix(filepath.Base(name), ".bit")
		if strings.Contains(base, "nonstandard") && base != "l2-nonstandard-free_format" {
			continue // they are for what the other decoder does with damage
		}
		want := read(t, filepath.Join(dir, base+".pcm"))
		r, err := NewReader(bytes.NewReader(read(t, name)))
		if len(want) == 0 {
			continue
		}
		if err != nil {
			t.Error(base, err)
			continue
		}
		worst := 0.
		for {
			b, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Error(base, err)
				break
			}
			if base == "l3-sin1k0db" && b.Pos < 2*1152 {
				continue // needs data from before the file, and we make silence of it
			}
			for i := range b.Len() {
				for c := range b.Float {
					if len(want) < 2 {
						break // some of the results are shorter
					}
					w := float64(int16(binary.LittleEndian.Uint16(want)))
					want = want[2:]
					v := max(-32768, min(32767, float64(b.Float[c][i])*32768))
					worst = max(worst, math.Abs(v-w))
				}
			}
		}
		// The results for layers 1 and 2 go on longer than their files.
		if base[:2] == "l3" && len(bytes.Trim(want, "\x00")) > 0 {
			t.Errorf("%s: %d bytes are missing", base, len(want))
		}
		if worst > 1.5 {
			t.Errorf("%s: %.2f steps of 16 bits away", base, worst)
		}
		n++
	}
	if n < 60 {
		t.Errorf("there are only %d files", n)
	}
}

func TestMetadata(t *testing.T) {
	r, err := NewReader(bytes.NewReader(read(t, "testdata/vbr.mp3")))
	if err != nil {
		t.Fatal(err)
	}
	m := r.Metadata()
	for name, want := range map[string]string{"TITLE": "Title", "ARTIST": "Artist", "ALBUM": "Album", "TRACKNUMBER": "3", "TRACKTOTAL": "9", "DATE": "2024", "GENRE": "Jazz", "COMMENT": "A comment"} {
		if got := m.Get(name); got != want {
			t.Errorf("%s is %q, want %q", name, got, want)
		}
	}
	r, err = NewReader(bytes.NewReader(read(t, "testdata/free.mp3")))
	if err != nil {
		t.Fatal(err)
	}
	if got := r.Metadata().Get("TITLE"); got != "Old" {
		t.Errorf("the old title is %q", got)
	}
}

// TestDecoder checks that frames give the same samples as a file.
func TestDecoder(t *testing.T) {
	for _, name := range []string{"joint.mp3", "mpeg2.mp3", "two.mp2"} {
		list := frames(t, read(t, "testdata/"+name))
		want, err := Decode(bytes.NewReader(slices.Concat(list...)))
		if err != nil {
			t.Fatal(name, err)
		}
		d := NewDecoder()
		for range 2 {
			got := new(audio.Buffer)
			for _, f := range list {
				b, err := d.Decode(f)
				if err != nil {
					t.Fatal(name, err)
				}
				got.Format = b.Format
				if got.Float == nil {
					got.Float = make([][]float32, b.Channels)
				}
				got.Append(b)
			}
			equal(t, name, got, want)
			d.Reset()
		}
	}
}

// TestWorkers checks that decoding on several goroutines gives the same samples.
func TestWorkers(t *testing.T) {
	for _, name := range []string{"joint.mp3", "vbr.mp3", "mpeg2.mp3", "mpeg25.mp3", "free.mp3", "two.mp2"} {
		file := loop(t, name, 15)
		var want *audio.Buffer
		for _, workers := range []int{1, 2, 5} {
			r, err := NewReader(bytes.NewReader(file))
			if err != nil {
				t.Fatal(err)
			}
			r.Workers = workers
			got, err := audio.ReadAll(r)
			if err != nil {
				t.Fatal(name, err)
			}
			if workers == 1 {
				want = got
				continue
			}
			equal(t, name, got, want)
		}
	}
}

// TestSeek checks that the samples after seeking are exact.
func TestSeek(t *testing.T) {
	files := map[string][]byte{
		"short": read(t, "testdata/joint.mp3"),
		"tags":  read(t, "testdata/vbr.mp3"),
		"long":  loop(t, "joint.mp3", 20),
		"low":   loop(t, "mpeg25.mp3", 20),
		"free":  loop(t, "free.mp3", 8),
		"two":   loop(t, "two.mp2", 8),
		"mixed": slices.Concat(loop(t, "joint.mp3", 5), loop(t, "two.mp2", 3), loop(t, "vbr.mp3", 5)),
	}
	for name, file := range files {
		r, err := NewReader(bytes.NewReader(file))
		if err != nil {
			t.Fatal(name, err)
		}
		all, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(name, err)
		}
		total := all.Len()
		if n := r.Len(); n >= 0 && n != int64(total) {
			t.Errorf("%s: length %d, but there are %d samples", name, n, total)
		}
		for i, at := range []int{0, 1, total / 3, total/2 + 7, total - 1, 1152, 1151, total, total + 5000, 5000} {
			if i%3 == 2 { // without an index
				r, _ = NewReader(bytes.NewReader(file))
			}
			if err := r.SeekTo(int64(at)); err != nil {
				t.Fatal(name, err)
			}
			for pos := at; ; {
				b, err := r.Next()
				if err == io.EOF {
					if pos < total {
						t.Errorf("%s: end at %d of %d", name, pos, total)
					}
					break
				}
				if err != nil {
					t.Fatal(name, err)
				}
				if b.Pos != int64(pos) {
					t.Fatalf("%s: sought %d, got %d", name, pos, b.Pos)
				}
				want := all.Slice(pos, pos+b.Len())
				want.Format = b.Format
				equal(t, name, b, want)
				if pos += b.Len(); pos > at+100000 {
					break
				}
			}
		}
	}
	r, err := NewReader(io.MultiReader(bytes.NewReader(files["short"])))
	if err != nil {
		t.Fatal(err)
	}
	if err := r.SeekTo(5); err != audio.ErrNotSeekable {
		t.Error("a stream can seek:", err)
	}
}

// TestDamage checks that the reader goes on behind damage.
func TestDamage(t *testing.T) {
	list := frames(t, loop(t, "joint.mp3", 3))
	whole := slices.Concat(list...)
	want, err := Decode(bytes.NewReader(whole))
	if err != nil {
		t.Fatal(err)
	}
	junk := bytes.Repeat([]byte{0xff, 0xfb, 0x90, 0x12, 0x55}, 50)
	tag := append([]byte("ID3\x03\x00\x00\x00\x00\x01\x00"), junk[:128]...)
	const cut = 50
	for name, test := range map[string]struct {
		between []byte
		errs    int
		after   int // frames until the samples are the same
	}{
		"junk": {junk, 1, 4},
		"tag":  {tag, 0, 0},
	} {
		file := slices.Concat(slices.Concat(list[:cut]...), test.between, slices.Concat(list[cut:]...))
		r, err := NewReader(bytes.NewReader(file))
		if err != nil {
			t.Fatal(name, err)
		}
		errs := 0
		for {
			b, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				errs++
				continue
			}
			if frame := b.Pos / 1152; frame < cut || frame >= int64(cut+test.after) {
				equal(t, name, b, want.Slice(int(b.Pos), int(b.Pos)+b.Len()))
			}
		}
		if min(errs, 1) != test.errs {
			t.Errorf("%s: %d errors", name, errs)
		}
	}

	// A file that says how long it is.
	file := read(t, "testdata/joint.mp3")
	if _, err := Decode(bytes.NewReader(file[:len(file)/2])); err == nil {
		t.Error("no error for a file that is cut off")
	}
	for _, s := range []string{"", "ID3", "ID3\x04\x00\x00\x7f\x7f\x7f\x7f", "\xff\xfb", strings.Repeat("\xff\xfb\x90\x12", 9), strings.Repeat("x", 300000)} {
		if _, err := NewReader(strings.NewReader(s)); err == nil {
			t.Errorf("no error for %.10q", s)
		}
	}
}

func FuzzDecode(f *testing.F) {
	for _, name := range []string{"joint.mp3", "vbr.mp3", "mpeg2.mp3", "mpeg25.mp3", "free.mp3", "two.mp2", "two24.mp2"} {
		b := read(f, "testdata/"+name)
		f.Add(b[:min(len(b), 3000)])
	}
	f.Fuzz(func(t *testing.T, file []byte) {
		var want []*audio.Buffer
		var errs []string
		for _, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(file))
			if err != nil {
				return
			}
			r.Workers = workers
			n, failed := 0, 0
			for {
				b, err := r.Next()
				if err == io.EOF {
					break
				}
				if err != nil {
					if workers == 1 {
						errs = append(errs, err.Error())
					} else if failed >= len(errs) || errs[failed] != err.Error() {
						t.Fatalf("another error with several workers: %v", err)
					}
					if failed++; failed > 100000 {
						t.Fatal("the errors do not end")
					}
					continue
				}
				if err := b.Validate(); err != nil {
					t.Fatal(err)
				}
				if workers == 1 {
					want = append(want, b.Clone())
					continue
				}
				if n >= len(want) || want[n].Pos != b.Pos {
					t.Fatal("other samples with several workers")
				}
				equal(t, "workers", b, want[n])
				n++
			}
			if workers > 1 && n != len(want) {
				t.Fatal("fewer samples with several workers")
			}
		}
		// The samples must be the same after seeking.
		r, _ := NewReader(bytes.NewReader(file))
		for i := len(want) / 2; i < len(want); i += 7 {
			if err := r.SeekTo(want[i].Pos); err != nil {
				t.Fatal(err)
			}
			b, err := r.Next()
			for err != nil && err != io.EOF {
				b, err = r.Next()
			}
			if err != nil || b.Pos < want[i].Pos {
				t.Fatalf("seeking to %d: %v", want[i].Pos, err)
			}
		}
	})
}

func FuzzFrame(f *testing.F) {
	for _, name := range []string{"joint.mp3", "mpeg2.mp3", "two.mp2"} {
		list := frames(f, read(f, "testdata/"+name))
		f.Add(list[3], list[4])
	}
	f.Fuzz(func(t *testing.T, a, b []byte) {
		d := NewDecoder()
		for _, x := range [][]byte{a, b, a} {
			out, err := d.Decode(x)
			if err != nil {
				continue
			}
			if err := out.Validate(); err != nil {
				t.Fatal(err)
			}
		}
	})
}

func BenchmarkDecode(b *testing.B) {
	for _, name := range []string{"joint.mp3", "two.mp2"} {
		b.Run(name, func(b *testing.B) {
			list := frames(b, read(b, "testdata/"+name))
			d := NewDecoder()
			n := 0
			b.ReportAllocs()
			for b.Loop() {
				n = 0
				for _, f := range list {
					x, err := d.Decode(f)
					if err != nil {
						b.Fatal(err)
					}
					n += 2 * x.Channels * x.Len()
				}
			}
			b.SetBytes(int64(n))
		})
	}
}

// TestTiny reads frames without a bitrate that are smaller than their headers.
func TestTiny(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 200000 {
		var file []byte
		for len(file) < 14 {
			// Layers 1 to 3, with and without a checksum, padding and one more byte.
			file = append(file, 0xff, 0xfa|byte(rng.IntN(6)), byte(rng.IntN(2)*2), 0xc0)
			file = append(file, make([]byte, rng.IntN(3))...)
			file = file[:len(file)-rng.IntN(2)]
		}
		r, err := NewReader(bytes.NewReader(file))
		if err != nil {
			continue
		}
		for range 50 {
			if _, err := r.Next(); err == io.EOF {
				break
			}
		}
	}
}
