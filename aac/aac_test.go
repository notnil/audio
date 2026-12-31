package aac

import (
	"bytes"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
)

func read(t testing.TB, name string) []byte {
	data, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// difference returns the power of the difference of two channels in dB, relative to
// the first one, and the largest difference.
func difference(a, b []float32) (db, most float64) {
	var sum, all float64
	for i, v := range a {
		d := float64(v) - float64(b[i])
		sum += d * d
		all += float64(v) * float64(v)
		most = max(most, math.Abs(d))
	}
	return 10 * math.Log10(sum/all), most
}

// TestDecode compares with what FFmpeg makes of files from several encoders. Those
// samples are in FLAC files with 24 bits.
func TestDecode(t *testing.T) {
	files, _ := filepath.Glob("testdata/*.aac")
	if len(files) == 0 {
		t.Fatal("no files")
	}
	for _, name := range files {
		got, err := Decode(bytes.NewReader(read(t, name)))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		ints, err := flac.Decode(bytes.NewReader(read(t, strings.TrimSuffix(name, ".aac")+".flac")))
		if err != nil {
			t.Fatal(err)
		}
		if ints.SampleRate != got.SampleRate || ints.Channels != got.Channels {
			t.Errorf("%s: the format is %v", name, got.Format)
			continue
		}
		var want audio.Buffer
		audio.Convert(&want, ints, 0)
		// FFmpeg leaves out the first packet of FAAC, which is empty.
		if extra := got.Len() - want.Len(); extra == 1024 {
			got = got.Slice(extra, got.Len())
		} else if extra != 0 {
			t.Errorf("%s: %d samples instead of %d", name, got.Len(), want.Len())
			continue
		}
		for c := range got.Float {
			if strings.HasSuffix(name, "noise.aac") {
				// The noise has to be different, but not its power.
				var a, b float64
				for i, v := range want.Float[c] {
					w := got.Float[c][i]
					a += float64(v) * float64(v)
					b += float64(w) * float64(w)
				}
				if db := 10 * math.Log10(b/a); math.Abs(db) > 0.1 {
					t.Errorf("%s, channel %d: %.2f dB too loud", name, c, db)
				}
				continue
			}
			limit := 4. / (1 << 23)
			if got.SampleRate == 44100 && (strings.HasSuffix(name, "high.aac") || strings.HasSuffix(name, "stereo.aac")) {
				limit = 1e-5 // HE-AAC divides by small differences
			}
			if db, most := difference(want.Float[c], got.Float[c]); most > limit {
				t.Errorf("%s, channel %d: error of %g, %.0f dB", name, c, most, db)
			}
		}
	}
}

func TestReader(t *testing.T) {
	data := read(t, "testdata/fdk.aac")
	data = bytes.Repeat(data, 8)
	var want *audio.Buffer
	for _, workers := range []int{1, 2, 3, 8} {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		r.Workers = workers
		got, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		if want == nil {
			want = got
		}
		equal(t, got, want)
		for range 10 {
			at := rand.IntN(want.Len())
			if err := r.SeekTo(int64(at)); err != nil {
				t.Fatal(err)
			}
			got, err := audio.ReadAll(r)
			if err != nil || got.Pos != int64(at) {
				t.Fatal(at, got.Pos, err)
			}
			equal(t, got, want.Slice(at, want.Len()))
		}
	}
	// Damage in the middle loses some frames, but not more.
	bad := bytes.Clone(data)
	clear(bad[len(bad)/2:][:1000])
	r, err := NewReader(io.MultiReader(bytes.NewReader(bad)))
	if err != nil {
		t.Fatal(err)
	}
	n, errs := 0, 0
	for {
		b, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			errs++
			continue
		}
		n += b.Len()
	}
	if errs == 0 || errs > 3 || n < want.Len()-10*1024 {
		t.Errorf("%d errors, %d of %d samples left", errs, n, want.Len())
	}
	// A file may be cut off.
	b, err := Decode(bytes.NewReader(data[:len(data)-100]))
	if err == nil || b.Len() != want.Len()-1024 {
		t.Errorf("a file that is cut off gives %d of %d samples and %v", b.Len(), want.Len(), err)
	}
	if _, err := Decode(bytes.NewReader(append([]byte("ID3\x04\x00\x00\x00\x00\x00\x05hello"), data...))); err != nil {
		t.Errorf("with a tag: %v", err)
	}
	if r, err := audio.Open(bytes.NewReader(data)); err != nil || r.Format().Channels != 2 {
		t.Errorf("Open: %v", err)
	}
}

func equal(t *testing.T, got, want *audio.Buffer) {
	t.Helper()
	if got.Len() != want.Len() {
		t.Fatalf("%d samples instead of %d", got.Len(), want.Len())
	}
	for c := range want.Float {
		for i, v := range want.Float[c] {
			if math.Float32bits(got.Float[c][i]) != math.Float32bits(v) {
				t.Fatalf("channel %d, sample %d: %g instead of %g", c, i, got.Float[c][i], v)
			}
		}
	}
}

func TestConfig(t *testing.T) {
	for _, c := range []Config{
		{Object: 2, SampleRate: 44100, ChannelConfig: 2, FrameLen: 1024},
		{Object: 2, SampleRate: 8000, ChannelConfig: 1, FrameLen: 960},
		{Object: 2, SampleRate: 12345, ChannelConfig: 7, FrameLen: 1024},
		{Object: 2, SampleRate: 24000, ChannelConfig: 2, FrameLen: 1024, SBR: true, ExtensionRate: 48000},
		{Object: 2, SampleRate: 22050, ChannelConfig: 1, FrameLen: 1024, SBR: true, PS: true, ExtensionRate: 44100},
		{Object: 2, SampleRate: 11111, ChannelConfig: 1, FrameLen: 960, SBR: true, PS: true, ExtensionRate: 22222},
	} {
		got, err := ParseConfig(c.Append(nil))
		if err != nil || got.SampleRate != c.SampleRate || got.ChannelConfig != c.ChannelConfig || got.FrameLen != c.FrameLen ||
			got.SBR != c.SBR || got.PS != c.PS || got.ExtensionRate != c.ExtensionRate {
			t.Errorf("%+v became %+v, %v", c, got, err)
		}
	}
	// HE-AAC, announced in front and behind.
	for _, data := range [][]byte{{0x2b, 0x92, 0x08, 0x00}, {0x13, 0x90, 0x56, 0xe5, 0xa0}} {
		c, err := ParseConfig(data)
		if err != nil || !c.SBR || c.Object != 2 || c.SampleRate != 22050 || c.ExtensionRate != 44100 {
			t.Errorf("%x: %+v, %v", data, c, err)
		}
	}
	if _, err := ParseConfig(nil); err == nil {
		t.Error("an empty configuration is fine")
	}
}

func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.aac")
	for _, name := range files {
		data := read(f, name)
		f.Add(data[:min(len(data), 3000)])
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			return
		}
		r.Workers = 1
		for range 2000 {
			if _, err := r.Next(); err == io.EOF {
				return
			}
		}
	})
}

func FuzzPacket(f *testing.F) {
	for _, name := range []string{"fdk", "lavc", "six", "faac"} {
		r, err := NewReader(bytes.NewReader(read(f, "testdata/"+name+".aac")))
		if err != nil {
			f.Fatal(err)
		}
		for range 5 {
			data, h, _, _ := r.frame()
			f.Add(r.config.Append(nil), bytes.Clone(data))
			_ = h
		}
	}
	f.Fuzz(func(t *testing.T, config, data []byte) {
		d, err := NewDecoder(config)
		if err != nil || d.format.Channels > 16 {
			return
		}
		d.Decode(data)
		want := d.config.FrameLen
		if d.config.SBR && d.config.ExtensionRate > d.config.SampleRate {
			want *= 2
		}
		if b, err := d.Decode(data); err == nil && b.Len() != want {
			t.Fatal(b.Len())
		}
	})
}

func BenchmarkDecode(b *testing.B) {
	data := bytes.Repeat(read(b, "testdata/fdk.aac"), 20)
	var n int
	for b.Loop() {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			b.Fatal(err)
		}
		r.Workers = 1
		n = 0
		for {
			x, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
			n += x.Len()
		}
	}
	b.ReportMetric(float64(n)/44100*float64(b.N)/b.Elapsed().Seconds(), "xrealtime")
}

// TestDamagedPackets checks that the frames after damaged ones do not depend on the number of
// goroutines.
func TestDamagedPackets(t *testing.T) {
	data := bytes.Repeat(read(t, "testdata/fdk.aac"), 8)
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	rnd := rand.New(rand.NewPCG(3, 4))
	for at, i := 0, 0; at+7 < len(data); i++ {
		size := int(data[at+3]&3)<<11 | int(data[at+4])<<3 | int(data[at+5])>>5
		if i%32 >= 29 || rnd.IntN(8) == 0 { // often at the end of a batch
			for range 20 {
				data[at+9+rnd.IntN(size-9)] ^= byte(1 + rnd.IntN(255))
			}
		}
		at += size
	}
	type result struct {
		b   *audio.Buffer
		err bool
	}
	var want []result
	errs := 0
	for _, workers := range []int{1, 2, 5} {
		if r, err = NewReader(bytes.NewReader(data)); err != nil {
			t.Fatal(err)
		}
		r.Workers = workers
		var got []result
		for {
			b, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				got = append(got, result{nil, true})
				errs++
				continue
			}
			got = append(got, result{b.Clone(), false})
		}
		if want == nil {
			want = got
		}
		if len(got) != len(want) {
			t.Fatal(len(got), len(want))
		}
		for i := range got {
			if got[i].err != want[i].err {
				t.Fatalf("%d goroutines: another error for frame %d", workers, i)
			}
			if !got[i].err {
				equal(t, got[i].b, want[i].b)
			}
		}
	}
	if errs == 0 {
		t.Error("nothing was damaged")
	}
}
