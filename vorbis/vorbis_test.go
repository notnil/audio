package vorbis

import (
	"bytes"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
	"github.com/notnil/audio/internal/ogg"
)

var names = []string{"stereo", "mono", "six"}

func read(t testing.TB, name string) []byte {
	t.Helper()
	b, err := os.ReadFile(filepath.FromSlash(name))
	if err != nil {
		t.Fatal(err)
	}
	return b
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

// TestDecode compares with libvorbis.
func TestDecode(t *testing.T) {
	for _, name := range names {
		want, err := flac.Decode(bytes.NewReader(read(t, "testdata/"+name+".flac")))
		if err != nil {
			t.Fatal(err)
		}
		r, err := audio.Open(bytes.NewReader(read(t, "testdata/"+name+".ogg")))
		if err != nil {
			t.Fatal(name, err)
		}
		if r.Len() != int64(want.Len()) {
			t.Errorf("%s: length %d, want %d", name, r.Len(), want.Len())
		}
		got, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(name, err)
		}
		if got.Len() != want.Len() || got.Speakers() != want.Speakers() || got.SampleRate != want.SampleRate {
			t.Fatalf("%s: %v with %d samples, want %v with %d", name, got.Format, got.Len(), want.Format, want.Len())
		}
		for c := range got.Float {
			for i, v := range got.Float[c] {
				w := float64(want.Int[c][i]) / (1 << 23)
				if d := math.Abs(float64(v) - w); d > 5e-7 {
					t.Fatalf("%s: channel %d is %v at %d, want %v", name, c, v, i, w)
				}
			}
		}
		if name == "stereo" {
			if m := r.(*Reader).Metadata(); m.Get("TITLE") != "Größe" || m.Get("ARTIST") != "Nobody" {
				t.Errorf("the tags are %+v", m.Tags)
			}
		}
	}
}

// TestRandom decodes streams of noise that use all of the format. The results are the powers of
// the channels, which are the same with libvorbis.
func TestRandom(t *testing.T) {
	for seed, want := range randomPowers {
		b, err := Decode(bytes.NewReader(randomStream(int64(seed))))
		if err != nil {
			t.Fatal(seed, err)
		}
		for c, s := range b.Float {
			sum := 0.
			for _, v := range s {
				sum += float64(v) * float64(v)
			}
			if got := math.Sqrt(sum / float64(len(s))); math.Abs(got-want[c]) > 1e-4*want[c]+1e-9 {
				t.Errorf("seed %d, channel %d: a power of %.6g instead of %.6g", seed, c, got, want[c])
			}
		}
	}
}

// packets returns the packets with sound of a file.
func packets(t testing.TB, file []byte) (c *Config, list [][]byte) {
	t.Helper()
	r := ogg.NewReader(bytes.NewReader(file), 0)
	var join ogg.Packets
	for {
		p, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatal(err)
		}
		join.Add(p, func(b []byte) { list = append(list, bytes.Clone(b)) })
	}
	c, err := NewConfig(list[0], list[1], list[2])
	if err != nil {
		t.Fatal(err)
	}
	return c, list[3:]
}

// repeated makes a file with the packets of a short one many times. The position of the first
// sample is start. If parts is more than 1, there are so many streams behind each other.
func repeated(t testing.TB, name string, times int, start int64, parts int) []byte {
	c, list := packets(t, read(t, "testdata/"+name+".ogg"))
	var file bytes.Buffer
	for part := range parts {
		w := ogg.NewWriter(&file, uint32(part))
		w.Packet(c.Headers[0], 0)
		w.Flush(false)
		w.Packet(c.Headers[1], 0)
		w.Packet(c.Headers[2], 0)
		w.Flush(false)
		at := start
		var last []byte
		for i := range times * len(list) {
			p := list[i%len(list)]
			at += int64(c.Samples(last, p))
			last = p
			w.Packet(p, at)
			if i%20 == 19 {
				w.Flush(false)
			}
		}
		w.Flush(true)
	}
	return file.Bytes()
}

func TestWorkers(t *testing.T) {
	for _, name := range names {
		file := repeated(t, name, 12, 5000, 2)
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
			if r.Len() != int64(got.Len()) {
				t.Errorf("%s: length %d, but there are %d samples", name, r.Len(), got.Len())
			}
			if workers == 1 {
				want = got
				continue
			}
			equal(t, name, got, want)
		}
	}
}

// TestDecoder decodes packets without a file.
func TestDecoder(t *testing.T) {
	for _, name := range names {
		file := read(t, "testdata/"+name+".ogg")
		c, list := packets(t, file)
		want, err := Decode(bytes.NewReader(file))
		if err != nil {
			t.Fatal(err)
		}
		if c, err = ParseConfig(c.Append(nil)); err != nil {
			t.Fatal(err)
		}
		d, err := NewDecoder(c)
		if err != nil {
			t.Fatal(err)
		}
		all := &audio.Buffer{Format: d.Format()}
		var last []byte
		for _, p := range list {
			b, err := d.Decode(p)
			if err != nil {
				t.Fatal(err)
			}
			if n := c.Samples(last, p); n != b.Len() {
				t.Fatalf("%d samples instead of %d", b.Len(), n)
			}
			last = p
			all.Append(b)
		}
		equal(t, name, all.Slice(0, want.Len()), want)
		if _, err := d.Decode(nil); err == nil {
			t.Error("an empty packet is fine")
		}
		if _, err := d.Decode([]byte{1}); err == nil {
			t.Error("a header is fine")
		}
	}
}

// TestSeek checks that the samples after seeking are exact.
func TestSeek(t *testing.T) {
	files := map[string][]byte{
		"short": read(t, "testdata/stereo.ogg"),
		"long":  repeated(t, "stereo", 15, 0, 1),
		"mono":  repeated(t, "mono", 40, 123456, 1),
		"six":   repeated(t, "six", 6, 0, 3),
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
		for i, at := range []int{0, 1, total / 3, total/2 + 7, total - 1, 1152, total / 5, total, total + 5000, 5000, total - 3000} {
			r.Workers = 1 + i%3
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
				equal(t, name, b, all.Slice(pos, pos+b.Len()))
				if pos += b.Len(); pos > at+50000 {
					break
				}
			}
		}
		if err := r.SeekTo(-1); err == nil {
			t.Error("seeking before the start works")
		}
	}
	r, err := NewReader(io.MultiReader(bytes.NewReader(files["short"])))
	if err != nil {
		t.Fatal(err)
	}
	if r.Len() != -1 {
		t.Error("the length of a stream is known")
	}
	if err := r.SeekTo(5); err != audio.ErrNotSeekable {
		t.Error("a stream can seek:", err)
	}
	b, err := audio.ReadAll(r)
	if err != nil {
		t.Fatal(err)
	}
	want, _ := Decode(bytes.NewReader(files["short"]))
	equal(t, "stream", b, want)
}

// TestDamage checks that the reader goes on behind damage, with the right positions.
func TestDamage(t *testing.T) {
	file := repeated(t, "stereo", 10, 0, 1)
	want, err := Decode(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	broken := bytes.Clone(file)
	broken[len(broken)/2] ^= 0x55
	short := append(bytes.Clone(file[:len(file)/2]), file[len(file)/2+3000:]...)
	for name, file := range map[string][]byte{"broken": broken, "short": short} {
		for _, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(file))
			if err != nil {
				t.Fatal(name, err)
			}
			r.Workers = workers
			errs, n := 0, 0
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
				equal(t, name, b, want.Slice(int(b.Pos), int(b.Pos)+b.Len()))
			}
			if errs != 1 || n < want.Len()*8/10 || n >= want.Len() {
				t.Errorf("%s: %d errors, %d of %d samples", name, errs, n, want.Len())
			}
		}
	}
	for _, s := range []string{"", "OggS", string(file[:50]), string(file[:3000]), strings.Repeat("x", 300000)} {
		if _, err := NewReader(strings.NewReader(s)); err == nil {
			t.Errorf("no error for %.10q", s)
		}
	}
	c, _ := packets(t, file)
	for i := range c.Headers[2] {
		if _, err := NewConfig(c.Headers[0], c.Headers[1], c.Headers[2][:i]); err == nil {
			t.Fatalf("a setup of %d bytes is fine", i)
		}
	}
	for i := range 200 {
		if _, err := ParseConfig(c.Append(nil)[:i]); err == nil {
			t.Fatalf("a configuration of %d bytes is fine", i)
		}
	}
}

func FuzzDecode(f *testing.F) {
	for _, name := range names {
		f.Add(read(f, "testdata/"+name+".ogg")[:4000])
	}
	for seed := range 6 {
		f.Add(randomStream(int64(seed)))
	}
	f.Fuzz(func(t *testing.T, file []byte) {
		ogg.Sign(file)
		var want *audio.Buffer
		for _, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(file))
			if err != nil {
				return
			}
			r.Workers = workers
			got := new(audio.Buffer)
			for range 1000 {
				b, err := r.Next()
				if err == io.EOF {
					break
				}
				if err == nil && b.Channels == r.Format().Channels && b.SampleRate == r.Format().SampleRate {
					got.Format = b.Format
					got.Append(b)
				}
			}
			if workers == 1 {
				want = got
			} else if got.Len() != want.Len() {
				t.Fatalf("%d samples instead of %d", got.Len(), want.Len())
			}
			if err := r.SeekTo(int64(len(file)) % max(r.Len(), 1)); err != nil {
				continue
			}
			r.Next()
		}
	})
}

// FuzzPacket feeds packets to decoders with good headers.
func FuzzPacket(f *testing.F) {
	var decoders []*Decoder
	for i := range 6 {
		var c *Config
		var list [][]byte
		if i < 3 {
			c, list = packets(f, read(f, "testdata/"+names[i]+".ogg"))
		} else {
			c, list = packets(f, randomStream(int64(i)))
		}
		d, err := NewDecoder(c)
		if err != nil {
			f.Fatal(err)
		}
		decoders = append(decoders, d)
		f.Add(uint8(i), list[3])
		f.Add(uint8(i), list[4])
	}
	f.Fuzz(func(t *testing.T, i uint8, packet []byte) {
		d := decoders[int(i)%len(decoders)]
		if b, err := d.Decode(packet); err == nil && b.Len() > 4096 {
			t.Fatalf("%d samples", b.Len())
		}
	})
}

func BenchmarkDecode(b *testing.B) {
	file := repeated(b, "stereo", 10, 0, 1)
	n := 0
	for b.Loop() {
		r, err := NewReader(bytes.NewReader(file))
		if err != nil {
			b.Fatal(err)
		}
		r.Workers = 1
		n = int(r.Len())
		for {
			if _, err := r.Next(); err == io.EOF {
				break
			} else if err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(n)*float64(b.N)/44100/b.Elapsed().Seconds(), "xrealtime")
}
