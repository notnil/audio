package opus

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
	"github.com/notnil/audio/internal/ogg"
)

// The .bit files in testdata come from opus_demo, the test program of libopus. Before each
// packet they have its size and the state that a decoder must have after it. The .flac
// files are what opus_demo and opusdec make of the streams.

func read(t testing.TB, name string) []byte {
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

type testPacket struct {
	data  []byte
	check uint32
}

func readBits(t testing.TB, name string) (list []testPacket) {
	b := read(t, "testdata/"+name+".bit")
	for len(b) >= 8 {
		n := binary.BigEndian.Uint32(b)
		list = append(list, testPacket{b[8 : 8+n : 8+n], binary.BigEndian.Uint32(b[4:])})
		b = b[8+n:]
	}
	return list
}

func reference(t testing.TB, name string) *audio.Buffer {
	b, err := flac.Decode(bytes.NewReader(read(t, "testdata/"+name+".flac")))
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// compare fails if samples differ by more than a limit, in steps of 16 bits.
func compare(t *testing.T, got, want *audio.Buffer, limit float64) {
	t.Helper()
	if got.Channels != want.Channels || got.Len() < want.Len() {
		t.Fatalf("%d samples in %d channels, want %d in %d", got.Len(), got.Channels, want.Len(), want.Channels)
	}
	worst := 0.
	for c := range want.Int {
		for i, v := range want.Int[c] {
			x := min(max(float64(got.Float[c][i])*32768, -32768), 32767)
			worst = max(worst, math.Abs(x-float64(v)))
		}
	}
	if worst > limit {
		t.Errorf("an error of %.1f", worst)
	}
}

func decodeBits(t *testing.T, name string, channels int, lost func(i int) bool) *audio.Buffer {
	d, err := NewDecoder(&Config{Channels: channels})
	if err != nil {
		t.Fatal(err)
	}
	all := &audio.Buffer{Format: d.Format()}
	length, gap := 0, 0
	for i, p := range readBits(t, name) {
		if len(p.data) == 0 || lost(i) {
			gap++
			continue
		}
		for ; gap > 0; gap-- {
			var next []byte
			if gap == 1 {
				next = p.data
			}
			b, err := d.Conceal(length, next)
			if err != nil {
				t.Fatal(err)
			}
			all.Append(b)
		}
		b, err := d.Decode(p.data)
		if err != nil {
			t.Fatal(err)
		}
		if n := PacketSamples(p.data); n != b.Len() {
			t.Errorf("packet %d has %d samples instead of %d", i, b.Len(), n)
		}
		length = b.Len()
		all.Append(b)
		if got := d.streams[0].check; got != p.check {
			t.Fatalf("the state after packet %d is %x instead of %x", i, got, p.check)
		}
	}
	return all
}

func TestDecode(t *testing.T) {
	for name, channels := range map[string]int{"music": 2, "short": 1, "speech": 2, "narrow": 1, "medium": 1, "hybrid": 2, "switch": 2} {
		t.Run(name, func(t *testing.T) {
			compare(t, decodeBits(t, name, channels, func(int) bool { return false }), reference(t, name), 1.1)
		})
	}
	// Any stream can be decoded to any number of channels.
	for name, channels := range map[string]int{"music": 1, "speech": 1, "hybrid": 1, "narrow": 2, "short": 2} {
		decodeBits(t, name, channels, func(int) bool { return false })
	}
}

func TestLoss(t *testing.T) {
	lost := []int{12, 17, 22, 29, 31, 32, 50, 51, 54, 63, 65, 68, 72, 73}
	for _, name := range []string{"music", "speech", "hybrid"} {
		t.Run(name, func(t *testing.T) {
			compare(t, decodeBits(t, name, 2, func(i int) bool { return slices.Contains(lost, i) }), reference(t, name+"-loss"), 10) // rounding adds up here
		})
	}
}

func TestOgg(t *testing.T) {
	for name, f := range map[string]audio.Format{"song": {Channels: 2}, "six": {Channels: 6, Layout: audio.Surround30 | audio.LowFrequency | audio.BackLeft | audio.BackRight}} {
		f.SampleRate = 48000
		r, err := audio.Open(bytes.NewReader(read(t, "testdata/"+name+".opus")))
		if err != nil {
			t.Fatal(err)
		}
		if r.Format() != f {
			t.Error("format", r.Format())
		}
		want := reference(t, name)
		if r.Len() != int64(want.Len()) {
			t.Errorf("length %d, want %d", r.Len(), want.Len())
		}
		got, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(err)
		}
		if got.Len() != want.Len() {
			t.Errorf("%d samples, want %d", got.Len(), want.Len())
		}
		compare(t, got, want, 1.1)
		if name == "song" && (r.Metadata().Get("TITLE") != "Test" || r.Metadata().Get("ARTIST") != "Nobody") {
			t.Error("tags", r.Metadata())
		}
	}
}

func equal(t *testing.T, got, want *audio.Buffer) {
	t.Helper()
	if got.Len() != want.Len() || got.Channels != want.Channels {
		t.Fatalf("%d samples instead of %d", got.Len(), want.Len())
	}
	for c := range want.Float {
		for i, v := range want.Float[c] {
			if math.Float32bits(got.Float[c][i]) != math.Float32bits(v) {
				t.Fatalf("channel %d differs at sample %d", c, i)
			}
		}
	}
}

// long makes an Ogg file that repeats packets for some time.
func long(t testing.TB, seconds, channels int, first int64, names ...string) []byte {
	var out bytes.Buffer
	c := Config{Channels: channels, PreSkip: 312}
	w := ogg.NewWriter(&out, uint32(seconds))
	w.Packet(c.Append(nil), 0)
	w.Flush(false)
	w.Packet([]byte("OpusTags\x00\x00\x00\x00\x00\x00\x00\x00"), 0)
	w.Flush(false)
	at := first
	for i := 0; at < first+int64(seconds)*Rate; i++ {
		for _, p := range readBits(t, names[i%len(names)]) {
			if len(p.data) == 0 {
				continue
			}
			at += int64(PacketSamples(p.data))
			w.Packet(p.data, at)
			if w.Pending() > 4000 {
				w.Flush(false)
			}
		}
	}
	w.Flush(true)
	return out.Bytes()
}

// TestWorkers checks that decoding on several goroutines gives the same samples.
func TestWorkers(t *testing.T) {
	seconds := 60
	if testing.Short() {
		seconds = 30
	}
	for _, names := range [][]string{{"music"}, {"music", "music", "music", "music", "music", "music", "speech"}, {"short"}, {"hybrid", "switch"}} {
		file := long(t, seconds, 2, 0, names...)
		var want *audio.Buffer
		for _, workers := range []int{1, 2, 5} {
			r, err := NewReader(bytes.NewReader(file))
			if err != nil {
				t.Fatal(err)
			}
			r.Workers = workers
			got, err := audio.ReadAll(r)
			if err != nil {
				t.Fatal(err)
			}
			if workers == 1 {
				want = got
				continue
			}
			equal(t, got, want)
			if names[0] == "music" && len(names) == 1 && r.alone != 0 {
				t.Error("the guesses were wrong")
			}
		}
	}
}

func TestSeek(t *testing.T) {
	song := read(t, "testdata/song.opus")
	files := map[string][]byte{
		"song":  song,
		"long":  long(t, 40, 2, 0, "music"),
		"cut":   long(t, 20, 2, 1234567, "short", "music"),
		"chain": slices.Concat(song, long(t, 10, 2, 0, "music"), long(t, 7, 1, 5000, "short")),
	}
	for name, file := range files {
		r, err := NewReader(bytes.NewReader(file))
		if err != nil {
			t.Fatal(name, err)
		}
		var all []*audio.Buffer
		total := int64(0)
		for {
			b, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(name, err)
			}
			if b.Pos != total {
				t.Fatalf("%s: position %d instead of %d", name, b.Pos, total)
			}
			total += int64(b.Len())
			all = append(all, b.Clone())
		}
		if r.Len() != total {
			t.Errorf("%s: length %d, but there are %d samples", name, r.Len(), total)
		}
		for _, at := range []int64{0, 1, total / 3, total/2 + 7, total - 1, 72000, total, total + 1000, 5000} {
			if err := r.SeekTo(at); err != nil {
				t.Fatal(name, err)
			}
			b, err := r.Next()
			if at >= total {
				if err != io.EOF {
					t.Errorf("%s: no end at %d: %v", name, at, err)
				}
				continue
			}
			if err != nil {
				t.Fatal(name, err)
			}
			if b.Pos != at {
				t.Fatalf("%s: sought %d, got %d", name, at, b.Pos)
			}
			// It takes a while until the samples are exact, but they should be similar.
			var want *audio.Buffer
			for _, x := range all {
				if x.Pos <= at && at < x.Pos+int64(x.Len()) {
					want = x.Slice(int(at-x.Pos), x.Len())
				}
			}
			signal, noise := 1e-9, 0.
			for i := range min(want.Len(), b.Len(), 48000) {
				v, d := float64(want.Float[0][i]), float64(want.Float[0][i]-b.Float[0][i])
				signal, noise = signal+v*v, noise+d*d
			}
			if db := 10 * math.Log10(signal/(noise+1e-20)); db < 15 {
				t.Errorf("%s: only %.1f dB after seeking to %d", name, db, at)
			}
		}
	}
}

// TestDamage checks that the reader goes on behind damage.
func TestDamage(t *testing.T) {
	file := long(t, 5, 2, 0, "music")
	file[len(file)/2] ^= 0xff
	r, err := NewReader(struct{ io.Reader }{bytes.NewReader(file)})
	if err != nil {
		t.Fatal(err)
	}
	if r.Len() != -1 {
		t.Error("the length is known")
	}
	errs, end := 0, int64(0)
	for {
		b, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			errs++
			continue
		}
		end = b.Pos + int64(b.Len())
	}
	whole, _ := NewReader(bytes.NewReader(long(t, 5, 2, 0, "music")))
	if errs != 1 || end != whole.Len() {
		t.Errorf("%d errors, and the end at %d instead of %d", errs, end, whole.Len())
	}
	if r.SeekTo(0) != audio.ErrNotSeekable {
		t.Error("a stream can seek")
	}
}

func TestConfig(t *testing.T) {
	for _, c := range []*Config{
		{Channels: 2, PreSkip: 312, SampleRate: 44100, Gain: -300},
		{Channels: 6, PreSkip: 65535, Family: 1, Streams: 4, Coupled: 2, Mapping: []byte{0, 4, 1, 2, 3, 5}},
		{Channels: 3, Family: 255, Streams: 1, Coupled: 1, Mapping: []byte{1, 255, 0}},
	} {
		got, err := ParseConfig(c.Append(nil))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Append(nil), c.Append(nil)) || got.Gain != c.Gain {
			t.Error("differs:", got, c)
		}
		if got, err = ParseMP4Config(c.AppendMP4(nil)); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got.Append(nil), c.Append(nil)) {
			t.Error("differs in MP4:", got, c)
		}
	}
	for _, c := range []*Config{{}, {Channels: 3}, {Channels: 2, Family: 1}, {Channels: 9, Family: 1, Streams: 9, Mapping: make([]byte, 9)}, {Channels: 1, Family: 255, Streams: 1, Mapping: []byte{1}}} {
		if _, err := NewDecoder(c); err == nil {
			t.Error("accepted", c)
		}
	}
}

// TestChannels decodes a packet with several streams to channels in another order.
func TestChannels(t *testing.T) {
	a, b := readBits(t, "music"), readBits(t, "hybrid")
	d, err := NewDecoder(&Config{Channels: 5, Family: 255, Streams: 2, Coupled: 2, Mapping: []byte{3, 0, 255, 1, 0}, Gain: 256})
	if err != nil {
		t.Fatal(err)
	}
	d1, _ := NewDecoder(&Config{Channels: 2, Gain: 256})
	d2, _ := NewDecoder(&Config{Channels: 2, Gain: 256})
	for i := range 20 {
		// Put the length into the first packet, which has one frame.
		n := len(a[i].data) - 1
		p := []byte{a[i].data[0]}
		if n < 252 {
			p = append(p, byte(n))
		} else {
			p = append(p, byte(252+n&3), byte((n-252)>>2))
		}
		p = append(append(p, a[i].data[1:]...), b[i].data...)
		got, err := d.Decode(p)
		if err != nil {
			t.Fatal(err)
		}
		x, _ := d1.Decode(a[i].data)
		y, _ := d2.Decode(b[i].data)
		want := &audio.Buffer{Format: d.Format(), Float: [][]float32{y.Float[1], x.Float[0], make([]float32, x.Len()), x.Float[1], x.Float[0]}}
		equal(t, got, want)
	}
}

func FuzzDecode(f *testing.F) {
	files, _ := filepath.Glob("testdata/*.opus")
	for _, name := range files {
		data := read(f, name)
		f.Add(data[:min(len(data), 9000)], false)
		f.Add(data[len(data)-min(len(data), 9000):], true)
	}
	f.Fuzz(func(t *testing.T, data []byte, head bool) {
		if head {
			data = append(long(t, 0, 2, 0, "music"), data...)
		}
		data = bytes.Clone(data)
		ogg.Sign(data)
		var want []*audio.Buffer
		for _, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				return
			}
			r.Workers = workers
			var got []*audio.Buffer
			for range 200 {
				b, err := r.Next()
				if err == io.EOF {
					break
				}
				if err == nil {
					got = append(got, b.Clone())
				}
			}
			if workers == 1 {
				want = got
			} else if len(want) > 0 && len(got) > 0 && got[0].Pos != want[0].Pos {
				t.Error("the start depends on the number of goroutines")
			}
			if r.SeekTo(r.Len()/2) == nil {
				r.Next()
			}
		}
	})
}

func FuzzPacket(f *testing.F) {
	for _, name := range []string{"music", "short", "speech", "hybrid", "switch"} {
		list := readBits(f, name)
		for _, i := range []int{3, 10, 20} {
			if len(list[i].data) > 0 && len(list[i+1].data) > 0 {
				f.Add(list[i].data, list[i+1].data, byte(i))
			}
		}
	}
	f.Fuzz(func(t *testing.T, a, b []byte, kind byte) {
		c := &Config{Channels: 1 + int(kind&1)}
		if kind&2 != 0 {
			c = &Config{Channels: 3, Family: 255, Streams: 2, Coupled: 1, Mapping: []byte{0, 1, 2}}
		}
		d, err := NewDecoder(c)
		if err != nil {
			t.Fatal(err)
		}
		for i, p := range [][]byte{a, b, nil, b, a, nil, a} {
			if p != nil {
				x, err := d.Decode(p)
				if err == nil && x.Len() != PacketSamples(p) {
					t.Error("wrong length")
				}
				continue
			}
			var next []byte
			if kind&4 != 0 {
				next = [][]byte{2: b, 5: a}[i]
			}
			if _, err := d.Conceal(120*(1+int(kind>>3)), next); err != nil {
				t.Error(err)
			}
		}
	})
}

func BenchmarkDecode(b *testing.B) {
	for _, name := range []string{"music", "speech", "hybrid"} {
		file := long(b, 20, 2, 0, name)
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(20 * Rate * 4)
			for b.Loop() {
				r, err := NewReader(bytes.NewReader(file))
				if err != nil {
					b.Fatal(err)
				}
				for {
					if _, err := r.Next(); err != nil {
						break
					}
				}
			}
		})
	}
}
