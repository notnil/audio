package aiff

import (
	"bytes"
	"errors"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/pcm"
)

func noise(f audio.Format, n int) *audio.Buffer {
	rnd := rand.New(rand.NewPCG(uint64(f.Bits), uint64(f.Channels)))
	b := audio.NewBuffer(f, n)
	for _, s := range b.Int {
		for i := range s {
			s[i] = int32(rnd.Uint32()) >> (32 - f.Bits)
		}
	}
	for _, s := range b.Float {
		for i := range s {
			s[i] = float32(rnd.IntN(1<<24)-1<<23) / (1 << 23)
		}
	}
	return b
}

func TestRoundTrip(t *testing.T) {
	metas := []*audio.Metadata{
		{Tags: []audio.Tag{{Name: "TITLE", Value: "Ünïcode"}, {Name: "ARTIST", Value: "x"}}},
		{Tags: []audio.Tag{{Name: "TITLE", Value: "a"}, {Name: "ALBUM", Value: "b"}}, Pictures: []audio.Picture{{Type: 3, MIME: "image/png", Data: []byte("12345")}}},
	}
	for i, bits := range []int{0, 1, 4, 8, 12, 16, 20, 24, 27, 32} {
		for _, channels := range []int{1, 2, 3, 6} {
			for _, n := range []int{0, 1, 3, 50001} {
				f := audio.Format{SampleRate: []int{44100, 1, 192000, 11025}[i%4], Channels: channels, Bits: bits}
				want, meta := noise(f, n), metas[i%2]
				name := filepath.Join(t.TempDir(), "x.aiff")
				file, err := os.Create(name)
				if err != nil {
					t.Fatal(err)
				}
				w, err := NewWriter(file, f, &Options{Metadata: meta})
				if err != nil {
					t.Fatal(err)
				}
				for lo := 0; lo < n; lo += 20000 {
					if err := w.Write(want.Slice(lo, min(lo+20000, n))); err != nil {
						t.Fatal(err)
					}
				}
				if err := w.Close(); err != nil {
					t.Fatal(err)
				}
				file.Close()
				var whole bytes.Buffer
				if err := Encode(&whole, want, &Options{Metadata: meta}); err != nil {
					t.Fatal(err)
				}
				onDisk, _ := os.ReadFile(name)
				if !bytes.Equal(onDisk, whole.Bytes()) {
					t.Fatalf("%+v: a file that is completed at the end differs", f)
				}
				for _, r := range []io.Reader{bytes.NewReader(onDisk), &whole} {
					d, err := audio.Open(r)
					if err != nil {
						t.Fatal(err)
					}
					if d.Format() != f || d.Len() != int64(n) {
						t.Fatalf("%d samples of %+v become %d of %+v", n, f, d.Len(), d.Format())
					}
					if got := d.Metadata(); !reflect.DeepEqual(got.Tags, meta.Tags) || !reflect.DeepEqual(got.Pictures, meta.Pictures) {
						t.Fatal("metadata:", got)
					}
					got, err := audio.ReadAll(d)
					if err != nil {
						t.Fatal(err)
					}
					if n > 0 && (!reflect.DeepEqual(got.Int, want.Int) && bits > 0 || !reflect.DeepEqual(got.Float, want.Float) && bits == 0) {
						t.Fatalf("%+v, %d samples: samples differ", f, n)
					}
				}
			}
		}
	}
}

func TestFFmpeg(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
	src := noise(audio.Format{SampleRate: 48000, Channels: 2, Bits: 24}, 5000)
	name := filepath.Join(t.TempDir(), "x.aiff")
	run := func(in []byte, args ...string) []byte {
		cmd := exec.Command("ffmpeg", append([]string{"-v", "error"}, args...)...)
		cmd.Stdin = bytes.NewReader(in)
		out, err := cmd.Output()
		if err != nil {
			t.Fatal(args, err)
		}
		return out
	}
	for _, e := range []pcm.Encoding{pcm.S8, pcm.S16BE, pcm.S24BE, pcm.S32BE, pcm.F32BE, pcm.F64BE, pcm.ALaw, pcm.MuLaw} {
		var file bytes.Buffer
		if err := Encode(&file, src, &Options{Encoding: e}); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(name, file.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		// The bytes of the samples, with the name of the encoding that FFmpeg also uses.
		want := pcm.Append(nil, src, e)
		if got := run(nil, "-i", name, "-c:a", "pcm_"+e.String(), "-f", "data", "-map", "0:a", "-"); !bytes.Equal(got, want) {
			t.Errorf("%v: FFmpeg reads other samples", e)
		}
	}
	raw := pcm.Append(nil, src, pcm.S24LE)
	for _, e := range []pcm.Encoding{pcm.S8, pcm.S16BE, pcm.S16LE, pcm.S24BE, pcm.S32BE, pcm.F32BE, pcm.F64BE, pcm.ALaw, pcm.MuLaw} {
		run(raw, "-f", "s24le", "-ar", "48000", "-ac", "2", "-i", "-", "-metadata", "title=T", "-c:a", "pcm_"+e.String(), "-y", name)
		data, err := os.ReadFile(name)
		if err != nil {
			t.Fatal(err)
		}
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			t.Fatal(e, err)
		}
		b, err := audio.ReadAll(r)
		if err != nil {
			t.Fatal(e, err)
		}
		want := run(nil, "-i", name, "-f", "f32le", "-")
		var got audio.Buffer
		audio.Convert(&got, b, 0)
		if r.Encoding() != e || r.Metadata().Get("TITLE") != "T" || !bytes.Equal(pcm.Append(nil, &got, pcm.F32LE), want) {
			t.Errorf("%v: differs from FFmpeg", e)
		}
	}
}

func TestSeek(t *testing.T) {
	b := noise(audio.Format{SampleRate: 8000, Channels: 2, Bits: 16}, 40000)
	var file bytes.Buffer
	if err := Encode(&file, b, nil); err != nil {
		t.Fatal(err)
	}
	r, err := NewReader(bytes.NewReader(file.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	for _, pos := range []int64{39999, 0, 12345, 40000, 99999} {
		if err := r.SeekTo(pos); err != nil {
			t.Fatal(err)
		}
		got, err := r.Next()
		if pos >= 40000 {
			if err != io.EOF {
				t.Fatal("behind the end:", err)
			}
		} else if err != nil || got.Pos != pos || got.Int[1][0] != b.Int[1][pos] {
			t.Fatal(pos, err)
		}
	}
}

func TestErrors(t *testing.T) {
	b := noise(audio.Format{SampleRate: 8000, Channels: 2, Bits: 16}, 100)
	var file bytes.Buffer
	if err := Encode(&file, b, nil); err != nil {
		t.Fatal(err)
	}
	for n := range 60 {
		_, err := NewReader(bytes.NewReader(file.Bytes()[:n]))
		var damage *audio.FormatError
		if n < 54 && !errors.As(err, &damage) {
			t.Fatal(n, err)
		}
	}
	// A stream that ends too early.
	r, err := NewReader(struct{ io.Reader }{bytes.NewReader(file.Bytes()[:200])})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := audio.ReadAll(r); err == nil {
		t.Error("no error for a short stream")
	}
	if _, err := r.Next(); err != io.EOF && err == nil {
		t.Error(err)
	}
	w, err := NewWriter(struct{ io.Writer }{io.Discard}, b.Format, &Options{Samples: 50})
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(w.Write(b), w.Close()); err == nil {
		t.Error("no error for a wrong number of samples")
	}
}

func TestRate(t *testing.T) {
	for _, rate := range []int{1, 8000, 11025, 44100, 48000, 192000, math.MaxInt32} {
		if got, ok := parseRate(appendRate(nil, rate)); !ok || got != rate {
			t.Error(rate, got)
		}
	}
	// 22254.545454..., of old Macintosh computers.
	if got, _ := parseRate([]byte{0x40, 0x0d, 0xad, 0xdd, 0x17, 0x45, 0xd1, 0x45, 0x82, 0x6b}); got != 22255 {
		t.Error(got)
	}
}

func FuzzDecode(f *testing.F) {
	for i, bits := range []int{0, 8, 12, 24} {
		var file bytes.Buffer
		Encode(&file, noise(audio.Format{SampleRate: 8000, Channels: 1 + i%2, Bits: bits}, 50), &Options{Metadata: &audio.Metadata{Tags: []audio.Tag{{Name: "TITLE", Value: "x"}, {Name: "MOOD", Value: "y"}}[:1+i%2]}})
		f.Add(file.Bytes())
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		for _, src := range []io.Reader{bytes.NewReader(data), struct{ io.Reader }{bytes.NewReader(data)}} {
			r, err := NewReader(src)
			if err != nil {
				continue
			}
			if err := r.Format().Validate(); err != nil {
				t.Fatal(err)
			}
			total := int64(0)
			for {
				b, err := r.Next()
				if err != nil {
					break
				}
				if b.Pos != total {
					t.Fatal("position", b.Pos)
				}
				total += int64(b.Len())
			}
			if total > r.Len() {
				t.Fatal(total, "samples instead of", r.Len())
			}
			r.SeekTo(3)
			r.Next()
		}
	})
}
