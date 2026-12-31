package wav

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math/rand/v2"
	"os"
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
			s[i] = rnd.Float32()*2 - 1
		}
	}
	return b
}

// writeOnly hides the other methods of a writer.
type writeOnly struct{ io.Writer }

func TestRoundTrip(t *testing.T) {
	meta := &audio.Metadata{Tags: []audio.Tag{{Name: "TITLE", Value: "Ünïcode"}, {Name: "ARTIST", Value: "x"}}}
	for _, bits := range []int{0, 1, 4, 8, 12, 16, 20, 24, 27, 32} {
		for _, channels := range []int{1, 2, 3, 6, 9} {
			for _, n := range []int{0, 1, 3, 50001} {
				f := audio.Format{SampleRate: 44100, Channels: channels, Bits: bits, Layout: audio.DefaultLayout(channels)}
				if channels == 2 {
					f.Layout = audio.SideLeft | audio.SideRight
				}
				want := noise(f, n)
				name := filepath.Join(t.TempDir(), "x.wav")
				file, err := os.Create(name)
				if err != nil {
					t.Fatal(err)
				}
				var streamed, whole bytes.Buffer
				for _, w := range []io.Writer{file, &streamed} {
					e, err := NewWriter(w, f, &Options{Metadata: meta})
					if err != nil {
						t.Fatal(err)
					}
					for lo := 0; lo < n; lo += 20000 {
						if err := e.Write(want.Slice(lo, min(lo+20000, n))); err != nil {
							t.Fatal(err)
						}
					}
					if err := e.Close(); err != nil {
						t.Fatal(err)
					}
				}
				file.Close()
				if err := Encode(&whole, want, &Options{Metadata: meta}); err != nil {
					t.Fatal(err)
				}
				onDisk, _ := os.ReadFile(name)
				if !bytes.Equal(onDisk, whole.Bytes()) {
					t.Fatalf("%+v: patching the header gives another file than knowing the size", f)
				}
				for i, r := range []io.Reader{bytes.NewReader(onDisk), &streamed} {
					d, err := NewReader(r)
					if err != nil {
						t.Fatal(err)
					}
					if d.Format() != f && channels != 1 && channels != 9 {
						t.Fatalf("format %+v becomes %+v", f, d.Format())
					}
					if d.Metadata().Get("TITLE") != "Ünïcode" {
						t.Fatal("tags:", d.Metadata())
					}
					if want := []int64{int64(n), -1}[i]; d.Len() != want {
						t.Fatalf("length %d, want %d", d.Len(), want)
					}
					got, err := audio.ReadAll(d)
					if err != nil {
						t.Fatal(err)
					}
					if n > 0 && (!reflect.DeepEqual(got.Int, want.Int) && bits > 0 || !reflect.DeepEqual(got.Float, want.Float) && bits == 0) {
						t.Fatalf("%+v, %d samples, reader %d: samples differ", f, n, i)
					}
				}
			}
		}
	}
}

func TestSeek(t *testing.T) {
	f := audio.Format{SampleRate: 8000, Channels: 2, Bits: 16}
	b := noise(f, 40000)
	var file bytes.Buffer
	if err := Encode(&file, b, nil); err != nil {
		t.Fatal(err)
	}
	r, err := audio.Open(bytes.NewReader(file.Bytes()))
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
			continue
		}
		if err != nil || got.Pos != pos || got.Int[1][0] != b.Int[1][pos] {
			t.Fatalf("seek to %d: %v", pos, err)
		}
	}
	r, err = audio.Open(writeTo{&file}.reader())
	if err != nil {
		t.Fatal(err)
	}
	if err := r.SeekTo(0); err != audio.ErrNotSeekable {
		t.Fatal("seek in a stream:", err)
	}
}

type writeTo struct{ io.Reader }

func (w writeTo) reader() io.Reader { return struct{ io.Reader }{w.Reader} }

// A file of 4 GB or more has its sizes in another chunk. This writes the header
// of one without its samples.
func TestLarge(t *testing.T) {
	f := audio.Format{SampleRate: 48000, Channels: 2, Bits: 16}
	var file bytes.Buffer
	const n = 3 << 30
	if _, err := NewWriter(writeOnly{&file}, f, &Options{Samples: n}); err != nil {
		t.Fatal(err)
	}
	if string(file.Bytes()[:4]) != "RF64" || string(file.Bytes()[12:16]) != "ds64" {
		t.Fatalf("header: %q", file.Bytes()[:16])
	}
	d, err := NewReader(struct{ io.Reader }{&file})
	if err != nil {
		t.Fatal(err)
	}
	if d.Len() != n {
		t.Fatal("length", d.Len())
	}
	var bad *audio.FormatError
	if _, err := d.Next(); !errors.As(err, &bad) {
		t.Fatal("missing samples:", err)
	}
}

func TestEncodings(t *testing.T) {
	b := noise(audio.Format{SampleRate: 8000, Channels: 1, Bits: 16}, 999)
	for _, e := range []pcm.Encoding{pcm.U8, pcm.S16LE, pcm.S24LE, pcm.S32LE, pcm.F32LE, pcm.F64LE, pcm.ALaw, pcm.MuLaw} {
		var file bytes.Buffer
		if err := Encode(&file, b, &Options{Encoding: e}); err != nil {
			t.Fatal(err)
		}
		d, err := NewReader(&file)
		if err != nil {
			t.Fatal(err)
		}
		if d.Encoding() != e || d.Len() != 999 {
			t.Errorf("%v becomes %v, %d samples", e, d.Encoding(), d.Len())
		}
	}
	if err := Encode(io.Discard, b, &Options{Encoding: pcm.S16BE}); err == nil {
		t.Error("wrote a big endian file")
	}
}

// Files from old Motorola machines are big endian.
func TestBigEndian(t *testing.T) {
	be := binary.BigEndian
	h := append([]byte("RIFX"), 0, 0, 0, 40)
	h = append(h, "WAVEfmt "...)
	h = be.AppendUint32(h, 16)
	for _, v := range []uint16{1, 1, 0, 8000, 0, 16000, 2, 16} {
		h = be.AppendUint16(h, v)
	}
	h = append(h, "data"...)
	h = be.AppendUint32(h, 4)
	h = append(h, 0x12, 0x34, 0xff, 0xfe)
	b, err := Decode(bytes.NewReader(h))
	if err != nil {
		t.Fatal(err)
	}
	if b.Int[0][0] != 0x1234 || b.Int[0][1] != -2 || b.SampleRate != 8000 {
		t.Error(b)
	}
}

func FuzzDecode(f *testing.F) {
	for _, bits := range []int{0, 8, 12, 24} {
		var file bytes.Buffer
		Encode(&file, noise(audio.Format{SampleRate: 8000, Channels: 3, Bits: bits}, 20),
			&Options{Metadata: &audio.Metadata{Tags: []audio.Tag{{Name: "TITLE", Value: "a"}}}})
		f.Add(file.Bytes())
		f.Add(append(file.Bytes(), "LIST\x0c\x00\x00\x00INFOIART\x01\x00\x00\x00b\x00"...))
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		for _, r := range []io.Reader{bytes.NewReader(data), struct{ io.Reader }{bytes.NewReader(data)}} {
			d, err := NewReader(r)
			if err != nil {
				continue
			}
			for {
				b, err := d.Next()
				if err != nil {
					break
				}
				if err := b.Validate(); err != nil {
					t.Fatal(err)
				}
			}
			d.SeekTo(3)
			d.Next()
		}
	})
}

func BenchmarkDecode(b *testing.B) {
	for _, bits := range []int{16, 24, 0} {
		b.Run(map[int]string{16: "s16", 24: "s24", 0: "f32"}[bits], func(b *testing.B) {
			var file bytes.Buffer
			Encode(&file, noise(audio.Format{SampleRate: 8000, Channels: 2, Bits: bits}, 1<<20), nil)
			b.SetBytes(int64(file.Len()))
			b.ReportAllocs()
			for b.Loop() {
				d, _ := NewReader(bytes.NewReader(file.Bytes()))
				for {
					if _, err := d.Next(); err != nil {
						break
					}
				}
			}
		})
	}
}

func BenchmarkEncode(b *testing.B) {
	for _, bits := range []int{16, 24, 0} {
		b.Run(map[int]string{16: "s16", 24: "s24", 0: "f32"}[bits], func(b *testing.B) {
			src := noise(audio.Format{SampleRate: 8000, Channels: 2, Bits: bits}, 1<<20)
			b.SetBytes(int64(2 << 20 * map[int]int{16: 2, 24: 3, 0: 4}[bits]))
			b.ReportAllocs()
			for b.Loop() {
				Encode(io.Discard, src, nil)
			}
		})
	}
}
