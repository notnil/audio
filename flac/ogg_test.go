package flac

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/ogg"
)

func oggFile(t testing.TB, src *audio.Buffer, o Options) []byte {
	t.Helper()
	o.Ogg = true
	var file bytes.Buffer
	if err := Encode(&file, src, &o); err != nil {
		t.Fatal(err)
	}
	return file.Bytes()
}

func TestOgg(t *testing.T) {
	for i, kind := range kinds {
		f := audio.Format{SampleRate: 44100, Channels: 1 + i, Bits: []int{16, 24, 8, 32}[i%4]}
		for _, n := range []int{0, 1, 4096, 100000} {
			check(t, oggFile(t, signalOf(kind, f, n), Options{Effort: 1 + i}), signalOf(kind, f, n))
		}
	}
	f := audio.Format{SampleRate: 48000, Channels: 2, Bits: 16}
	src := signalOf("tone", f, 50000)
	meta := &audio.Metadata{
		Tags:     []audio.Tag{{Name: "TITLE", Value: "a"}},
		Pictures: []audio.Picture{{Type: 3, MIME: "image/png", Data: bytes.Repeat([]byte("x"), 200000)}},
	}
	file := oggFile(t, src, Options{Metadata: meta})
	r, err := audio.Open(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	if got := r.Metadata(); !reflect.DeepEqual(got.Tags, meta.Tags) || !reflect.DeepEqual(got.Pictures, meta.Pictures) {
		t.Error("the metadata differs")
	}

	// Without seeking.
	var out bytes.Buffer
	w, err := NewWriter(struct{ io.Writer }{&out}, f, &Options{Ogg: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(w.Write(src), w.Close()); err != nil {
		t.Fatal(err)
	}
	d, err := NewReader(struct{ io.Reader }{&out})
	if err != nil {
		t.Fatal(err)
	}
	got, err := audio.ReadAll(d)
	if err != nil || !reflect.DeepEqual(got.Int, src.Int) || d.Len() != -1 {
		t.Error("without seeking:", err)
	}
}

func TestOggReference(t *testing.T) {
	data, err := os.ReadFile("testdata/reference.oga")
	if err != nil {
		t.Fatal(err)
	}
	r, err := NewReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if r.VerifyMD5(); r.hash == nil {
		t.Fatal("no check sum")
	}
	b, err := audio.ReadAll(r)
	if err != nil || b.Len() != 12000 || r.Len() != 12000 || r.Metadata().Get("TITLE") != "Test" {
		t.Error(err, b.Len(), r.Metadata())
	}

	src := signalOf("walk", audio.Format{SampleRate: 44100, Channels: 2, Bits: 16}, 200000)
	name := filepath.Join(t.TempDir(), "x.oga")
	if err := os.WriteFile(name, oggFile(t, src, Options{Effort: 9}), 0o644); err != nil {
		t.Fatal(err)
	}
	want := appendRaw(nil, src)
	for _, args := range [][]string{
		{"flac", "-s", "-d", "-c", "--ogg", "--force-raw-format", "--endian=little", "--sign=signed", name},
		{"ffmpeg", "-v", "error", "-i", name, "-f", "s16le", "-"},
	} {
		if _, err := exec.LookPath(args[0]); err != nil {
			t.Log("no", args[0])
			continue
		}
		cmd := exec.Command(args[0], args[1:]...)
		var bad bytes.Buffer
		cmd.Stderr = &bad
		if got, err := cmd.Output(); err != nil || bad.Len() > 0 || !bytes.Equal(got, want) {
			t.Errorf("%s: %v %s", args[0], err, &bad)
		}
	}
}

// chained returns three streams behind each other, and their samples.
func chained(t testing.TB, samples int64) (file []byte, parts []*audio.Buffer) {
	for i, f := range []audio.Format{
		{SampleRate: 1000, Channels: 2, Bits: 16}, {SampleRate: 2000, Channels: 1, Bits: 24}, {SampleRate: 1000, Channels: 2, Bits: 16},
	} {
		src := signalOf("walk", f, int(samples)+1000*i)
		parts = append(parts, src)
		part := oggFile(t, src, Options{Effort: 1 + 4*i})
		for at := 0; at < len(part); { // each stream needs its own number
			part[at+14] = byte(i)
			size := 27 + int(part[at+26])
			for _, s := range part[at+27 : at+size] {
				size += int(s)
			}
			at += size
		}
		ogg.Sign(part)
		file = append(file, part...)
	}
	return file, parts
}

// expect compares buffers with the part of a chain that they should be.
func expect(t *testing.T, parts []*audio.Buffer, b *audio.Buffer, at int64) {
	t.Helper()
	if b.Pos != at {
		t.Fatalf("position %d, want %d", b.Pos, at)
	}
	for _, p := range parts {
		if n := int64(p.Len()); at >= n {
			at -= n
			continue
		}
		if b.Format != p.Format {
			t.Fatal("format", b.Format, "want", p.Format)
		}
		for c := range b.Int {
			if !slices.Equal(b.Int[c], p.Int[c][at:at+int64(b.Len())]) {
				t.Fatal("wrong samples at", b.Pos)
			}
		}
		return
	}
	t.Fatal("too many samples")
}

func TestOggSeek(t *testing.T) {
	file, parts := chained(t, 200000)
	const total = 603000
	for _, seekable := range []bool{true, false} {
		var src io.Reader = bytes.NewReader(file)
		if !seekable {
			src = struct{ io.Reader }{src}
		}
		r, err := NewReader(src)
		if err != nil {
			t.Fatal(err)
		}
		r.VerifyMD5()
		at := int64(0)
		for {
			b, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				t.Fatal(err)
			}
			expect(t, parts, b, at)
			at += int64(b.Len())
		}
		if at != total || r.Format() != parts[0].Format {
			t.Fatal(at, "samples")
		}
		if !seekable {
			break
		}
		if r.Len() != total {
			t.Fatal("length", r.Len())
		}
		rnd := rand.New(rand.NewPCG(8, 9))
		for i := range 200 {
			at := rnd.Int64N(total)
			if i < 6 {
				at = []int64{0, total - 1, 200000, 199999, 401000, 400999}[i]
			}
			if err := r.SeekTo(at); err != nil {
				t.Fatal(err)
			}
			for range 3 {
				b, err := r.Next()
				if err == io.EOF && at == total {
					break
				}
				if err != nil {
					t.Fatal(at, err)
				}
				expect(t, parts, b, at)
				at += int64(b.Len())
			}
		}
		if err := r.SeekTo(total); err != nil {
			t.Fatal(err)
		}
		if _, err := r.Next(); err != io.EOF {
			t.Fatal("behind the end:", err)
		}
	}
}

// A recording of a broadcast has the headers and then starts anywhere.
func TestOggBroadcast(t *testing.T) {
	src := signalOf("walk", audio.Format{SampleRate: 1000, Channels: 2, Bits: 16}, 300000)
	var out bytes.Buffer
	w, err := NewWriter(struct{ io.Writer }{&out}, src.Format, &Options{Ogg: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := errors.Join(w.Write(src), w.Close()); err != nil {
		t.Fatal(err)
	}
	file := out.Bytes()
	pages := ogg.NewReader(bytes.NewReader(file), 0)
	var cut []byte
	first := int64(0)
	for n := 0; ; n++ {
		p, err := pages.Next()
		if err != nil {
			t.Fatal(err)
		}
		if n < 2 {
			cut = append(cut, file[p.Offset:pages.Offset()]...)
		} else if p.Granule > 100000 {
			first = p.Granule
			cut = append(cut, file[pages.Offset():]...)
			break
		}
	}
	r, err := NewReader(bytes.NewReader(cut))
	if err != nil {
		t.Fatal(err)
	}
	total := int64(300000) - first
	if r.Len() != total {
		t.Fatalf("length %d, want %d", r.Len(), total)
	}
	for _, at := range []int64{0, 1, 5000, total / 2, total - 1} {
		if err := r.SeekTo(at); err != nil {
			t.Fatal(err)
		}
		b, err := r.Next()
		if err != nil || b.Pos != at || !slices.Equal(b.Int[0], src.Int[0][first+at:first+at+int64(b.Len())]) {
			t.Fatal("seek to", at, err)
		}
	}
}

// Samples behind damage must have the right position.
func TestOggDamage(t *testing.T) {
	file, parts := chained(t, 100000)
	rnd := rand.New(rand.NewPCG(3, 1))
	rounds := 100
	if testing.Short() {
		rounds = 10
	}
	for range rounds {
		bad := slices.Clone(file)
		for range 1 + rnd.IntN(3) {
			switch at := 3000 + rnd.IntN(len(bad)-3000); rnd.IntN(3) {
			case 0:
				bad[at] ^= 1 << rnd.IntN(8)
			case 1:
				bad = slices.Delete(bad, at, min(at+rnd.IntN(3000), len(bad)))
			case 2:
				bad = slices.Insert(bad, at, bad[1000:1000+rnd.IntN(1500)]...)
			}
		}
		for _, workers := range []int{1, 4} {
			r, err := NewReader(bytes.NewReader(bad))
			if err != nil {
				t.Fatal(err)
			}
			if r.Len() != 303000 {
				continue // a header is gone
			}
			r.workers = workers
			total, faults := 0, 0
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
					faults++
					continue
				}
				expect(t, parts, b, b.Pos)
				total += b.Len()
			}
			if total < 303000 && faults == 0 {
				t.Fatal("no error for lost samples")
			}
			if total < 100000 {
				t.Fatal("only", total, "samples are left")
			}
		}
	}
}

func FuzzOgg(f *testing.F) {
	file, _ := chained(f, 500)
	f.Add(file)
	data, err := os.ReadFile("testdata/reference.oga")
	if err != nil {
		f.Fatal(err)
	}
	f.Add(data)
	f.Fuzz(func(t *testing.T, data []byte) {
		data = slices.Clone(data) // which belongs to the caller
		ogg.Sign(data)
		var logs [2]string
		for i, workers := range []int{1, 3} {
			r, err := NewReader(bytes.NewReader(data))
			if err != nil {
				break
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
				logs[i] += fmt.Sprint(b.Format, b.Pos, b.Int[0][0])
			}
			for _, at := range []int64{300, 900, 5} {
				r.SeekTo(at)
				r.Next()
			}
		}
		if logs[0] != logs[1] {
			t.Fatalf("the result depends on the number of workers:\n%s\n%s", logs[0], logs[1])
		}
		r, err := NewReader(struct{ io.Reader }{bytes.NewReader(data)})
		for err != io.EOF {
			if r == nil {
				return
			}
			_, err = r.Next()
		}
	})
}
