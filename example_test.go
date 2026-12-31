package audio_test

import (
	"bytes"
	"fmt"
	"io"
	"log"
	"math"
	"testing"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
	"github.com/notnil/audio/pcm"
	"github.com/notnil/audio/resample"
	"github.com/notnil/audio/wav"
)

// tone returns a second of a tone.
func tone() *audio.Buffer {
	b := audio.NewBuffer(audio.Format{SampleRate: 48000, Channels: 2, Bits: 24}, 48000)
	for i := range b.Int[0] {
		v := int32(1 << 22 * math.Sin(2*math.Pi*440*float64(i)/48000))
		b.Int[0][i], b.Int[1][i] = v, v
	}
	return b
}

// Open reads any file whose package is imported.
func Example() {
	var file bytes.Buffer
	if err := flac.Encode(&file, tone(), nil); err != nil {
		log.Fatal(err)
	}

	r, err := audio.Open(&file)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(r.Format().SampleRate, "Hz,", r.Format().Channels, "channels,", r.Len(), "samples")
	var play []byte
	for {
		b, err := r.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			log.Fatal(err)
		}
		play = pcm.Append(play, b, pcm.S16LE) // what sound devices take
	}
	fmt.Println(len(play), "bytes")
	// Output:
	// 48000 Hz, 2 channels, 48000 samples
	// 192000 bytes
}

// A file at another sample rate, in another format.
func Example_convert() {
	var in, out bytes.Buffer
	if err := wav.Encode(&in, tone(), nil); err != nil {
		log.Fatal(err)
	}

	src, err := audio.Open(&in)
	if err != nil {
		log.Fatal(err)
	}
	r, err := resample.NewReader(src, 44100, nil)
	if err != nil {
		log.Fatal(err)
	}
	w, err := flac.NewWriter(&out, r.Format(), &flac.Options{Effort: 7})
	if err != nil {
		log.Fatal(err)
	}
	if err := audio.Copy(w, r); err != nil {
		log.Fatal(err)
	}
	if err := w.Close(); err != nil {
		log.Fatal(err)
	}

	b, err := flac.Decode(&out)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(b.SampleRate, "Hz,", b.Bits, "bits,", b.Len(), "samples")
	// Output: 44100 Hz, 24 bits, 44100 samples
}

func TestOpen(t *testing.T) {
	src := tone()
	var file bytes.Buffer
	if err := flac.Encode(&file, src, nil); err != nil {
		t.Fatal(err)
	}
	for _, r := range []io.Reader{bytes.NewReader(file.Bytes()), io.MultiReader(bytes.NewReader(file.Bytes()))} {
		d, err := audio.Open(r)
		if err != nil {
			t.Fatal(err)
		}
		_, seekable := r.(io.Seeker)
		if err := d.SeekTo(47000); seekable != (err == nil) {
			t.Fatal("seek:", err)
		}
		b, err := audio.ReadAll(d)
		if err != nil || seekable && (b.Pos != 47000 || b.Len() != 1000) || !seekable && b.Len() != 48000 {
			t.Fatal(err, b.Pos, b.Len())
		}
	}
	if _, err := audio.Open(bytes.NewReader([]byte("something else"))); err == nil {
		t.Error("an unknown format was opened")
	}
}
