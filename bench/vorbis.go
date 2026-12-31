package main

import (
	"bytes"
	"fmt"
	"io"
	"log"
	"os"
	"strconv"

	gen2brain "github.com/gen2brain/vorbis"
	"github.com/jfreymuth/oggvorbis"

	"github.com/notnil/audio"
	"github.com/notnil/audio/vorbis"
)

// encodeVorbis writes a file with one of the encoders in Go.
func encodeVorbis(impl string, w io.Writer, src *audio.Buffer, rate int) error {
	if impl == "audio" {
		return vorbis.Encode(w, src, &vorbis.Options{Bitrate: rate})
	}
	// Qualities are what people use, as the bitrates of this encoder are for
	// those who need them to stay within limits.
	qualities := map[int]float32{64000: 0, 80000: 1, 96000: 2, 112000: 3, 128000: 4, 160000: 5, 192000: 6}
	q, ok := qualities[rate*2/src.Channels]
	if !ok {
		return fmt.Errorf("no quality for %d bit/s", rate)
	}
	e, err := gen2brain.NewWriter(w, gen2brain.Options{SampleRate: src.SampleRate, Channels: src.Channels, Quality: q})
	if err != nil {
		return err
	}
	if _, err := e.Write(interleave(src)); err != nil {
		return err
	}
	return e.Close()
}

// interleave returns the samples of all channels in turns.
func interleave(src *audio.Buffer) []float32 {
	var f audio.Buffer
	audio.Convert(&f, src, 0)
	out := make([]float32, f.Len()*f.Channels)
	for c, s := range f.Float {
		for i, v := range s {
			out[i*f.Channels+c] = v
		}
	}
	return out
}

func benchVorbis(name, path string, src *audio.Buffer) {
	if src.SampleRate > 48000 {
		return
	}
	size := src.Len() * src.Channels * 2
	rate := 64000 * src.Channels
	k := strconv.Itoa(rate / 1000)
	for _, impl := range []string{"audio", "gen2brain"} {
		if impl != "audio" && src.Channels > 2 {
			continue // no quality is close to this rate
		}
		measure("vorbis encode", impl, name, size, func() (int, error) {
			var out bytes.Buffer
			err := encodeVorbis(impl, &out, src, rate)
			return out.Len(), err
		})
	}
	out := path + ".tmp.ogg"
	defer os.Remove(out)
	command("vorbis encode", "oggenc", name, size, fileSize(out), "oggenc", "-Q", "-b", k, "-o", out, path)

	// All decoders read what oggenc makes, and return floats.
	file, err := os.ReadFile(out)
	if os.IsNotExist(err) {
		return // with -run
	}
	if err != nil {
		log.Fatal(err)
	}
	measure("vorbis decode", "audio", name, size, func() (int, error) {
		r, err := vorbis.NewReader(readSeeker{bytes.NewReader(file)})
		if err != nil {
			return 0, err
		}
		for {
			if _, err := r.Next(); err == io.EOF {
				return len(file), nil
			} else if err != nil {
				return 0, err
			}
		}
	})
	buf := make([]float32, 8192*src.Channels)
	drain := func(r interface{ Read([]float32) (int, error) }, err error) (int, error) {
		for err == nil {
			_, err = r.Read(buf)
		}
		if err == io.EOF {
			err = nil
		}
		return len(file), err
	}
	measure("vorbis decode", "gen2brain", name, size, func() (int, error) {
		return drain(gen2brain.NewReader(readSeeker{bytes.NewReader(file)}))
	})
	measure("vorbis decode", "jfreymuth", name, size, func() (int, error) {
		return drain(oggvorbis.NewReader(readSeeker{bytes.NewReader(file)}))
	})
	bytesOf := func() int { return len(file) }
	command("vorbis decode", "ffmpeg", name, size, bytesOf, "ffmpeg", "-v", "error", "-threads", "1", "-i", out, "-f", "s16le", "-y", "/dev/null")
	command("vorbis decode", "oggdec", name, size, bytesOf, "oggdec", "-Q", "-o", "/dev/null", out)
}
