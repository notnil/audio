package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"strconv"

	hajimehoshi "github.com/hajimehoshi/go-mp3"
	tphakalamp3 "github.com/tphakala/go-mp3/pcm"

	"github.com/notnil/audio"
	"github.com/notnil/audio/mp3"
	"github.com/notnil/audio/pcm"
)

// encodeMP3 writes a file with one of the encoders in Go.
func encodeMP3(impl string, w io.Writer, src *audio.Buffer, rate int, constant bool) error {
	if impl == "audio" {
		return mp3.Encode(w, src, &mp3.Options{Bitrate: rate, Constant: constant})
	}
	return tphakalamp3.EncodeInterleaved(w, tphakalamp3.Config{SampleRate: src.SampleRate, Channels: src.Channels, Bitrate: rate}, pcm.Append(nil, src, pcm.S16LE))
}

func benchMP3(name, path string, src *audio.Buffer) {
	if src.SampleRate > 48000 || src.Channels > 2 {
		return
	}
	size := src.Len() * src.Channels * 2
	rate := 64000 * src.Channels
	k := strconv.Itoa(rate / 1000)
	for _, impl := range []string{"audio", "tphakala"} {
		measure("mp3 encode", impl, name, size, func() (int, error) {
			var out bytes.Buffer
			err := encodeMP3(impl, &out, src, rate, false)
			return out.Len(), err
		})
	}
	out := path + ".tmp.mp3"
	defer os.Remove(out)
	command("mp3 encode", "ffmpeg", name, size, fileSize(out), "ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", path, "-b:a", k+"k", out)
	command("mp3 encode", "lame", name, size, fileSize(out), "lame", "--quiet", "-b", k, path, out)

	// All decoders read what LAME makes.
	file, err := os.ReadFile(out)
	if os.IsNotExist(err) {
		return // with -run
	}
	if err != nil {
		log.Fatal(err)
	}
	var buf []byte
	measure("mp3 decode", "audio", name, size, func() (int, error) {
		r, err := mp3.NewReader(readSeeker{bytes.NewReader(file)})
		if err != nil {
			return 0, err
		}
		for {
			b, err := r.Next()
			if err == io.EOF {
				return len(file), nil
			}
			if err != nil {
				return 0, err
			}
			buf = pcm.Append(buf[:0], b, pcm.S16LE)
		}
	})
	measure("mp3 decode", "tphakala", name, size, func() (int, error) {
		d, err := tphakalamp3.NewDecoder(readSeeker{bytes.NewReader(file)})
		if err != nil {
			return 0, err
		}
		_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
		return len(file), err
	})
	measure("mp3 decode", "hajimehoshi", name, size, func() (int, error) {
		d, err := hajimehoshi.NewDecoder(readSeeker{bytes.NewReader(file)})
		if err != nil {
			return 0, err
		}
		_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
		return len(file), err
	})
	bytesOf := func() int { return len(file) }
	command("mp3 decode", "ffmpeg", name, size, bytesOf, "ffmpeg", "-v", "error", "-threads", "1", "-i", out, "-f", "s16le", "-y", "/dev/null")
	command("mp3 decode", "mpg123", name, size, bytesOf, "mpg123", "-q", "-t", out)
}
