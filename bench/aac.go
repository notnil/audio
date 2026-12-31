package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"strconv"
	"strings"

	tphakalaaac "github.com/tphakala/go-aac/pcm"

	"github.com/notnil/audio"
	"github.com/notnil/audio/aac"
	"github.com/notnil/audio/pcm"
	"github.com/notnil/audio/wav"
)

// encodeAAC writes an ADTS file with one of the encoders in Go.
func encodeAAC(impl string, w io.Writer, src *audio.Buffer, raw []byte, rate int) error {
	if impl == "audio" {
		return aac.Encode(w, src, &aac.Options{Bitrate: rate})
	}
	return tphakalaaac.EncodeInterleaved(w, tphakalaaac.Config{SampleRate: src.SampleRate, Channels: src.Channels, BitDepth: 16, Bitrate: rate}, raw)
}

// encodeFile is for quality.py.
func encodeFile(impl, in, out string, rate int) error {
	f, err := os.Open(in)
	if err != nil {
		return err
	}
	src, err := wav.Decode(f)
	if err != nil {
		return err
	}
	var b bytes.Buffer
	raw := pcm.Append(nil, src, pcm.S16LE)
	if strings.HasSuffix(out, ".opus") {
		err = makeOpus(impl, &b, src, raw, rate, false)
	} else if strings.HasSuffix(out, ".vorbis") {
		err = encodeVorbis(impl, &b, src, rate)
	} else if strings.HasSuffix(out, ".mp3") {
		err = encodeMP3(strings.TrimSuffix(impl, " constant"), &b, src, rate, strings.HasSuffix(impl, " constant"))
	} else {
		err = encodeAAC(impl, &b, src, raw, rate)
	}
	if err != nil {
		return err
	}
	return os.WriteFile(out, b.Bytes(), 0o644)
}

func benchAAC(name, path string, src *audio.Buffer) {
	if src.SampleRate > 48000 || src.Channels > 2 {
		return // go-aac takes no others
	}
	raw := pcm.Append(nil, src, pcm.S16LE)
	const rate = 64000
	bitrate := rate * src.Channels
	for _, impl := range []string{"audio", "tphakala"} {
		measure("aac encode", impl, name, len(raw), func() (int, error) {
			var out bytes.Buffer
			err := encodeAAC(impl, &out, src, raw, bitrate)
			return out.Len(), err
		})
	}
	out := path + ".tmp.aac"
	defer os.Remove(out)
	k := strconv.Itoa(bitrate/1000) + "k"
	command("aac encode", "ffmpeg", name, len(raw), fileSize(out), "ffmpeg", "-v", "error", "-y", "-threads", "1", "-i", path, "-b:a", k, out)
	command("aac encode", "faac", name, len(raw), fileSize(out), "faac", "-b", strconv.Itoa(bitrate/1000), "-o", out, path)
	command("aac encode", "fdkaac", name, len(raw), fileSize(out), "fdkaac", "-S", "-f", "2", "-b", k, "-o", out, path)

	// All decoders read what the FDK encoder makes.
	file, err := os.ReadFile(out)
	if os.IsNotExist(err) {
		return // with -run
	}
	if err != nil {
		log.Fatal(err)
	}
	var buf []byte
	measure("aac decode", "audio", name, len(raw), func() (int, error) {
		r, err := aac.NewReader(readSeeker{bytes.NewReader(file)})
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
	measure("aac decode", "tphakala", name, len(raw), func() (int, error) {
		d, err := tphakalaaac.NewDecoder(readSeeker{bytes.NewReader(file)})
		if err != nil {
			return 0, err
		}
		_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
		return len(file), err
	})
	size := func() int { return len(file) }
	command("aac decode", "ffmpeg", name, len(raw), size, "ffmpeg", "-v", "error", "-threads", "1", "-i", out, "-f", "s16le", "-y", "/dev/null")
	command("aac decode", "faad", name, len(raw), size, "faad", "-q", "-o", "/dev/null", out)
}
