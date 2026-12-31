package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"

	gen2brainaac "github.com/gen2brain/aac"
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
	decodeAAC("aac decode", name, out, len(raw), file)

	// Distributions often leave these profiles out of the library.
	for _, p := range []struct{ kind, number string }{{"aac decode HE", "5"}, {"aac decode HE v2", "29"}} {
		if p.number == "29" && src.Channels != 2 {
			continue
		}
		k := strconv.Itoa(24*src.Channels) + "k"
		if p.number == "29" {
			k = "32k"
		}
		if err := exec.Command("fdkaac", "-S", "-f", "2", "-p", p.number, "-b", k, "-o", out, path).Run(); err != nil {
			log.Printf("%s: fdkaac has no profile %s: %v", name, p.number, err)
			continue
		}
		file, err := os.ReadFile(out)
		if err != nil {
			log.Fatal(err)
		}
		decodeAAC(p.kind, name, out, len(raw), file)
	}
}

// decodeAAC compares the decoders with an ADTS file.
func decodeAAC(kind, name, path string, raw int, file []byte) {
	var buf []byte
	measure(kind, "audio", name, raw, func() (int, error) {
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
			if kind == "aac decode" { // floats are enough for the others, as from gen2brain
				buf = pcm.Append(buf[:0], b, pcm.S16LE)
			}
		}
	})
	floats := make([]float32, 8192)
	measure(kind, "gen2brain", name, raw, func() (int, error) {
		r, err := gen2brainaac.NewReader(bytes.NewReader(file))
		if err != nil {
			return 0, err
		}
		for {
			_, err := r.Read(floats)
			if err == io.EOF {
				return len(file), nil
			}
			if err != nil {
				return 0, err
			}
		}
	})
	if kind == "aac decode" { // it has no HE-AAC
		measure(kind, "tphakala", name, raw, func() (int, error) {
			d, err := tphakalaaac.NewDecoder(readSeeker{bytes.NewReader(file)})
			if err != nil {
				return 0, err
			}
			_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
			return len(file), err
		})
	}
	size := func() int { return len(file) }
	command(kind, "ffmpeg", name, raw, size, "ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-f", "s16le", "-y", "/dev/null")
	command(kind, "faad", name, raw, size, "faad", "-q", "-o", "/dev/null", path)
}
