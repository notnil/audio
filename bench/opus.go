package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"

	"github.com/pion/opus"
	"github.com/tphakala/go-opus/oggopus"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/ogg"
	notnilopus "github.com/notnil/audio/opus"
	"github.com/notnil/audio/pcm"
	"github.com/notnil/audio/resample"
	"github.com/notnil/audio/wav"
)

func benchOpus(name, path string, src *audio.Buffer) {
	if src.Channels > 2 {
		return
	}
	size := len(pcm.Append(nil, src, pcm.S16LE))
	for _, mode := range []struct {
		name, option string
		rate         int
	}{{"music", "--music", 64000}, {"speech", "--speech", 12000}} {
		out := path + ".tmp.opus"
		defer os.Remove(out)
		rate := mode.rate * src.Channels
		k := strconv.Itoa(rate / 1000)
		if mode.name == "music" || src.Channels == 1 { // the others have no speech
			encodeOpus(name, path, src, mode.name, mode.option, rate)
		}
		if err := exec.Command("opusenc", "--quiet", mode.option, "--bitrate", k, path, out).Run(); err != nil {
			log.Fatal(err)
		}
		file, err := os.ReadFile(out)
		if os.IsNotExist(err) {
			return // with -run
		}
		if err != nil {
			log.Fatal(err)
		}
		kind := "opus decode " + mode.name
		var buf []byte
		measure(kind, "audio", name, size, func() (int, error) {
			r, err := notnilopus.NewReader(readSeeker{bytes.NewReader(file)})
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
		measure(kind, "tphakala", name, size, func() (int, error) {
			_, _, err := oggopus.DecodeInterleaved(bytes.NewReader(file))
			return len(file), err
		})
		measure(kind, "pion", name, size, func() (int, error) { return len(file), decodePion(file, src.Channels) })
		length := func() int { return len(file) }
		command(kind, "opusdec", name, size, length, "opusdec", "--quiet", "--no-dither", "--rate", "48000", out, "/dev/null")
		command(kind, "ffmpeg", name, size, length, "ffmpeg", "-v", "error", "-threads", "1", "-i", out, "-f", "s16le", "-y", "/dev/null")
	}
}

// makeOpus writes an Ogg file with one of the encoders in Go.
func makeOpus(impl string, w io.Writer, src *audio.Buffer, raw []byte, rate int, speech bool) error {
	if impl == "audio" {
		return notnilopus.Encode(w, src, &notnilopus.Options{Bitrate: rate, Speech: speech})
	}
	return oggopus.EncodeInterleaved(w, oggopus.Config{SampleRate: src.SampleRate, Channels: src.Channels, Bitrate: rate}, raw)
}

// encodeOpus measures encoders with samples at 48 kHz, since go-opus takes no 44.1 kHz.
func encodeOpus(name, path string, src *audio.Buffer, mode, option string, rate int) {
	r, err := resample.New(src.Format, notnilopus.Rate, nil)
	if err != nil {
		log.Fatal(err)
	}
	var b, end, x audio.Buffer
	if err := r.Convert(&b, src); err != nil {
		log.Fatal(err)
	}
	r.Flush(&end)
	b.Append(&end)
	audio.Convert(&x, &b, 16)
	raw := pcm.Append(nil, &x, pcm.S16LE)
	kind := "opus encode " + mode
	for _, impl := range []string{"audio", "tphakala"} {
		if impl == "tphakala" && mode == "speech" {
			continue // it has only the codec for music
		}
		measure(kind, impl, name, len(raw), func() (int, error) {
			var out bytes.Buffer
			err := makeOpus(impl, &out, &x, raw, rate, mode == "speech")
			return out.Len(), err
		})
	}
	in, out := path+".tmp48.wav", path+".tmp48.opus"
	defer os.Remove(in)
	defer os.Remove(out)
	f, err := os.Create(in)
	if err != nil {
		log.Fatal(err)
	}
	if err := wav.Encode(f, &x, nil); err != nil {
		log.Fatal(err)
	}
	f.Close()
	k := strconv.Itoa(rate / 1000)
	command(kind, "opusenc", name, len(raw), fileSize(out), "opusenc", "--quiet", option, "--bitrate", k, in, out)
}

// decodePion takes the pages apart with our own package, as that of pion does not join
// packets that go on on the next page.
func decodePion(file []byte, channels int) error {
	d, err := opus.NewDecoderWithOutput(48000, channels)
	if err != nil {
		return err
	}
	out := make([]int16, 5760*channels)
	r := ogg.NewReader(bytes.NewReader(file), 0)
	var join ogg.Packets
	var failed error
	for n := 0; ; {
		p, err := r.Next()
		if err == io.EOF {
			return failed
		}
		if err != nil {
			return err
		}
		join.Add(p, func(b []byte) {
			if n++; n > 2 {
				if _, err := d.DecodeToInt16(b, out); err != nil {
					failed = err
				}
			}
		})
	}
}
