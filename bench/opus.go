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
		if mode.name == "music" {
			command("opus encode", "opusenc", name, size, fileSize(out), "opusenc", "--quiet", mode.option, "--bitrate", k, path, out)
		} else if err := exec.Command("opusenc", "--quiet", mode.option, "--bitrate", k, path, out).Run(); err != nil {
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
