package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"

	saprobe "github.com/mycophonic/saprobe-alac"

	"github.com/notnil/audio"
	"github.com/notnil/audio/alac"
	"github.com/notnil/audio/pcm"
)

func benchALAC(name, path string, raw int, src *audio.Buffer, encoding pcm.Encoding) {
	for _, effort := range []int{1, 3, 5, 7, 9} {
		measure("alac encode", "audio "+strconv.Itoa(effort), name, raw, func() (int, error) {
			var out bytes.Buffer
			err := alac.Encode(&out, src, &alac.Options{Effort: effort})
			return out.Len(), err
		})
	}
	// All decoders read the packets that FFmpeg makes. saprobe-alac wants them in MP4.
	files := map[string][]byte{}
	caf, mp4 := path+".tmp.caf", path+".tmp.m4a"
	defer os.Remove(caf)
	defer os.Remove(mp4)
	args := []string{"ffmpeg", "-v", "error", "-y", "-i", path, "-c:a", "alac"}
	command("alac encode", "ffmpeg", name, raw, fileSize(caf), append(args, caf)...)
	for _, file := range []string{caf, mp4} {
		if out, err := exec.Command(args[0], append(args[1:], file)...).CombinedOutput(); err != nil {
			log.Fatalf("ffmpeg: %v: %s", err, out)
		}
		data, err := os.ReadFile(file)
		if err != nil {
			log.Fatal(err)
		}
		files[file] = data
	}
	var buf []byte
	measure("alac decode", "audio", name, raw, func() (int, error) {
		r, err := alac.NewReader(readSeeker{bytes.NewReader(files[caf])})
		if err != nil {
			return 0, err
		}
		for {
			b, err := r.Next()
			if err == io.EOF {
				return len(files[caf]), nil
			}
			if err != nil {
				return 0, err
			}
			buf = pcm.Append(buf[:0], b, encoding)
		}
	})
	measure("alac decode", "mycophonic", name, raw, func() (int, error) {
		d, err := saprobe.NewDecoder(readSeeker{bytes.NewReader(files[mp4])})
		if err != nil {
			return 0, err
		}
		_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
		return len(files[mp4]), err
	})
	command("alac decode", "ffmpeg", name, raw, func() int { return len(files[caf]) }, "ffmpeg", "-v", "error", "-y", "-i", caf, "-f", "null", "-")
}
