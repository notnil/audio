package main

import (
	"bytes"
	"io"
	"log"
	"os"
	"os/exec"
	"strconv"

	mewkiz "github.com/mewkiz/flac"
	tphakala "github.com/tphakala/go-flac/pcm"

	"github.com/notnil/audio"
	"github.com/notnil/audio/flac"
	"github.com/notnil/audio/pcm"
	"github.com/notnil/audio/wav"
)

// readSeeker hides the methods of a reader that make some packages faster than
// they are on files.
type readSeeker struct{ io.ReadSeeker }

func benchFLAC(name, path string, data []byte) {
	r, err := wav.NewReader(bytes.NewReader(data))
	if err != nil {
		log.Fatal(err)
	}
	encoding := r.Encoding()
	src, err := audio.ReadAll(r)
	if err != nil {
		log.Fatal(err)
	}
	raw := pcm.Append(nil, src, encoding)
	benchWAV(name, data, raw, src)

	// All decoders read what the reference encoder makes.
	tmp, err := os.CreateTemp("", "bench*.flac")
	if err != nil {
		log.Fatal(err)
	}
	tmp.Close()
	defer os.Remove(tmp.Name())
	if out, err := exec.Command("flac", "-s", "-f", "-5", "-o", tmp.Name(), path).CombinedOutput(); err != nil {
		log.Fatalf("flac: %v: %s", err, out)
	}
	file, err := os.ReadFile(tmp.Name())
	if err != nil {
		log.Fatal(err)
	}

	decode := func(check bool) func() (int, error) {
		var buf []byte
		return func() (int, error) {
			r, err := flac.NewReader(readSeeker{bytes.NewReader(file)})
			if err != nil {
				return 0, err
			}
			if check {
				r.VerifyMD5()
			}
			for {
				b, err := r.Next()
				if err == io.EOF {
					return len(file), nil
				}
				if err != nil {
					return 0, err
				}
				buf = pcm.Append(buf[:0], b, encoding)
			}
		}
	}
	measure("flac decode", "audio", name, len(raw), decode(false))
	measure("flac decode with MD5", "audio", name, len(raw), decode(true))
	for _, check := range []bool{false, true} {
		kind := "flac decode"
		var opts []tphakala.DecoderOption
		if check {
			kind += " with MD5"
		} else {
			opts = append(opts, tphakala.SkipMD5Verification())
		}
		measure(kind, "tphakala", name, len(raw), func() (int, error) {
			d, err := tphakala.NewDecoder(readSeeker{bytes.NewReader(file)}, opts...)
			if err != nil {
				return 0, err
			}
			_, err = io.Copy(io.Discard, struct{ io.Reader }{d})
			return len(file), err
		})
	}
	measure("flac decode", "mewkiz", name, len(raw), func() (int, error) {
		s, err := mewkiz.New(bytes.NewReader(file))
		if err != nil {
			return 0, err
		}
		for {
			if _, err := s.ParseNext(); err == io.EOF {
				return len(file), nil
			} else if err != nil {
				return 0, err
			}
		}
	})
	command("flac decode with MD5", "flac", name, len(raw), func() int { return len(file) }, "flac", "-s", "-d", "-f", "-o", "/dev/null", tmp.Name())

	benchFLACEncode(name, path, raw, src)
	benchALAC(name, path, len(raw), src, encoding)
	benchAAC(name, path, src)
	benchOpus(name, path, src)
	benchMP3(name, path, src)
	benchVorbis(name, path, src)
}

// command measures a program. It may only use the first CPU if the others here do.
func command(kind, impl, name string, raw int, size func() int, args ...string) {
	if *cpus == 1 {
		args = append([]string{"taskset", "-c", "0"}, args...)
	}
	measure(kind, impl, name, raw, func() (int, error) {
		err := exec.Command(args[0], args[1:]...).Run()
		return size(), err
	})
}

func fileSize(name string) func() int {
	return func() int {
		s, err := os.Stat(name)
		if err != nil {
			return 0
		}
		return int(s.Size())
	}
}

func benchFLACEncode(name, path string, raw []byte, src *audio.Buffer) {
	for _, effort := range []int{1, 3, 5, 7, 9} {
		measure("flac encode", "audio "+strconv.Itoa(effort), name, len(raw), func() (int, error) {
			var out bytes.Buffer
			err := flac.Encode(&out, src, &flac.Options{Effort: effort})
			return out.Len(), err
		})
	}
	for _, level := range []int{0, 3, 5, 8} {
		measure("flac encode", "tphakala -"+strconv.Itoa(level), name, len(raw), func() (int, error) {
			var out bytes.Buffer
			err := tphakala.EncodeInterleaved(&out, tphakala.Config{SampleRate: src.SampleRate, Channels: src.Channels, BitDepth: src.Bits, CompressionLevel: level}, raw)
			return out.Len(), err
		})
		out := path + ".tmp"
		command("flac encode", "flac -"+strconv.Itoa(level), name, len(raw), fileSize(out), "flac", "-s", "-f", "-"+strconv.Itoa(level), "-o", out, path)
		os.Remove(out)
	}
}
