package main

import (
	"fmt"
	"math"
	"os/exec"
	"path/filepath"
	"strconv"

	rival "github.com/tphakala/go-audio-resampler"

	"github.com/notnil/audio"
	"github.com/notnil/audio/resample"
	"github.com/notnil/audio/wav"

	"os"
)

// The input of the resamplers: ten seconds of two channels, the first of which
// has tones and the second noise.
func resampleInput(rate int) *audio.Buffer {
	b := audio.NewBuffer(audio.Format{SampleRate: rate, Channels: 2}, 10*rate)
	seed := uint32(1)
	for i := range b.Float[0] {
		t := 2 * math.Pi * float64(i) / float64(rate)
		b.Float[0][i] = float32(tones(t, 1))
		seed = seed*1664525 + 1013904223
		b.Float[1][i] = float32(int32(seed)) / (1 << 32)
	}
	return b
}

// tones are below 3.4 kHz so that all rates have them.
func tones(t, scale float64) float64 {
	return scale * 0.3 * (math.Sin(997*t) + math.Sin(3343*t) + math.Sin(61*t))
}

// distance returns the power of the difference from the right tones in dB,
// relative to them.
func distance(s []float32, rate int) float64 {
	var sum, all float64
	for i := len(s) / 4; i < len(s)*3/4; i++ {
		want := tones(2*math.Pi*float64(i)/float64(rate), 1)
		d := float64(s[i]) - want
		sum += d * d
		all += want * want
	}
	return 10 * math.Log10(sum/all)
}

func benchResample(dir string) {
	for _, rates := range [][2]int{{44100, 48000}, {48000, 44100}, {48000, 16000}, {96000, 44100}} {
		from, to := rates[0], rates[1]
		src := resampleInput(from)
		raw := 8 * src.Len()
		name := fmt.Sprintf("%d to %d Hz", from, to)
		var got []float32
		for _, q := range []struct {
			name string
			q    resample.Quality
		}{{"Fast", resample.Fast}, {"High", resample.High}, {"Best", resample.Best}} {
			measure("resample", "audio "+q.name, name, raw, func() (int, error) {
				b, err := resample.Buffer(src, to, &resample.Options{Quality: q.q})
				if err == nil {
					got = b.Float[0]
				}
				return 0, err
			})
			report(name, "audio "+q.name, got, to)
		}
		for _, q := range []struct {
			name string
			q    rival.QualityPreset
		}{{"Low", rival.QualityLow}, {"High", rival.QualityHigh}, {"VeryHigh", rival.QualityVeryHigh}} {
			measure("resample", "tphakala "+q.name, name, raw, func() (int, error) {
				for c := range src.Float {
					out, err := rival.ResampleMonoFloat32(src.Float[c], float64(from), float64(to), q.q)
					if err != nil {
						return 0, err
					}
					if c == 0 {
						got = out
					}
				}
				return 0, nil
			})
			report(name, "tphakala "+q.name, got, to)
		}

		// SoX also has to read and write files.
		in, out := filepath.Join(dir, "in.tmp.wav"), filepath.Join(dir, "out.tmp.wav")
		f, err := os.Create(in)
		if err != nil {
			fatal(err)
		}
		if err := wav.Encode(f, src, nil); err != nil {
			fatal(err)
		}
		f.Close()
		for _, q := range []struct{ name, flag string }{{"-l", "-l"}, {"-h", "-h"}, {"-v", "-v"}} {
			measure("resample", "sox "+q.name, name, raw, func() (int, error) {
				args := []string{"sox", "-D", in, "-e", "floating-point", "-b", "32", out, "rate", q.flag, strconv.Itoa(to)}
				if *cpus == 1 {
					args = append([]string{"taskset", "-c", "0"}, args...)
				}
				return 0, exec.Command(args[0], args[1:]...).Run()
			})
			if data, err := os.Open(out); err == nil {
				if b, err := wav.Decode(data); err == nil {
					report(name, "sox "+q.name, b.Float[0], to)
				}
				data.Close()
			}
		}
		os.Remove(in)
		os.Remove(out)
	}
}

// report prints how exact a result is, on the line behind its measurement.
func report(file, name string, s []float32, rate int) {
	if len(s) > 0 {
		emit(result{Kind: "resample quality", Name: name, File: file, Quality: distance(s, rate)})
	}
}
