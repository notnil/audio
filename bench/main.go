// Command bench compares the codecs of this module with others in Go and C.
//
//	bench [-cpu N] [-time D] DIR
//
// DIR holds WAV files. It prints a line of JSON for each measurement, and
// report.py makes tables of them.
package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"time"
)

// result is one measurement.
type result struct {
	Kind   string // such as "flac decode"
	Name   string // of the implementation
	File   string
	CPUs   int
	Raw    int     // bytes of samples
	Size   int     // bytes of compressed data
	Speed  float64 // bytes of samples per second
	Allocs uint64  // for each run
	Bytes  uint64  // allocated in each run

	Quality float64 `json:",omitempty"` // the error in dB
}

var (
	cpus     = flag.Int("cpu", 1, "number of CPUs")
	duration = flag.Duration("time", 300*time.Millisecond, "how long to run each test")
	encoder  = flag.String("encode", "", "only encode a WAV file to an AAC file, with audio or tphakala")
	rate     = flag.Int("rate", 128000, "bits per second for -encode")
	only     = flag.String("run", "", "regular expression for the kind, name and file")
)

// measure runs fn several times and reports the fastest run.
func measure(kind, name, file string, raw int, fn func() (size int, err error)) {
	r := result{Kind: kind, Name: name, File: file, CPUs: *cpus, Raw: raw}
	if ok, err := regexp.MatchString(*only, kind+"/"+name+"/"+file); err != nil {
		log.Fatal(err)
	} else if !ok {
		return
	}
	var before, after runtime.MemStats
	best := time.Duration(1 << 62)
	runtime.GC()
	runs := 0
	for start := time.Now(); runs < 3 || time.Since(start) < *duration; runs++ {
		if runs == 1 {
			runtime.ReadMemStats(&before) // leave out what is only made once
		}
		t := time.Now()
		size, err := fn()
		if err != nil {
			log.Printf("%s, %s, %s: %v", kind, name, file, err)
			return
		}
		best = min(best, time.Since(t))
		r.Size = size
	}
	runtime.ReadMemStats(&after)
	r.Allocs = (after.Mallocs - before.Mallocs) / uint64(runs-1)
	r.Bytes = (after.TotalAlloc - before.TotalAlloc) / uint64(runs-1)
	r.Speed = float64(raw) / best.Seconds()
	emit(r)
}

func emit(r result) {
	line, _ := json.Marshal(r)
	fmt.Println(string(line))
}

func fatal(v ...any) { log.Fatal(v...) }

func main() {
	log.SetFlags(0)
	flag.Parse()
	runtime.GOMAXPROCS(*cpus)
	if *encoder != "" {
		if err := encodeFile(*encoder, flag.Arg(0), flag.Arg(1), *rate); err != nil {
			log.Fatal(err)
		}
		return
	}
	files, err := filepath.Glob(filepath.Join(flag.Arg(0), "*.wav"))
	if err != nil || len(files) == 0 {
		log.Fatal("no WAV files: ", err)
	}
	if ok, _ := regexp.MatchString(*only, "resample"); ok {
		dir, err := os.MkdirTemp("", "bench")
		if err != nil {
			log.Fatal(err)
		}
		benchResample(dir)
		os.RemoveAll(dir)
	}
	for _, path := range files {
		data, err := os.ReadFile(path)
		if err != nil {
			log.Fatal(err)
		}
		name := strings.TrimSuffix(filepath.Base(path), ".wav")
		benchFLAC(name, path, bytes.Clone(data))
	}
}
