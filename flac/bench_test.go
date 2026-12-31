package flac

import (
	"bytes"
	"io"
	"os"
	"strconv"
	"testing"
)

// The benchmarks read the file in FLAC_FILE.
func benchFile(b *testing.B) []byte {
	name := os.Getenv("FLAC_FILE")
	if name == "" {
		b.Skip("FLAC_FILE is not set")
	}
	data, err := os.ReadFile(name)
	if err != nil {
		b.Fatal(err)
	}
	return data
}

func BenchmarkDecode(b *testing.B) {
	data := benchFile(b)
	b.ReportAllocs()
	for b.Loop() {
		r, err := NewReader(bytes.NewReader(data))
		if err != nil {
			b.Fatal(err)
		}
		n := 0
		for {
			s, err := r.Next()
			if err == io.EOF {
				break
			}
			if err != nil {
				b.Fatal(err)
			}
			n += s.Len() * s.Channels * ((s.Bits + 7) / 8)
		}
		b.SetBytes(int64(n))
	}
}

func BenchmarkEncode(b *testing.B) {
	src, err := Decode(bytes.NewReader(benchFile(b)))
	if err != nil {
		b.Fatal(err)
	}
	for effort := 1; effort <= 9; effort++ {
		b.Run(strconv.Itoa(effort), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(src.Len() * src.Channels * ((src.Bits + 7) / 8)))
			for b.Loop() {
				w, err := NewWriter(io.Discard, src.Format, &Options{Effort: effort})
				if err != nil {
					b.Fatal(err)
				}
				if err := w.Write(src); err != nil {
					b.Fatal(err)
				}
				if err := w.Close(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
