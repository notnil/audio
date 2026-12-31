package flac

import (
	"bytes"
	"io"
	"os"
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
