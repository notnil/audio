package pack

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestRoundTrip(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	for channels := 1; channels <= 8; channels++ {
		for size := 1; size <= 4; size++ {
			for _, shift := range []int{0, 1, 4, 7} {
				for _, n := range []int{0, 1, 7, 8, 9, 16, 17, 100} {
					bits := 8*size - shift
					src, got := make([][]int32, channels), make([][]int32, channels)
					want := make([]byte, 0, n*channels*size)
					for c := range src {
						src[c], got[c] = make([]int32, n), make([]int32, n)
						for i := range src[c] {
							src[c][i] = int32(rnd.Uint32()) >> (32 - bits)
						}
					}
					for i := range n {
						for c := range src {
							v := src[c][i] << shift
							for b := range size {
								want = append(want, byte(v>>(8*b)))
							}
						}
					}
					name := fmt.Sprintf("%d channels, %d bytes, shift %d, %d samples", channels, size, shift, n)
					data := make([]byte, len(want))
					Bytes(data, src, size, shift)
					if !slices.Equal(data, want) {
						t.Fatalf("%s: wrong bytes", name)
					}
					Samples(got, data, size, shift)
					for c := range src {
						if !slices.Equal(src[c], got[c]) {
							t.Fatalf("%s: channel %d differs", name, c)
						}
					}
				}
			}
		}
	}
}
