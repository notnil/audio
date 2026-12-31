package dct

import (
	"fmt"
	"hash/crc32"
	"math"
	"testing"
)

func input(n int) []float32 {
	x := make([]float32, n)
	seed := uint32(1)
	for i := range x {
		seed = seed*1664525 + 1013904223
		x[i] = float32(int32(seed)) / (1 << 31)
	}
	return x
}

func TestTransform(t *testing.T) {
	for _, n := range []int{2, 4, 10, 16, 32, 64, 120, 128, 240, 256, 480, 512, 960, 1024, 1920, 2048, 4096} {
		x, y, tmp := input(n), make([]float32, n), make([]float32, 2*n)
		New(n).Transform(y, x, tmp)
		var sum, all float64
		for k := range y {
			var want float64
			for i, v := range x {
				want += float64(v) * math.Cos(math.Pi/float64(n)*float64((2*i+1)*(2*k+1)%(8*n))/4)
			}
			d := float64(y[k]) - want
			sum += d * d
			all += want * want
		}
		if db := 10 * math.Log10(sum/all); db > -130 {
			t.Errorf("size %d: error at %.0f dB", n, db)
		}
	}
}

// TestSame checks that vectors change nothing.
func TestSame(t *testing.T) {
	sum := crc32.NewIEEE()
	for _, n := range []int{64, 120, 128, 240, 480, 960, 1024, 1920, 2048, 4096} {
		x, y, tmp := input(n), make([]float32, n), make([]float32, 2*n)
		New(n).Transform(y, x, tmp)
		fmt.Fprint(sum, y)
	}
	if got := sum.Sum32(); got != 0x774875d9 {
		t.Errorf("the results have changed: their check sum is %#x", got)
	}
}

func BenchmarkTransform(b *testing.B) {
	for _, n := range []int{120, 128, 960, 1024} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			p, x, y, tmp := New(n), input(n), make([]float32, n), make([]float32, 2*n)
			for b.Loop() {
				p.Transform(y, x, tmp)
			}
		})
	}
}
