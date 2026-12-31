package mp3

import (
	"math"
	"testing"
)

func TestLogs(t *testing.T) {
	for x := float32(1e-30); x < 1e30; x *= 1.0137 {
		want := math.Log2(float64(x))
		if got := float64(log2(x)); math.Abs(got-want) > 1e-6+2e-7*math.Abs(want) {
			t.Fatalf("log2(%v) = %v, want %v", x, got, want)
		}
		if got := float64(exp2(float32(want))); math.Abs(got/float64(x)-1) > 1e-5 {
			t.Fatalf("exp2(%v) = %v, want %v", want, got, x)
		}
	}
}
