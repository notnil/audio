package rate

import (
	"math"
	"testing"
)

func TestCurve(t *testing.T) {
	var c Curve
	for i := range c {
		c[i] = float32(100 * i * i)
	}
	for i := range c {
		if got := c.At(Weight(i)); math.Abs(float64(got-c[i])) > 0.1 {
			t.Errorf("a size of %v for weight %v instead of %v", got, Weight(i), c[i])
		}
	}
	for size := float32(50); size < c[Points-1]; size *= 1.3 {
		if got := c.At(c.Solve(size)); math.Abs(float64(got/size-1)) > 0.01 {
			t.Errorf("a size of %v instead of %v", got, size)
		}
	}
	if w := c.Solve(1e9); w != Heaviest {
		t.Errorf("the heaviest weight is %v", w)
	}
}

func TestLag(t *testing.T) {
	for n := int64(0); n < 200; {
		m := int64(Together(n))
		if m < 1 || m > Lag {
			t.Fatalf("%d frames at once", m)
		}
		// None may depend on another one of them.
		for i := n; i < n+m; i++ {
			if Known(i) > n {
				t.Fatalf("frame %d depends on %d, which starts with %d", i, Known(i)-1, n)
			}
		}
		n += m
	}
}
