// Package lpc has what linear prediction needs.
package lpc

// correlateGo adds up in four parts, as the vector code does, since the order changes the
// rounding.
func correlateGo(r []float64, x []float64, before int) {
	n := (len(x) - before) &^ 3
	for lag := range r {
		var s [4]float64
		a := x[before : before+n]
		b := x[before-lag:][:n]
		for i := 0; i+4 <= len(a); i += 4 {
			s[0] += float64(a[i] * b[i])
			s[1] += float64(a[i+1] * b[i+1])
			s[2] += float64(a[i+2] * b[i+2])
			s[3] += float64(a[i+3] * b[i+3])
		}
		r[lag] = s[0] + s[2] + (s[1] + s[3])
	}
}
