package mp3

func scaleGo(x []float32, v float32) {
	for i := range x {
		x[i] *= v
	}
}

// bothGo makes left and right from their sum and difference.
func bothGo(x, y []float32) {
	y = y[:len(x)]
	for i, a := range x {
		b := y[i]
		x[i], y[i] = a+b, a-b
	}
}
