package dct

// overlapGo joins the mirrored halves of two blocks where one fades into the other.
// Out and w have twice the length of the others.
func overlapGo(out, a, b, w []float32, from int) {
	n := len(w) / 2
	a, b = a[:n], b[:n]
	out, w = out[:2*n], w[:2*n]
	for i := from; i < n; i++ {
		j := 2*n - 1 - i
		out[i] = float32(a[i]*w[j]) + float32(b[i]*w[i])
		out[j] = float32(a[i]*w[i]) - float32(b[i]*w[j])
	}
}

// mirrorGo sets dst to src backward with the opposite sign.
func mirrorGo(dst, src []float32, from int) {
	n := len(dst)
	src = src[:n]
	for i := from; i < n; i++ {
		dst[i] = -src[n-1-i]
	}
}

// Fold is the opposite of Overlap and Mirror: it applies the window to a block and lays its outer quarters over the inner
// ones, so that a transform of half the size is enough. The slopes, which are the rising
// halves of windows, can be shorter than half of the block.
func Fold(y, x, left, right []float32, scale float32) {
	n := len(y)
	half := n / 2
	x = x[:2*n]
	flat := (n - len(left)) / 2
	for i := range half {
		j := n - 1 - i
		var v float32
		if i < flat {
			v = -x[j]
		} else {
			v = float32(x[i]*left[i-flat]) - float32(x[j]*left[len(left)-1-(i-flat)])
		}
		y[half+i] = v * scale
	}
	x = x[n:]
	flat = (n - len(right)) / 2
	for i := range half {
		j := n - 1 - i
		var v float32
		if i < flat {
			v = -x[i]
		} else {
			v = -float32(x[i]*right[len(right)-1-(i-flat)]) - float32(x[j]*right[i-flat])
		}
		y[half-1-i] = v * scale
	}
}
