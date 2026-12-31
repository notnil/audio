//go:build !goexperiment.simd || !amd64 || nosimd

package quant

// Band sets q to the values of a band, and returns the largest one and the energy of the
// error. Power and root are from Prepare.
func Band(q []int32, x, power, root []float32, k *Step) (int32, float32) {
	return bandGo(q, x, power, root, k, 0, new([8]float32))
}

// Prepare sets power to the absolute values of x to the power of 3/4, and root to their fourth
// roots.
func Prepare(power, root, x []float32) { prepareGo(power, root, x) }

// Loudness returns the energy of the high frequencies in x. Its first 8 samples only count for
// those after them, and the number of the others is a multiple of 8.
func Loudness(x []float32) float32 { return loudnessGo(x) }

// Measure returns the sum and the peak of power, and the sum of the squares of root.
func Measure(power, root []float32) (sum, peak, form float32) {
	return measureGo(power, root, &[3][8]float32{})
}

// Energy returns the sum of squares.
func Energy(x []float32) float32 { return energyGo(x, &[8]float32{}) }
