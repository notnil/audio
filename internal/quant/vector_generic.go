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
