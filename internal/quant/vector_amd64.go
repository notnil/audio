//go:build goexperiment.simd && amd64 && !nosimd

package quant

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

type vec = archsimd.Float32x8

func get(x []float32) vec { return archsimd.LoadFloat32x8Array((*[8]float32)(x)) }

// Band sets q to the values of a band, and returns the largest one and the energy of the
// error. Power and root are from Prepare.
func Band(q []int32, x, power, root []float32, k *Step) (int32, float32) {
	var sums [8]float32
	if !avx2 || len(q) < 4 {
		return bandGo(q, x, power, root, k, 0, &sums)
	}
	up, down, slope := archsimd.BroadcastFloat32x8(k.up), archsimd.BroadcastFloat32x8(k.down), archsimd.BroadcastFloat32x8(k.slope)
	round, top := archsimd.BroadcastFloat32x8(0.4054), archsimd.BroadcastInt32x8(Most)
	abs, seven := archsimd.BroadcastUint32x8(1<<31-1), archsimd.BroadcastInt32x8(7)
	small := archsimd.LoadFloat32x8Array(&Small)
	var sum archsimd.Float32x8
	var most archsimd.Int32x8
	n := len(q)
	x, power, root = x[:n], power[:n], root[:n]
	i := 0
	for ; i+8 <= n; i += 8 {
		u := archsimd.LoadFloat32x8(power[i:]).Mul(up)
		v := u.Add(round).ConvertToInt32().Min(top)
		v.Store(q[i:])
		most = most.Max(v)
		a := archsimd.LoadFloat32x8(x[i:]).ToBits().And(abs).BitsToFloat32()
		near := a.Sub(small.Permute(v.AsUint32x8()).Mul(down))
		far := u.Sub(v.ConvertToFloat32()).Mul(archsimd.LoadFloat32x8(root[i:]).Mul(slope))
		d := far.IfElse(v.Greater(seven), near)
		sum = sum.Add(d.Mul(d))
	}
	if i+4 <= n {
		// Four more, beside zeros.
		var zero vec
		w := zero.SetLo(archsimd.LoadFloat32x4(power[i:]))
		u := w.Mul(up)
		v := u.Add(round).ConvertToInt32().Min(top)
		v.GetLo().Store(q[i:])
		most = most.Max(v)
		a := zero.SetLo(archsimd.LoadFloat32x4(x[i:])).ToBits().And(abs).BitsToFloat32()
		near := a.Sub(small.Permute(v.AsUint32x8()).Mul(down))
		far := u.Sub(v.ConvertToFloat32()).Mul(zero.SetLo(archsimd.LoadFloat32x4(root[i:])).Mul(slope))
		d := far.IfElse(v.Greater(seven), near)
		sum = sum.Add(d.Mul(d))
		i += 4
	}
	var m [8]int32
	sum.StoreArray(&sums)
	most.StoreArray(&m)
	archsimd.ClearAVXUpperBits()
	big := max(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7])
	if i == n {
		return big, addUp(&sums)
	}
	return bandGo(q[i:], x[i:], power[i:], root[i:], k, big, &sums)
}

// Prepare sets power to the absolute values of x to the power of 3/4, and root to their fourth
// roots.
func Prepare(power, root, x []float32) {
	i := 0
	if avx2 && len(x) >= 8 {
		power, root = power[:len(x)], root[:len(x)]
		abs, least := archsimd.BroadcastUint32x8(1<<31-1), archsimd.BroadcastFloat32x8(tiny)
		for ; i+8 <= len(x); i += 8 {
			a := archsimd.LoadFloat32x8(x[i:]).ToBits().And(abs).BitsToFloat32().Max(least)
			r := a.Sqrt()
			a.Mul(r).Sqrt().Store(power[i:])
			r.Sqrt().Store(root[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	prepareGo(power[i:], root[i:], x[i:])
}

// Loudness returns the energy of the high frequencies in x. Its first 8 samples only count for
// those after them, and the number of the others is a multiple of 8.
func Loudness(x []float32) float32 {
	if !avx2 {
		return loudnessGo(x)
	}
	t := &highPass
	w0, w1, w2 := archsimd.BroadcastFloat32x8(t[0]), archsimd.BroadcastFloat32x8(t[1]), archsimd.BroadcastFloat32x8(t[2])
	w3, w4, w5 := archsimd.BroadcastFloat32x8(t[3]), archsimd.BroadcastFloat32x8(t[4]), archsimd.BroadcastFloat32x8(t[5])
	w6, w7, w8 := archsimd.BroadcastFloat32x8(t[6]), archsimd.BroadcastFloat32x8(t[7]), archsimd.BroadcastFloat32x8(t[8])
	var sum vec
	for ; len(x) >= 16; x = x[8:] {
		p := (*[16]float32)(x)
		y := get(p[8:16]).Mul(w0).Add(get(p[7:15]).Mul(w1)).Add(get(p[6:14]).Mul(w2))
		y = y.Add(get(p[5:13]).Mul(w3)).Add(get(p[4:12]).Mul(w4)).Add(get(p[3:11]).Mul(w5))
		y = y.Add(get(p[2:10]).Mul(w6)).Add(get(p[1:9]).Mul(w7)).Add(get(p[0:8]).Mul(w8))
		sum = sum.Add(y.Mul(y))
	}
	var sums [8]float32
	sum.StoreArray(&sums)
	archsimd.ClearAVXUpperBits()
	return addUp(&sums)
}

// Measure returns the sum and the peak of power, and the sum of the squares of root.
func Measure(power, root []float32) (sum, peak, form float32) {
	if !avx2 || len(power) < 8 {
		return measureGo(power, root, &[3][8]float32{})
	}
	var a, b, c vec
	i := 0
	for ; i+8 <= len(power) && i+8 <= len(root); i += 8 {
		p, r := get(power[i:]), get(root[i:])
		a, b, c = a.Add(p), b.Max(p), c.Add(r.Mul(r))
	}
	var sums [3][8]float32
	a.StoreArray(&sums[0])
	b.StoreArray(&sums[1])
	c.StoreArray(&sums[2])
	archsimd.ClearAVXUpperBits()
	return measureGo(power[i:], root[i:], &sums)
}

// Energy returns the sum of squares.
func Energy(x []float32) float32 {
	if !avx2 || len(x) < 8 {
		return energyGo(x, &[8]float32{})
	}
	var a vec
	for ; len(x) >= 8; x = x[8:] {
		v := get(x)
		a = a.Add(v.Mul(v))
	}
	var sums [8]float32
	a.StoreArray(&sums)
	archsimd.ClearAVXUpperBits()
	return energyGo(x, &sums)
}
