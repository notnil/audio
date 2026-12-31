//go:build goexperiment.simd && amd64 && !nosimd

package quant

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

// Band sets q to the values of a band, and returns the largest one and the energy of the
// error. Power and root are from Prepare.
func Band(q []int32, x, power, root []float32, k *Step) (int32, float32) {
	var sums [8]float32
	if !avx2 || len(q) < 8 {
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
	var m [8]int32
	sum.StoreArray(&sums)
	most.StoreArray(&m)
	archsimd.ClearAVXUpperBits()
	big := max(m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7])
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
