//go:build goexperiment.simd && amd64 && !nosimd

package aac

import "simd/archsimd"

var avx2 = archsimd.X86.AVX2()

var backward = [8]uint32{7, 6, 5, 4, 3, 2, 1, 0}

func overlap(out, a, b, w []float32) {
	n := len(w) / 2
	i := 0
	if avx2 {
		back := archsimd.LoadUint32x8Array(&backward)
		for ; i+8 <= n; i += 8 {
			j := 2*n - 8 - i
			x, y := archsimd.LoadFloat32x8(a[i:]), archsimd.LoadFloat32x8(b[i:])
			up, down := archsimd.LoadFloat32x8(w[i:]), archsimd.LoadFloat32x8(w[j:]).Permute(back)
			x.Mul(down).Add(y.Mul(up)).Store(out[i:])
			x.Mul(up).Sub(y.Mul(down)).Permute(back).Store(out[j:])
		}
		archsimd.ClearAVXUpperBits()
	}
	overlapGo(out, a, b, w, i)
}

func mirror(dst, src []float32) {
	n := len(dst)
	i := 0
	if avx2 {
		back, sign := archsimd.LoadUint32x8Array(&backward), archsimd.BroadcastUint32x8(1<<31)
		for ; i+8 <= n; i += 8 {
			v := archsimd.LoadFloat32x8(src[n-8-i:]).Permute(back)
			v.ToBits().Xor(sign).BitsToFloat32().Store(dst[i:])
		}
		archsimd.ClearAVXUpperBits()
	}
	mirrorGo(dst, src, i)
}

func midSide(l, r []float32) {
	r = r[:len(l)]
	if avx2 && len(l) >= 8 {
		for len(l) >= 8 && len(r) >= 8 {
			m, s := archsimd.LoadFloat32x8(l), archsimd.LoadFloat32x8(r)
			m.Add(s).Store(l)
			m.Sub(s).Store(r)
			l, r = l[8:], r[8:]
		}
		archsimd.ClearAVXUpperBits()
	}
	midSideGo(l, r)
}

func addTo(dst, src []float32, v float32) {
	if !avx2 {
		addToGo(dst, src, v)
		return
	}
	src = src[:len(dst)]
	a := archsimd.BroadcastFloat32x8(v)
	for len(dst) >= 8 && len(src) >= 8 {
		archsimd.LoadFloat32x8(src).Add(a).Store(dst)
		dst, src = dst[8:], src[8:]
	}
	archsimd.ClearAVXUpperBits()
	addToGo(dst, src, v)
}

func lowest(x []float32) float32 {
	if !avx2 || len(x) < 8 {
		return lowestGo(x, never)
	}
	least := archsimd.LoadFloat32x8(x)
	for len(x) >= 8 {
		least = least.Min(archsimd.LoadFloat32x8(x))
		x = x[8:]
	}
	var t [8]float32
	least.StoreArray(&t)
	archsimd.ClearAVXUpperBits()
	return lowestGo(x, lowestGo(t[:], never))
}

func relax(next *[candidates]float32, cost *[candidates + 2*near]float32, bits, noise *[candidates]float32, weight, far float32) {
	if !avx2 {
		relaxGo(next, cost, bits, noise, weight, far)
		return
	}
	b0 := archsimd.BroadcastFloat32x8(far)
	b1 := b0
	for d := range &lengths.near {
		n := archsimd.BroadcastFloat32x8(lengths.near[d])
		b0 = b0.Min(archsimd.LoadFloat32x8(cost[d : d+8]).Add(n))
		b1 = b1.Min(archsimd.LoadFloat32x8(cost[d+8 : d+16]).Add(n))
	}
	w := archsimd.BroadcastFloat32x8(weight)
	b0 = b0.Add(archsimd.LoadFloat32x8(bits[:8]).Add(archsimd.LoadFloat32x8(noise[:8]).Mul(w)))
	b1 = b1.Add(archsimd.LoadFloat32x8(bits[8:]).Add(archsimd.LoadFloat32x8(noise[8:]).Mul(w)))
	b0.Min(archsimd.LoadFloat32x8(next[:8])).Store(next[:8])
	b1.Min(archsimd.LoadFloat32x8(next[8:])).Store(next[8:])
	archsimd.ClearAVXUpperBits()
}

func quantizeBand(q []int32, x, power, root []float32, k *steps) (int32, float32) {
	var sums [8]float32
	if !avx2 || len(q) < 8 {
		return quantizeGo(q, x, power, root, k, 0, &sums)
	}
	up, down, slope := archsimd.BroadcastFloat32x8(k.up), archsimd.BroadcastFloat32x8(k.down), archsimd.BroadcastFloat32x8(k.slope)
	round, top := archsimd.BroadcastFloat32x8(0.4054), archsimd.BroadcastInt32x8(8191)
	abs, seven := archsimd.BroadcastUint32x8(1<<31-1), archsimd.BroadcastInt32x8(7)
	small := archsimd.LoadFloat32x8Array((*[8]float32)(tables.large[:8]))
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
	return quantizeGo(q[i:], x[i:], power[i:], root[i:], k, big, &sums)
}
