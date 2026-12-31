// Command gen writes the passes of the Fourier transform, once in plain Go and
// once with vectors. Both do the same operations in the same order, so that they
// give the same results:
//
//	go run ./gen
package main

import (
	"bytes"
	"fmt"
	"go/format"
	"log"
	"math"
	"os"
	"regexp"
	"strings"
)

// A butterfly turns ar0, ai0, ar1... into yr0, yi0, yr1... Each line is one
// operation; constants start with k.
var butterflies = []struct {
	radix  int
	consts map[string]float64
	code   string
}{
	{2, nil, `
yr0 = ar0 + ar1
yi0 = ai0 + ai1
yr1 = ar0 - ar1
yi1 = ai0 - ai1`},
	{3, map[string]float64{"ka": 0.5, "kb": math.Sqrt(3) / 2}, `
tr = ar1 + ar2
ti = ai1 + ai2
ur = ar1 - ar2
ui = ai1 - ai2
yr0 = ar0 + tr
yi0 = ai0 + ti
hr = tr * ka
hi = ti * ka
cr = ar0 - hr
ci = ai0 - hi
er = ui * kb
ei = ur * kb
yr1 = cr + er
yi1 = ci - ei
yr2 = cr - er
yi2 = ci + ei`},
	{4, nil, `
br0 = ar0 + ar2
bi0 = ai0 + ai2
br1 = ar0 - ar2
bi1 = ai0 - ai2
br2 = ar1 + ar3
bi2 = ai1 + ai3
br3 = ar1 - ar3
bi3 = ai1 - ai3
yr0 = br0 + br2
yi0 = bi0 + bi2
yr2 = br0 - br2
yi2 = bi0 - bi2
yr1 = br1 + bi3
yi1 = bi1 - br3
yr3 = br1 - bi3
yi3 = bi1 + br3`},
	{5, map[string]float64{
		"kc": math.Cos(2 * math.Pi / 5), "kd": -math.Cos(4 * math.Pi / 5),
		"ks": math.Sin(2 * math.Pi / 5), "kt": math.Sin(4 * math.Pi / 5),
	}, `
br1 = ar1 + ar4
bi1 = ai1 + ai4
br4 = ar1 - ar4
bi4 = ai1 - ai4
br2 = ar2 + ar3
bi2 = ai2 + ai3
br3 = ar2 - ar3
bi3 = ai2 - ai3
tr = br1 + br2
ti = bi1 + bi2
yr0 = ar0 + tr
yi0 = ai0 + ti
ur = br1 * kc
ui = bi1 * kc
vr = br2 * kd
vi = bi2 * kd
lr = ur - vr
li = ui - vi
cr = ar0 + lr
ci = ai0 + li
ur2 = br2 * kc
ui2 = bi2 * kc
vr2 = br1 * kd
vi2 = bi1 * kd
lr2 = ur2 - vr2
li2 = ui2 - vi2
xr = ar0 + lr2
xi = ai0 + li2
er = br4 * ks
ei = bi4 * ks
fr = br3 * kt
fi = bi3 * kt
gr = er + fr
gi = ei + fi
er2 = br4 * kt
ei2 = bi4 * kt
fr2 = br3 * ks
fi2 = bi3 * ks
hr = er2 - fr2
hi = ei2 - fi2
yr1 = cr + gi
yi1 = ci - gr
yr4 = cr - gi
yi4 = ci + gr
yr2 = xr + hi
yi2 = xi - hr
yr3 = xr - hi
yi3 = xi + hr`},
	{8, map[string]float64{"kh": math.Sqrt2 / 2}, `
br0 = ar0 + ar4
bi0 = ai0 + ai4
br4 = ar0 - ar4
bi4 = ai0 - ai4
br2 = ar2 + ar6
bi2 = ai2 + ai6
br6 = ar2 - ar6
bi6 = ai2 - ai6
br1 = ar1 + ar5
bi1 = ai1 + ai5
br5 = ar1 - ar5
bi5 = ai1 - ai5
br3 = ar3 + ar7
bi3 = ai3 + ai7
br7 = ar3 - ar7
bi7 = ai3 - ai7
cr0 = br0 + br2
ci0 = bi0 + bi2
cr2 = br0 - br2
ci2 = bi0 - bi2
cr1 = br1 + br3
ci1 = bi1 + bi3
cr3 = br1 - br3
ci3 = bi1 - bi3
yr0 = cr0 + cr1
yi0 = ci0 + ci1
yr4 = cr0 - cr1
yi4 = ci0 - ci1
yr2 = cr2 + ci3
yi2 = ci2 - cr3
yr6 = cr2 - ci3
yi6 = ci2 + cr3
pr = br5 + bi5
pi = bi5 - br5
qr = bi7 - br7
qi = br7 + bi7
dr1 = pr * kh
di1 = pi * kh
dr3 = qr * kh
di3 = qi * kh
er0 = br4 + bi6
ei0 = bi4 - br6
er2 = br4 - bi6
ei2 = bi4 + br6
er1 = dr1 + dr3
ei1 = di1 - di3
er3 = dr1 - dr3
ei3 = di1 + di3
yr1 = er0 + er1
yi1 = ei0 + ei1
yr5 = er0 - er1
yi5 = ei0 - ei1
yr3 = er2 + ei3
yi3 = ei2 - er3
yr7 = er2 - ei3
yi7 = ei2 + er3`},
}

var out bytes.Buffer

func p(s string, args ...any) { fmt.Fprintf(&out, s+"\n", args...) }

var operation = regexp.MustCompile(`^(\w+) = (\w+) ([-+*]) (\w+)$`)

// emit writes a butterfly with one of the two kinds of operations.
func emit(code string, vector bool) {
	for _, line := range strings.Split(strings.TrimSpace(code), "\n") {
		m := operation.FindStringSubmatch(line)
		switch {
		case m == nil:
			log.Fatal("cannot parse ", line)
		case vector:
			p("%s := %s.%s(%s)", m[1], m[2], map[string]string{"+": "Add", "-": "Sub", "*": "Mul"}[m[3]], m[4])
		default:
			p("%s := float32(%s %s %s)", m[1], m[2], m[3], m[4])
		}
	}
}

// twiddle multiplies output k by a root of unity.
func twiddle(k int, vector bool) {
	emit(fmt.Sprintf("m%[1]d = yr%[1]d * wr%[1]d\nn%[1]d = yi%[1]d * wi%[1]d\no%[1]d = yr%[1]d * wi%[1]d\nq%[1]d = yi%[1]d * wr%[1]d\nzr%[1]d = m%[1]d - n%[1]d\nzi%[1]d = o%[1]d + q%[1]d", k), vector)
}

func constants(m map[string]float64, vector bool) {
	for _, k := range []string{"ka", "kb", "kc", "kd", "ks", "kt", "kh"} {
		if v, ok := m[k]; ok {
			if vector {
				p("%s := archsimd.BroadcastFloat32x8(%.10g)", k, v)
			} else {
				p("const %s = float32(%.10g)", k, v)
			}
		}
	}
}

func scalar(radix int, consts map[string]float64, code string) {
	p("\nfunc pass%dGo(dr, di, sr, si []float32, t *pass) {", radix)
	constants(consts, false)
	p("m, s := t.groups, t.stride")
	p("n := %d * m * s", radix)
	p("dr, di, sr, si = dr[:n], di[:n], sr[:n], si[:n]")
	p("for g := range m {")
	p("w := t.roots[g*%d:][:%d]", 2*(radix-1), 2*(radix-1))
	for k := 1; k < radix; k++ {
		p("wr%d, wi%d := w[%d], w[%d]", k, k, 2*k-2, 2*k-1)
	}
	p("for i := range s {")
	p("from, to := g*s+i, g*s*%d+i", radix)
	for j := range radix {
		p("ar%d, ai%d := sr[from+%d*m*s], si[from+%d*m*s]", j, j, j, j)
	}
	emit(code, false)
	p("dr[to], di[to] = yr0, yi0")
	p("if g == 0 && s > 1 {")
	for k := 1; k < radix; k++ {
		p("dr[to+%d*s], di[to+%d*s] = yr%d, yi%d", k, k, k, k)
	}
	p("continue\n}")
	for k := 1; k < radix; k++ {
		twiddle(k, false)
		p("dr[to+%d*s], di[to+%d*s] = zr%d, zi%d", k, k, k, k)
	}
	p("}\n}\n}")
}

const (
	load  = "archsimd.LoadFloat32x8Array((*[8]float32)(unsafe.Add(%s, %s)))"
	store = "%s.StoreArray((*[8]float32)(unsafe.Add(%s, %s)))"
)

// vector handles the passes whose stride is a multiple of eight.
func vector(radix int, consts map[string]float64, code string) {
	p("\nfunc pass%dAVX2(dr, di, sr, si []float32, t *pass) {", radix)
	constants(consts, true)
	p("m, s := t.groups, t.stride")
	p("n := %d * m * s", radix)
	p("dr, di, sr, si = dr[:n], di[:n], sr[:n], si[:n]")
	p("pdr, pdi, psr, psi := unsafe.Pointer(&dr[0]), unsafe.Pointer(&di[0]), unsafe.Pointer(&sr[0]), unsafe.Pointer(&si[0])")
	p("from, to := 4*m*s, 4*s")
	body := func(tw bool) {
		p("for range s / 8 {")
		for j := range radix {
			p("ar%d := "+load, j, "psr", fmt.Sprintf("%d*from", j))
			p("ai%d := "+load, j, "psi", fmt.Sprintf("%d*from", j))
		}
		emit(code, true)
		p(store, "yr0", "pdr", "0")
		p(store, "yi0", "pdi", "0")
		for k := 1; k < radix; k++ {
			y := "y"
			if tw {
				twiddle(k, true)
				y = "z"
			}
			p(store, fmt.Sprintf("%sr%d", y, k), "pdr", fmt.Sprintf("%d*to", k))
			p(store, fmt.Sprintf("%si%d", y, k), "pdi", fmt.Sprintf("%d*to", k))
		}
		p("psr, psi, pdr, pdi = unsafe.Add(psr, 32), unsafe.Add(psi, 32), unsafe.Add(pdr, 32), unsafe.Add(pdi, 32)")
		p("}")
	}
	body(false)
	p("for g := 1; g < m; g++ {")
	p("pdr, pdi = unsafe.Add(pdr, %d*to), unsafe.Add(pdi, %d*to)", radix-1, radix-1)
	p("w := (*[%d]float32)(t.wide[g*%d:])", 16*(radix-1), 16*(radix-1))
	for k := 1; k < radix; k++ {
		p("wr%d, wi%d := archsimd.LoadFloat32x8(w[%d:%d]), archsimd.LoadFloat32x8(w[%d:%d])", k, k, 16*k-16, 16*k-8, 16*k-8, 16*k)
	}
	body(true)
	p("}\narchsimd.ClearAVXUpperBits()\n}")
}

// first does the first pass, with stride 1 and radix 8.
func first(consts map[string]float64, code string) {
	p("\n// firstAVX2 is pass8Go for stride 1 and at least eight groups.")
	p("func firstAVX2(dr, di, sr, si []float32, t *pass) {")
	constants(consts, true)
	p("m := t.groups")
	p("n := 8 * m")
	p("dr, di, sr, si = dr[:n], di[:n], sr[:n], si[:n]")
	p("w := t.columns[:14*m]")
	p("for g := 0; g < m; g += 8 {")
	p("g := min(g, m-8)")
	p("psr, psi, pw := unsafe.Pointer(&sr[g]), unsafe.Pointer(&si[g]), unsafe.Pointer(&w[g])")
	for j := range 8 {
		p("ar%d := "+load, j, "psr", fmt.Sprintf("%d*m", 4*j))
		p("ai%d := "+load, j, "psi", fmt.Sprintf("%d*m", 4*j))
	}
	emit(code, true)
	for k := 1; k < 8; k++ {
		p("wr%d := "+load, k, "pw", fmt.Sprintf("%d*m", 8*k-8))
		p("wi%d := "+load, k, "pw", fmt.Sprintf("%d*m", 8*k-4))
		twiddle(k, true)
	}
	p("transpose((*[64]float32)(dr[8*g:]), yr0, zr1, zr2, zr3, zr4, zr5, zr6, zr7)")
	p("transpose((*[64]float32)(di[8*g:]), yi0, zi1, zi2, zi3, zi4, zi5, zi6, zi7)")
	p("}\narchsimd.ClearAVXUpperBits()\n}")
}

func write(name string) {
	src, err := format.Source(out.Bytes())
	if err != nil {
		log.Fatal(err)
	}
	if err := os.WriteFile(name, src, 0o644); err != nil {
		log.Fatal(err)
	}
	out.Reset()
}

func main() {
	const note = "// Code generated by gen/main.go; DO NOT EDIT.\n\n"
	p(note + "package dct")
	for _, b := range butterflies {
		scalar(b.radix, b.consts, b.code)
	}
	write("passes.go")
	p("//go:build goexperiment.simd && amd64 && !nosimd\n\n" + note + "package dct\n\nimport (\n\"simd/archsimd\"\n\"unsafe\"\n)")
	for _, b := range butterflies {
		vector(b.radix, b.consts, b.code)
	}
	first(butterflies[4].consts, butterflies[4].code)
	write("passes_amd64.go")
}
