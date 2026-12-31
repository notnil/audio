package mp3

import "math"

// log2 is a faster math.Log2 for normal numbers above 0, right to about 20 bits.
func log2(x float32) float32 {
	// The mantissa is between √½ and √2.
	b := math.Float32bits(x) - 0x3f3504f3
	e := float32(int32(b) >> 23)
	t := math.Float32frombits(b&(1<<23-1)+0x3f3504f3) - 1
	// Written this way, several parts can be computed at once.
	t2 := float32(t * t)
	p := 1.4426964 + float32(t*-0.72136405) + float32(t2*(0.48062906+float32(t*-0.35935011)))
	p += float32(float32(t2*t2) * (0.29563461 + float32(t*-0.26951241) + float32(t2*0.17213276)))
	return e + float32(t*p)
}

// exp2 is a faster math.Exp2, for results that are normal numbers.
func exp2(x float32) float32 {
	x = min(max(x, -126), 127)
	n := int32(x+1024.5) - 1024
	t := x - float32(n)
	t2 := float32(t * t)
	p := 1 + float32(t*0.69314721) + float32(t2*(0.24022107+float32(t*0.05550327))) + float32(float32(t2*t2)*(0.00967605+float32(t*0.00134004)))
	return float32(p * math.Float32frombits(uint32(n+127)<<23))
}
