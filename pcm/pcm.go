// Package pcm converts between buffers and interleaved samples in bytes, as
// sound devices, WAV files and network streams have them.
package pcm

import (
	"encoding/binary"
	"math"
	"math/bits"
	"slices"
	"sync"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/pack"
)

// Encoding is a way to store a sample.
type Encoding int

// Encodings. LE and BE are the byte orders, little and big endian. ALaw and
// MuLaw are the two of ITU-T G.711 for telephones.
const (
	U8 Encoding = iota + 1
	S8
	S16LE
	S24LE
	S32LE
	F32LE
	F64LE
	S16BE
	S24BE
	S32BE
	F32BE
	F64BE
	ALaw
	MuLaw
)

var encodings = [...]struct {
	name       string
	size, bits int
}{
	U8: {"u8", 1, 8}, S8: {"s8", 1, 8},
	S16LE: {"s16le", 2, 16}, S24LE: {"s24le", 3, 24}, S32LE: {"s32le", 4, 32},
	F32LE: {"f32le", 4, 0}, F64LE: {"f64le", 8, 0},
	S16BE: {"s16be", 2, 16}, S24BE: {"s24be", 3, 24}, S32BE: {"s32be", 4, 32},
	F32BE: {"f32be", 4, 0}, F64BE: {"f64be", 8, 0},
	ALaw: {"alaw", 1, 16}, MuLaw: {"mulaw", 1, 16},
}

func (e Encoding) String() string {
	if e <= 0 || int(e) >= len(encodings) {
		return "unknown"
	}
	return encodings[e].name
}

// Size returns the bytes that a sample takes.
func (e Encoding) Size() int { return encodings[e].size }

// Bits returns the size of the samples that Decode makes: zero, for floating
// point samples, or 8 to 32. It is 16 for ALaw and MuLaw.
func (e Encoding) Bits() int { return encodings[e].bits }

func (e Encoding) bigEndian() bool { return e >= S16BE && e <= F64BE }

var buffers = sync.Pool{New: func() any { return new(audio.Buffer) }}

// Append adds the samples of b to dst, and returns the longer slice. Samples of
// another kind or size are converted as by audio.Convert, except that smaller
// integers become the upper bits of larger ones.
func Append(dst []byte, b *audio.Buffer, e Encoding) []byte {
	want := e.Bits()
	if (want == 0) != (b.Bits == 0) || b.Bits > want {
		t := buffers.Get().(*audio.Buffer)
		audio.Convert(t, b, want)
		dst = Append(dst, t, e)
		buffers.Put(t)
		return dst
	}
	n, size := b.Len(), e.Size()
	if n == 0 {
		return dst
	}
	start := len(dst)
	dst = slices.Grow(dst, n*b.Channels*size)[:start+n*b.Channels*size]
	out := dst[start:]
	shift := want - b.Bits
	stride := b.Channels * size
	switch e {
	case F32LE:
		pack.FloatBytes(out, b.Float)
	case F64LE, F32BE, F64BE:
		for c, s := range b.Float {
			d := out[c*size:]
			for i, v := range s {
				p := d[i*stride:]
				switch e {
				case F64LE:
					binary.LittleEndian.PutUint64(p, math.Float64bits(float64(v)))
				case F32BE:
					binary.BigEndian.PutUint32(p, math.Float32bits(v))
				case F64BE:
					binary.BigEndian.PutUint64(p, math.Float64bits(float64(v)))
				}
			}
		}
	case ALaw, MuLaw:
		code := toALaw
		if e == MuLaw {
			code = toMuLaw
		}
		for c, s := range b.Int {
			for i, v := range s {
				out[i*stride+c] = code(v << shift)
			}
		}
	default:
		pack.Bytes(out, b.Int, size, shift)
		if e == U8 {
			for i := range out {
				out[i] ^= 0x80
			}
		} else if e.bigEndian() {
			swap(out, out, size)
		}
	}
	return dst
}

// Decode sets b to the samples in data, in the format that f describes. The size
// of the samples comes from e, not from f. An incomplete sample at the end is
// left out. It uses the memory of b again if it can.
func Decode(b *audio.Buffer, f audio.Format, data []byte, e Encoding) {
	f.Bits = e.Bits()
	size := e.Size()
	stride := f.Channels * size
	n := len(data) / stride
	b.Reset(f, n)
	if n == 0 {
		return
	}
	data = data[:n*stride]
	switch e {
	case F32LE:
		pack.Floats(b.Float, data)
	case F64LE, F32BE, F64BE:
		for c, d := range b.Float {
			s := data[c*size:]
			for i := range d {
				p := s[i*stride:]
				switch e {
				case F64LE:
					d[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(p)))
				case F32BE:
					d[i] = math.Float32frombits(binary.BigEndian.Uint32(p))
				case F64BE:
					d[i] = float32(math.Float64frombits(binary.BigEndian.Uint64(p)))
				}
			}
		}
	case U8, ALaw, MuLaw:
		var table *[256]int16
		switch e {
		case U8:
			table = &fromU8
		case ALaw:
			table = &fromALaw
		case MuLaw:
			table = &fromMuLaw
		}
		for c, d := range b.Int {
			s := data[c:]
			for i := range d {
				d[i] = int32(table[s[i*stride]])
			}
		}
	default:
		if e.bigEndian() {
			t := make([]byte, len(data))
			swap(t, data, size)
			data = t
		}
		pack.Samples(b.Int, data, size, 0)
	}
}

// swap reverses the bytes of each sample.
func swap(dst, src []byte, size int) {
	switch size {
	case 2:
		for i := 0; i+2 <= len(src); i += 2 {
			binary.LittleEndian.PutUint16(dst[i:], binary.BigEndian.Uint16(src[i:]))
		}
	case 3:
		for i := 0; i+3 <= len(src); i += 3 {
			dst[i], dst[i+1], dst[i+2] = src[i+2], src[i+1], src[i]
		}
	case 4:
		for i := 0; i+4 <= len(src); i += 4 {
			binary.LittleEndian.PutUint32(dst[i:], binary.BigEndian.Uint32(src[i:]))
		}
	}
}

var fromU8, fromALaw, fromMuLaw = tables()

func tables() (u, a, m [256]int16) {
	for i := range 256 {
		u[i] = int16(i) - 128

		v := i ^ 0x55
		x := v&15<<4 + 8
		if e := v >> 4 & 7; e > 0 {
			x = (x + 256) << (e - 1)
		}
		if v&0x80 == 0 {
			x = -x
		}
		a[i] = int16(x)

		v = ^i
		x = (v&15<<3+132)<<(v>>4&7) - 132
		if v&0x80 != 0 {
			x = -x
		}
		m[i] = int16(x)
	}
	return
}

func toALaw(v int32) byte {
	sign := byte(0x80)
	if v < 0 {
		sign, v = 0, ^v
	}
	e := max(bits.Len32(uint32(v))-8, 0)
	code := byte(e<<4) | byte(v>>max(e+3, 4)&15)
	return (code | sign) ^ 0x55
}

func toMuLaw(v int32) byte {
	var sign byte
	if v < 0 {
		// The magnitude, as in the reference code of the ITU.
		sign, v = 0x80, ^v
	}
	v = min(v+132, 32767)
	e := bits.Len32(uint32(v)) - 8
	return ^(sign | byte(e<<4) | byte(v>>(e+3)&15))
}
