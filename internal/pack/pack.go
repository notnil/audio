// Package pack converts between channels of 32 bit samples and interleaved
// little endian bytes.
//
// Samples are shifted left by a number of bits on the way to bytes, and right on
// the way back, for sizes that do not fill the bytes.
package pack

import (
	"encoding/binary"
	"unsafe"
)

// Bytes writes interleaved samples of size bytes, from 1 to 4. Dst must have
// room for all channels, which have the same length.
func Bytes(dst []byte, src [][]int32, size, shift int) {
	n, channels := len(src[0]), len(src)
	dst = dst[:n*channels*size]
	i := 0
	switch {
	case channels == 1 && size == 2:
		i = mono16(dst, src[0], shift)
	case channels == 2 && size == 2:
		i = stereo16(dst, src[0], src[1], shift)
	case channels == 2 && size == 3:
		i = stereo24(dst, src[0], src[1], shift)
	case channels == 2 && size == 4:
		i = stereo32(dst, src[0], src[1], shift)
	case channels == 6 && size == 2:
		i = surround16(dst, src, shift)
	}
	stride := channels * size
	if size == 2 && channels > 2 && i < n {
		// Two channels at once need half as many steps.
		for ; len(src) >= 2; src, dst = src[2:], dst[4:] {
			l, r, d := src[0][i:n], src[1][i:n], dst[i*stride:]
			for j, v := range l {
				if len(d) < 4 {
					break // never
				}
				binary.LittleEndian.PutUint32(d, uint32(uint16(v<<(shift&31)))|uint32(r[j])<<(shift&31)<<16)
				d = d[min(stride, len(d)):]
			}
		}
	}
	for c, s := range src {
		if i == n {
			break
		}
		s = s[i:n]
		d := dst[i*stride+c*size:]
		switch size {
		case 1:
			for j, v := range s {
				d[j*stride] = byte(v << (shift & 31))
			}
		case 2:
			for j, v := range s {
				binary.LittleEndian.PutUint16(d[j*stride:], uint16(v<<(shift&31)))
			}
		case 3:
			for j, v := range s {
				v <<= shift & 31
				p := d[j*stride:][:3]
				p[0], p[1], p[2] = byte(v), byte(v>>8), byte(v>>16)
			}
		case 4:
			for j, v := range s {
				binary.LittleEndian.PutUint32(d[j*stride:], uint32(v<<(shift&31)))
			}
		}
	}
}

// Samples reads interleaved signed samples of size bytes, from 1 to 4. The
// channels have the same length, and src holds all of it.
func Samples(dst [][]int32, src []byte, size, shift int) {
	n, channels := len(dst[0]), len(dst)
	src = src[:n*channels*size]
	i := 0
	switch {
	case channels == 1 && size == 2:
		i = fromMono16(dst[0], src, shift)
	case channels == 2 && size == 2:
		i = fromStereo16(dst[0], dst[1], src, shift)
	case channels == 2 && size == 3:
		i = fromStereo24(dst[0], dst[1], src, shift)
	case channels == 2 && size == 4:
		i = fromStereo32(dst[0], dst[1], src, shift)
	}
	stride := channels * size
	for c, d := range dst {
		if i == n {
			break
		}
		d = d[i:n]
		s := src[i*stride+c*size:]
		switch size {
		case 1:
			for j := range d {
				d[j] = int32(int8(s[j*stride])) >> (shift & 31)
			}
		case 2:
			for j := range d {
				d[j] = int32(int16(binary.LittleEndian.Uint16(s[j*stride:]))) >> (shift & 31)
			}
		case 3:
			for j := range d {
				p := s[j*stride:][:3]
				d[j] = (int32(p[0])<<8 | int32(p[1])<<16 | int32(p[2])<<24) >> 8 >> (shift & 31)
			}
		case 4:
			for j := range d {
				d[j] = int32(binary.LittleEndian.Uint32(s[j*stride:])) >> (shift & 31)
			}
		}
	}
}

// FloatBytes writes interleaved floating point samples.
func FloatBytes(dst []byte, src [][]float32) {
	var few [8][]int32
	Bytes(dst, asInts(few[:0], src), 4, 0)
}

// Floats reads interleaved floating point samples.
func Floats(dst [][]float32, src []byte) {
	var few [8][]int32
	Samples(asInts(few[:0], dst), src, 4, 0)
}

func asInts(ints [][]int32, floats [][]float32) [][]int32 {
	for _, s := range floats {
		ints = append(ints, unsafe.Slice((*int32)(unsafe.Pointer(unsafe.SliceData(s))), len(s)))
	}
	return ints
}
