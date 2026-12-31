//go:build !goexperiment.simd || !amd64 || nosimd

package pack

import "encoding/binary"

func mono16([]byte, []int32, int) int                { return 0 }
func stereo16([]byte, []int32, []int32, int) int     { return 0 }
func fromMono16([]int32, []byte, int) int            { return 0 }
func fromStereo16([]int32, []int32, []byte, int) int { return 0 }
func stereo32([]byte, []int32, []int32, int) int     { return 0 }
func surround16([]byte, [][]int32, int) int          { return 0 }
func fromStereo32([]int32, []int32, []byte, int) int { return 0 }

// stereo24 returns how many samples it has written.
func stereo24(dst []byte, l, r []int32, shift int) int {
	r = r[:len(l)]
	i := 0
	// It writes 8 bytes for each 6, so the last pairs need room.
	for ; i < len(l)-1; i++ {
		v := uint64(uint32(l[i])<<(shift&31)&0xffffff) | uint64(uint32(r[i])<<(shift&31)&0xffffff)<<24
		binary.LittleEndian.PutUint64(dst[i*6:], v)
	}
	return i
}

func fromStereo24(l, r []int32, src []byte, shift int) int {
	r = r[:len(l)]
	i := 0
	for ; i < len(l)-1; i++ {
		v := binary.LittleEndian.Uint64(src[i*6:])
		l[i] = int32(v<<8) >> 8 >> (shift & 31)
		r[i] = int32(v>>16) >> 8 >> (shift & 31)
	}
	return i
}
