package flac

import "encoding/binary"

var crc8Table = func() (t [256]uint8) {
	for i := range t {
		c := uint8(i)
		for range 8 {
			c = c<<1 ^ c>>7*0x07
		}
		t[i] = c
	}
	return
}()

func crc8(b []byte) (c uint8) {
	for _, v := range b {
		c = crc8Table[c^v]
	}
	return
}

// Table i has the effect of a byte that i more bytes follow.
var crc16Tables = func() (t [8][256]uint16) {
	for i := range t[0] {
		c := uint16(i) << 8
		for range 8 {
			c = c<<1 ^ c>>15*0x8005
		}
		t[0][i] = c
	}
	for n := 1; n < 8; n++ {
		for i := range t[n] {
			c := t[n-1][i]
			t[n][i] = c<<8 ^ t[0][c>>8]
		}
	}
	return
}()

func crc16Go(c uint16, b []byte) uint16 {
	t := &crc16Tables
	for len(b) >= 8 {
		v := binary.BigEndian.Uint64(b) ^ uint64(c)<<48
		c = t[7][v>>56] ^ t[6][v>>48&255] ^ t[5][v>>40&255] ^ t[4][v>>32&255] ^
			t[3][v>>24&255] ^ t[2][v>>16&255] ^ t[1][v>>8&255] ^ t[0][v&255]
		b = b[8:]
	}
	for _, v := range b {
		c = c<<8 ^ t[0][uint8(c>>8)^v]
	}
	return c
}
