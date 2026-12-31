package flac

import (
	"math/rand/v2"
	"testing"
)

func TestCRC(t *testing.T) {
	rnd := rand.New(rand.NewPCG(1, 2))
	b := make([]byte, 1000)
	for i := range b {
		b[i] = byte(rnd.Uint32())
	}
	if c := crc16Go(0, []byte("123456789")); c != 0xfee8 {
		t.Errorf("CRC-16 is %x", c)
	}
	if c := crc8([]byte("123456789")); c != 0xf4 {
		t.Errorf("CRC-8 is %x", c)
	}
	for n := range b {
		c := uint16(n * 77)
		if got, want := crc16(c, b[:n]), crc16Go(c, b[:n]); got != want {
			t.Fatalf("%d bytes: %x, want %x", n, got, want)
		}
	}
}
