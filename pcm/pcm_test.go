package pcm

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/notnil/audio"
)

func TestRoundTrip(t *testing.T) {
	rnd := rand.New(rand.NewPCG(5, 6))
	for e := U8; e <= MuLaw; e++ {
		for _, channels := range []int{1, 2, 6} {
			data := make([]byte, 101*channels*e.Size())
			for i := range data {
				data[i] = byte(rnd.Uint32())
			}
			f := audio.Format{SampleRate: 48000, Channels: channels}
			if e.Bits() == 0 {
				b := audio.NewBuffer(f, 101)
				for _, s := range b.Float {
					for i := range s {
						s[i] = rnd.Float32()*2 - 1
					}
				}
				data = Append(data[:0], b, e)
			}
			var b audio.Buffer
			Decode(&b, f, append(data, make([]byte, e.Size()-1)...), e)
			if err := b.Validate(); err != nil || b.Len() != 101 {
				t.Fatalf("%v: %v, %d samples", e, err, b.Len())
			}
			got := Append(nil, &b, e)
			if e == MuLaw {
				// It has two codes for zero.
				for i, v := range data {
					if v == 0x7f {
						data[i] = 0xff
					}
				}
			}
			if !slices.Equal(got, data) {
				t.Errorf("%v with %d channels changes", e, channels)
			}
		}
	}
}

func TestConverts(t *testing.T) {
	b := &audio.Buffer{Format: audio.Format{SampleRate: 8000, Channels: 1, Bits: 12}, Int: [][]int32{{-2048, 1, 2047}}}
	if got := Append(nil, b, S16LE); !slices.Equal(got, []byte{0, 0x80, 0x10, 0, 0xf0, 0x7f}) {
		t.Errorf("12 bits as 16: % x", got)
	}
	if got := Append(nil, b, S8); !slices.Equal(got, []byte{0x80, 0, 0x7f}) {
		t.Errorf("12 bits as 8: % x", got)
	}
	if got := Append(nil, b, F32BE); !slices.Equal(got[:4], []byte{0xbf, 0x80, 0, 0}) {
		t.Errorf("12 bits as float: % x", got)
	}
}

// The largest error of the telephone codes is half a step.
func TestLaws(t *testing.T) {
	for v := int32(-32768); v < 32768; v++ {
		a := math.Abs(float64(fromALaw[toALaw(v)]) - float64(v))
		m := math.Abs(float64(fromMuLaw[toMuLaw(v)]) - float64(v))
		size := math.Abs(float64(v))
		if a > max(8, size/32+1) || m > max(4, (size+132)/32+1) && size < 32124 {
			t.Fatalf("%d becomes %d and %d", v, fromALaw[toALaw(v)], fromMuLaw[toMuLaw(v)])
		}
	}
}
