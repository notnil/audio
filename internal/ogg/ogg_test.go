package ogg

import (
	"bytes"
	"io"
	"testing"
)

func TestPages(t *testing.T) {
	var out bytes.Buffer
	w := NewWriter(&out, 7)
	var want [][]byte
	for i, n := range []int{0, 1, 254, 255, 256, 510, 70000, 65025, 65024, 200000, 3} {
		p := bytes.Repeat([]byte{byte(i + 1)}, n)
		want = append(want, p)
		if err := w.Packet(p, int64(i)); err != nil {
			t.Fatal(err)
		}
		if i%3 == 0 {
			w.Flush(false)
		}
	}
	w.Flush(true)
	file := out.Bytes()

	read := func(file []byte) (got [][]byte, damaged, missing bool, last int64) {
		r := NewReader(bytes.NewReader(file), 0)
		var a Packets
		at := int64(0)
		for {
			p, err := r.Next()
			if err == io.EOF {
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if p.Offset < at || p.Serial != 7 {
				t.Error("wrong page")
			}
			at = p.Offset + int64(p.Size())
			damaged = damaged || p.Damaged
			missing = a.Add(p, func(b []byte) { got = append(got, bytes.Clone(b)) }) || missing
			if p.Granule >= 0 {
				last = p.Granule
			}
		}
	}
	got, damaged, missing, last := read(file)
	if damaged || missing || last != 10 || len(got) != len(want) {
		t.Fatal(damaged, missing, last, len(got))
	}
	for i := range got {
		if !bytes.Equal(got[i], want[i]) {
			t.Error("packet", i, "is wrong")
		}
	}

	// Packets with damage must be missing, and all others right.
	bad := bytes.Clone(file)
	bad[len(bad)/2] ^= 1
	got, damaged, missing, _ = read(bad)
	if !damaged || !missing || len(got) == 0 || len(got) >= len(want) {
		t.Error("damage:", damaged, missing, len(got))
	}
	for _, p := range got {
		found := false
		for _, q := range want {
			found = found || bytes.Equal(p, q)
		}
		if !found {
			t.Error("a damaged packet of", len(p), "bytes")
		}
	}
	Sign(bad)
	if _, damaged, missing, _ := read(bad); damaged || missing {
		t.Error("Sign does not work")
	}
}
