package id3

import (
	"bytes"
	"reflect"
	"testing"

	"github.com/notnil/audio"
)

func TestRoundTrip(t *testing.T) {
	m := &audio.Metadata{
		Tags: []audio.Tag{
			{Name: "TITLE", Value: "Größe 大"}, {Name: "ARTIST", Value: "One"}, {Name: "ARTIST", Value: "Two"},
			{Name: "TRACKNUMBER", Value: "3"}, {Name: "TRACKTOTAL", Value: "12"}, {Name: "DATE", Value: "2024-05-01"},
			{Name: "GENRE", Value: "Jazz"}, {Name: "COMMENT", Value: "first"}, {Name: "COMMENT", Value: "second"},
			{Name: "LYRICS", Value: "la\nla"}, {Name: "REPLAYGAIN_TRACK_GAIN", Value: "-3.2 dB"}, {Name: "DISCTOTAL", Value: "2"},
		},
		Pictures: []audio.Picture{{Type: 3, MIME: "image/png", Description: "Ünder", Data: bytes.Repeat([]byte{255, 0, 1}, 100)}},
	}
	b := Append([]byte("before"), m)[6:]
	if n := Size(b); n != int64(len(b)) {
		t.Fatalf("size %d of %d", n, len(b))
	}
	got := new(audio.Metadata)
	Read(b, got)
	if !reflect.DeepEqual(got, m) {
		t.Errorf("got  %v\nwant %v", got, m)
	}
	if b := Append(nil, new(audio.Metadata)); b != nil {
		t.Error("there is a tag for nothing")
	}
}

func TestOldVersions(t *testing.T) {
	for name, test := range map[string]struct {
		tag  string
		want []audio.Tag
	}{
		"2.2":  {"ID3\x02\x00\x00\x00\x00\x00\x15TT2\x00\x00\x06\x00TitleTRK\x00\x00\x03\x001/", []audio.Tag{{Name: "TITLE", Value: "Title"}, {Name: "TRACKNUMBER", Value: "1"}}},
		"2.3":  {"ID3\x03\x00\x00\x00\x00\x00\x23TIT2\x00\x00\x00\x07\x00\x00\x01\xff\xfeA\x00\xe9\x00TCON\x00\x00\x00\x05\x00\x00\x00(17)xx", []audio.Tag{{Name: "TITLE", Value: "Aé"}, {Name: "GENRE", Value: "Rock"}}},
		"text": {"ID3\x03\x00\x00\x00\x00\x00\x1aTXXX\x00\x00\x00\x09\x00\x00\x00mood\x00sad", []audio.Tag{{Name: "MOOD", Value: "sad"}}},
	} {
		m := new(audio.Metadata)
		Read([]byte(test.tag), m)
		if !reflect.DeepEqual(m.Tags, test.want) {
			t.Errorf("%s: %q", name, m.Tags)
		}
	}
}

func FuzzRead(f *testing.F) {
	f.Add(Append(nil, &audio.Metadata{Tags: []audio.Tag{{Name: "TITLE", Value: "x"}}, Pictures: []audio.Picture{{Data: []byte{1}}}}))
	f.Fuzz(func(t *testing.T, b []byte) {
		m := new(audio.Metadata)
		Read(b, m)
		n := new(audio.Metadata)
		Read(Append(nil, m), n)
		if len(m.Tags) > 0 && len(m.Tags) < 100 && len(n.Tags) == 0 {
			t.Errorf("%q is lost", m.Tags)
		}
	})
}
