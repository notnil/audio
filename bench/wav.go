package main

import (
	"bytes"

	goaudio "github.com/go-audio/wav"
	tphakalawav "github.com/tphakala/go-wav/pcm"

	"github.com/notnil/audio"
	"github.com/notnil/audio/wav"
)

// benchWAV compares WAV readers and writers. The package of tphakala keeps
// samples as bytes, so it only has to copy them.
func benchWAV(name string, data, raw []byte, src *audio.Buffer) {
	measure("wav decode", "audio", name, len(raw), func() (int, error) {
		_, err := wav.Decode(bytes.NewReader(data))
		return len(data), err
	})
	measure("wav decode", "go-audio", name, len(raw), func() (int, error) {
		_, err := goaudio.NewDecoder(bytes.NewReader(data)).FullPCMBuffer()
		return len(data), err
	})
	measure("wav decode", "tphakala (bytes)", name, len(raw), func() (int, error) {
		_, _, err := tphakalawav.DecodeInterleaved(bytes.NewReader(data))
		return len(data), err
	})
	measure("wav encode", "audio", name, len(raw), func() (int, error) {
		var out bytes.Buffer
		err := wav.Encode(&out, src, nil)
		return out.Len(), err
	})
	measure("wav encode", "tphakala (bytes)", name, len(raw), func() (int, error) {
		var out bytes.Buffer
		err := tphakalawav.EncodeInterleaved(&out, tphakalawav.Config{SampleRate: src.SampleRate, Channels: src.Channels, BitDepth: src.Bits}, raw)
		return out.Len(), err
	})
}
