# audio

[![Go Reference](https://pkg.go.dev/badge/github.com/notnil/audio.svg)](https://pkg.go.dev/github.com/notnil/audio)
[![test](https://github.com/notnil/audio/actions/workflows/test.yml/badge.svg)](https://github.com/notnil/audio/actions/workflows/test.yml)

Audio encoders and decoders for Go, in pure Go: no cgo and no dependencies outside the
standard library.

| Package | What it does | Not supported |
|---|---|---|
| `audio` | samples, channel layouts, conversion between integers and floats, dither, mixing to other layouts | |
| `aac` | reads and writes AAC-LC, and reads HE-AAC and HE-AAC v2: packets for MP4 and Matroska files, and ADTS files; up to 8 channels, 7 to 96 kHz | HE-AAC when writing, xHE-AAC, Main, LTP and SSR profiles, coupling channels, LATM |
| `aiff` | reads and writes AIFF and AIFF-C: 1 to 32 bits, 32 and 64-bit floats, A-law and mu-law, tags, pictures | IMA and other compressed samples, markers and loops |
| `alac` | reads and writes Apple Lossless: packets for MP4 files, and CAF files with tags and seeking; 16, 20, 24 and 32 bits, 1 to 8 channels | |
| `flac` | reads and writes FLAC: 4 to 32 bits, 1 to 8 channels, tags, pictures, seeking, MD5; also in Ogg files, with several streams behind each other | cue sheets are skipped |
| `mp3` | reads and writes MP3: files with tags, seeking and exact lengths, and single frames; average or constant bitrates, 8 to 48 kHz; also reads layers 1 and 2 (`.mp2`) | layers 1 and 2 when writing; intensity stereo when writing |
| `opus` | reads and writes Opus: packets for MP4, Matroska and WebM files, and Ogg files with tags, pictures and seeking; speech and music, up to 8 channels (reading: 255), lost packets | deep PLC and other extensions with neural networks, ambisonics |
| `vorbis` | reads and writes Vorbis: Ogg files with tags, pictures and seeking, and packets for WebM and Matroska files; any sample rate and up to 255 channels | |
| `wav` | reads and writes WAV, RF64 and BW64: 8 to 32 bits, 32 and 64-bit floats, A-law and mu-law, tags | ADPCM and other compressed samples |
| `pcm` | samples as bytes, for sound devices and other packages | |
| `resample` | changes the sample rate | |

## Install

```
go get github.com/notnil/audio
```

This needs Go 1.27 or later. Build with `GOEXPERIMENT=simd` for full speed on
x86-64 processors with AVX2. Everything else runs the plain Go code, as does the
build tag `nosimd`. The output is the same either way.

## Decode

Import the packages of the formats you want, and `audio.Open` finds the right one:

```go
import (
	"github.com/notnil/audio"
	_ "github.com/notnil/audio/flac"
	"github.com/notnil/audio/pcm"
	_ "github.com/notnil/audio/wav"
)

r, err := audio.Open(file)
if err != nil {
	return err
}
var play []byte
for {
	b, err := r.Next() // the buffer is valid until the next call
	if err == io.EOF {
		break
	}
	if err != nil {
		return err
	}
	play = pcm.Append(play[:0], b, pcm.S16LE)
	device.Write(play)
}
```

A buffer has a slice for each channel: `b.Int` with `int32` samples, or `b.Float`
with `float32` samples if `b.Bits` is 0. `flac.Decode`, `wav.Decode` and
`audio.ReadAll` return a whole file in one buffer.

## Encode

```go
w, err := flac.NewWriter(file, r.Format(), &flac.Options{Effort: 5})
if err != nil {
	return err
}
if err := audio.Copy(w, r); err != nil {
	return err
}
return w.Close()
```

To write another sample rate, put `resample.NewReader(r, 48000, nil)` between them.
The [examples](example_test.go) have all of it.

## AAC in other files

MP4 and Matroska files hold packets of AAC without headers. `aac.NewDecoder` takes the
configuration from the file and then decodes packets. `aac.NewEncoder` makes them:

```go
enc, err := aac.NewEncoder(b.Format, &aac.Options{Bitrate: 128000})
if err != nil {
	return err
}
config := enc.Config() // the AudioSpecificConfig for the header of the file
packets, err := enc.Encode(b)
```

The first `aac.Delay` samples come before the sound.

Many files with HE-AAC do not say so in their configuration. `aac.Detect` looks into the first packet
and returns the full configuration, for `aac.NewDecoder`. `aac.NewReader` does this by itself.

## Apple Lossless

`alac.NewWriter` makes CAF files, which Apple's programs play. For MP4 files, `alac.NewEncoder` returns
packets, and `Config().Append` makes the configuration for the header:

```go
enc, err := alac.NewEncoder(b.Format, &alac.Options{Effort: 5})
if err != nil {
	return err
}
config := enc.Config().Append(nil)
packets, err := enc.Encode(b)
```

`enc.Flush` returns the last packet, which can be shorter.

## MP3

`mp3.NewReader` leaves out the silence that encoders add, if the file says how much there is, and
finds any sample in files with a variable bitrate too. `mp3.NewWriter` writes such files. The
bitrate is an average; hard parts of the sound get more:

```go
w, err := mp3.NewWriter(file, r.Format(), &mp3.Options{Bitrate: 160000})
```

Set `Options.Constant` for streams where all frames must have the same size.

## Opus

`opus.NewWriter` makes Ogg files. For other files and for calls, `opus.NewEncoder` returns
packets:

```go
enc, err := opus.NewEncoder(b.Format, &opus.Options{Bitrate: 96000})
if err != nil {
	return err
}
packets, err := enc.Encode(b)
```

`enc.Config()` has what the headers of files need. The encoder is a port of that of libopus:
it chooses between the codecs for speech and music by listening. Set `Options.Live` to get
each packet at once, and `Options.Loss` if packets can get lost. Without `Live`, music is
encoded in parts on several goroutines.

`opus.NewDecoder` takes the header from a container, which `opus.ParseConfig` and
`opus.ParseMP4Config` read. When packets are lost, `Conceal` makes up what is missing:

```go
b, err := dec.Conceal(960, next) // 20 ms; next is the packet behind the gap, or nil
```

`opus.Reader` decodes music on several goroutines, although each packet depends on those
before: after a second, a decoder that started later has the same state. The reader checks
that this is so, down to the last bit, and else decodes in order.

## Vorbis

`vorbis.NewWriter` makes Ogg files with an average bitrate. For WebM and Matroska files,
`vorbis.NewEncoder` returns packets, and `Config().Append` makes the private data of the track:

```go
enc, err := vorbis.NewEncoder(b.Format, &vorbis.Options{Bitrate: 128000})
if err != nil {
	return err
}
config := enc.Config()
packets, err := enc.Encode(b)
```

Packets have different lengths, which `Config.Samples` returns. To decode them, give the private
data to `vorbis.ParseConfig` and the result to `vorbis.NewDecoder`. `vorbis.Reader` also reads files
with several streams behind each other, as radio stations send them.

## Speed

On CD audio, one CPU:

| | this module | tphakala/go-flac | mewkiz/flac | `flac` in C |
|---|---:|---:|---:|---:|
| FLAC decoding, MB/s | 257 to 267 | 130 to 142 | 30 to 37 | |
| with the MD5 sum checked | 179 to 183 | 87 to 111 | | 119 to 141 |

Over all test files, the FLAC encoder at its default effort runs at 148 MB/s and makes
files of 42.0% of the original size. `flac -5` runs at 82 MB/s for 42.8%, and `flac -8` at
46 MB/s for 42.5%. The best of tphakala/go-flac is 98 MB/s for 42.0%.

Apple Lossless decoding on one CPU is up to 1.4 times as fast as in mycophonic/saprobe-alac, the
fastest rival in Go, and faster than FFmpeg. The encoder makes smaller files than FFmpeg at all
efforts. At effort 1 it is also faster, and at the default effort about as fast on one CPU.

AAC decoding on one CPU is about three times as fast as in tphakala/go-aac. gen2brain/aac, which has
assembly, is about as fast as this module: up to 15% slower or 20% faster for AAC-LC, and up to 14%
faster for HE-AAC. On four CPUs this module is faster, except for HE-AAC v2. The encoder
is about 1.5 times as fast as that of go-aac. In a model of hearing it has the best score
of five encoders from 64 to 128 kbit/s for stereo, but not at 192 kbit/s.

MP3 decoding on one CPU is about twice as fast as in tphakala/go-mp3 and 1.2 to 3 times as fast as
`mpg123` in C. The encoder is about as fast as LAME, with better scores from 64 to 128 kbit/s and
about the same at 192 kbit/s. That of go-mp3 is 3 to 4 times as fast, with lower scores.

Opus decoding on one CPU is 1.2 to 2.2 times as fast as in tphakala/go-opus, and more than twice
as fast as `opusdec` in C. The encoder is a little faster than `opusenc` in C, with the same
scores for quality. For music, that of go-opus is faster on one CPU, by 10 to 25% for stereo.

Vorbis decoding on one CPU is 2 to 3 times as fast as in gen2brain/vorbis, the fastest rival in Go,
and 2.5 times as fast as `oggdec` in C, or more. The encoder is about 3 times as fast as that of
gen2brain/vorbis and twice as fast as `oggenc`, with better scores from 64 to 192 kbit/s.

All of these also use several CPUs, which makes them about twice as fast on four. Others win in
some places, such as FLAC with six channels and resampling at the highest quality:
[BENCHMARKS.md](BENCHMARKS.md) has all of it.

## Tests

- All 86 official [FLAC test files](https://github.com/ietf-wg-cellar/flac-test-files)
  are read as they should be: samples match the MD5 sums that are
  in them, and only two of the deliberately faulty files give errors.
- The reference decoder accepts what the FLAC encoder writes at all efforts.
- The `flac` program and FFmpeg get the right samples from the Ogg files with FLAC.
- Apple Lossless decodes to the same samples as in FFmpeg and in Apple's own decoder, for real files
  and for made-up streams that use all parts of the format. Both read what the encoder here writes.
- FFmpeg reads all kinds of AIFF files that this module writes, and the other way round.
- AAC decodes to the same samples as in FFmpeg, up to rounding, for files from three
  encoders, and FFmpeg does so for files from this one. HE-AAC and HE-AAC v2 also do, for files
  from the FDK encoder and for made-up streams that use all parts of the format.
- MP3 decodes to the samples of the official test vectors and of `mpg123`, up to rounding. FFmpeg
  does so for files from the encoder here, at all sample rates.
- For 40 kinds of Opus streams, the decoder is in the same state as libopus after each packet.
  Speech is the same bit by bit, and music up to rounding. This holds for lost packets too.
- After each packet, the Opus encoder is in the same state as the decoder, for all lengths of
  packets, codecs and bandwidths. `opusdec` and FFmpeg play its files, which sound the same as
  with the decoder here.
- Vorbis decodes to the samples of libvorbis, up to rounding, also for made-up streams that use
  parts of the format that no encoder does. `oggdec` and FFmpeg play the files of the encoder here
  and get the same samples as the decoder here.
- Decoding A-law and mu-law gives the same samples as FFmpeg.
- Output does not depend on vector instructions or the number of goroutines.
- The decoders and encoders of FLAC, Apple Lossless, AAC, MP3, Opus and Vorbis and the readers of WAV and AIFF are fuzzed.

To run the official files, set `FLAC_TEST_FILES` to a clone of their repository, and
`MP3_TEST_FILES` to the directory `vectors` of [minimp3](https://github.com/lieff/minimp3).

## License

Apache 2.0; see [LICENSE](LICENSE). The encoder of `opus` and its tables come from
libopus, under its [BSD license](opus/LICENSE). AAC is covered by patents in some
countries, and this license does not include any rights to them.
