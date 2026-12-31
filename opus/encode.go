package opus

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
	"github.com/notnil/audio/resample"
)

// Options changes how audio is encoded.
type Options struct {
	// Bitrate is the average number of bits per second for all channels, from about
	// 6000 to 256000 for each. The default is 64000 for mono and 96000 for stereo.
	Bitrate int

	// Constant makes all packets the same size, which costs quality.
	Constant bool

	// Speech tells the encoder that it matters most how clear words are. It is for
	// calls and spoken recordings. Music still sounds like music.
	Speech bool

	// Effort goes from 1, the fastest, to 10, the best sound. The default is 10.
	Effort int

	// Duration is that of each packet: 2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms.
	// The default is 20 ms. Short ones have less delay and sound worse. More than
	// 20 ms save bits only at low bitrates.
	Duration time.Duration

	// Loss is the percentage of packets that will not arrive, to be prepared for
	// it. If it is not zero, packets of speech also have a copy of the one before
	// at a lower quality, which Decoder.Conceal uses.
	Loss int

	// Pause leaves packets out while there is nothing to hear. They have one byte
	// then, and need not be sent. Decoders fill the time with soft noise.
	Pause bool

	// Live is for calls and live streams: each packet comes out as soon as its
	// samples are there. Without it the encoder looks two seconds ahead, to know
	// better what is speech and what is music.
	Live bool

	// LowDelay reduces the delay of the codec itself from 6.5 to 2.5 ms. Speech at
	// low bitrates sounds worse. It implies Live.
	LowDelay bool

	// Workers is the number of goroutines. The default is the number of CPUs. The
	// output does not depend on it.
	Workers int

	// Metadata has the tags and pictures for Ogg files.
	Metadata *audio.Metadata
}

// Encoder makes packets of Opus.
type Encoder struct {
	config    Config
	format    audio.Format
	workers   int
	constant  bool
	ahead     int
	size      int // samples of a packet
	from      []int
	resampler *resample.Resampler
	streams   []*streamEncoder
	settings  []settings

	pcm      [][]float32 // for each channel of the streams
	at       int         // of the next packet in pcm
	samples  int64       // at 48 kHz so far
	position int64       // of the next packet
	part     int         // packets of a part, or 0 to encode all in order
	hearing  hearing
	ended    bool

	float, tmp audio.Buffer
}

// mappings has the streams that Opus uses for 1 to 8 channels in the order of Vorbis.
var mappings = [9]struct {
	streams, coupled int
	mapping          []byte
}{
	1: {1, 0, []byte{0}},
	2: {1, 1, []byte{0, 1}},
	3: {2, 1, []byte{0, 2, 1}},
	4: {2, 2, []byte{0, 1, 2, 3}},
	5: {3, 2, []byte{0, 4, 1, 2, 3}},
	6: {4, 2, []byte{0, 4, 1, 2, 3, 5}},
	7: {4, 3, []byte{0, 4, 1, 2, 3, 5, 6}},
	8: {5, 3, []byte{0, 6, 1, 2, 3, 4, 5, 7}},
}

// NewEncoder returns an encoder for a format, whose samples can be of any kind. It
// takes up to eight channels in the default layout. Other sample rates than 48 kHz are
// converted.
func NewEncoder(f audio.Format, o *Options) (*Encoder, error) {
	if o == nil {
		o = &Options{}
	}
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if f.Channels >= len(mappings) {
		return nil, fmt.Errorf("opus: %w: %d channels", audio.ErrUnsupported, f.Channels)
	}
	m := &mappings[f.Channels]
	e := &Encoder{format: f, workers: par.Workers(o.Workers), constant: o.Constant}
	e.config = Config{Channels: f.Channels, PreSkip: shortBlock + encoderDelay, SampleRate: f.SampleRate}
	if f.Channels > 2 {
		e.config.Family = 1
		e.config.Streams, e.config.Coupled, e.config.Mapping = m.streams, m.coupled, m.mapping
	}
	if o.LowDelay {
		e.config.PreSkip = shortBlock
	}
	to, from := e.config.format()
	e.from = from
	if side := audio.SideLeft | audio.SideRight; f.Channels <= 6 && f.Layout&^side|audio.BackLeft|audio.BackRight == to.Speakers() {
		f.Layout = 0 // files often call the speakers at the back so
	}
	if want := to.Speakers(); f.Layout != 0 && f.Layout != want && f.Channels > 2 {
		return nil, fmt.Errorf("opus: %w: this layout of %d channels", audio.ErrUnsupported, f.Channels)
	}

	e.size = Rate / 50
	if o.Duration != 0 {
		e.size = int(o.Duration * Rate / time.Second)
	}
	switch e.size {
	case 120, 240, 480, 960, 1920, 2880, 3840, 4800, 5760:
	default:
		return nil, fmt.Errorf("opus: packets cannot last %v", o.Duration)
	}
	if !o.Live && !o.LowDelay {
		e.ahead = lookahead
	}
	s := settings{speech: o.Speech, fast: o.LowDelay, constant: o.Constant, dtx: o.Pause, band: -1, voice: -1, ahead: e.ahead > 0}
	s.effort = 10
	if o.Effort != 0 {
		s.effort = min(max(o.Effort, 1), 10)
	}
	s.loss = min(max(o.Loss, 0), 100)
	s.copies = s.loss > 0
	s.depth = 24
	if f.Bits != 0 {
		s.depth = min(max(f.Bits, 8), 24)
	}
	bitrate := o.Bitrate
	if bitrate <= 0 {
		bitrate = 64000*m.streams + 32000*m.coupled
		if o.Speech {
			bitrate /= 2
		}
	}
	e.start(s, min(max(bitrate, 6000*m.streams), 510000*m.streams))
	if f.SampleRate != Rate {
		g := f
		g.Bits = 0
		r, err := resample.New(g, Rate, &resample.Options{Workers: o.Workers})
		if err != nil {
			return nil, err
		}
		e.resampler = r
	}
	return e, nil
}

// start makes the encoders of the streams and shares the bits between them.
func (e *Encoder) start(s settings, bitrate int) {
	m := &mappings[e.config.Channels]
	e.pcm = make([][]float32, m.streams+m.coupled)
	if s.ahead && !s.dtx && e.size >= 480 {
		e.part = partLength / e.size
	}
	defer func() {
		for i, t := range e.settings {
			channels := 1 + oneIf(i < m.coupled)
			e.streams = append(e.streams, newStreamEncoder(channels, t))
			if t.ahead {
				e.hearing.ears = append(e.hearing.ears, newEar(t.depth))
			}
		}
	}()
	if m.streams == 1 {
		s.bitrate = bitrate
		e.settings = []settings{s}
		return
	}
	// As libopus does, but without a look at which channels hide others.
	low := oneIf(e.config.Channels >= 6)
	single := m.streams - m.coupled - low
	normal := 2*m.coupled + single
	packets := max(50, Rate/e.size)
	base := 40 * packets
	lowBase := min(bitrate/20, 3000) + 15*packets
	extra := min(max((bitrate-base*normal-lowBase*low)/normal/2, 0), 20000)
	rate := 256 * (bitrate - lowBase*low - extra*(m.coupled+single) - base*normal) / (single<<8 + 512*m.coupled + 32*low)

	perChannel := (bitrate - 60*(packets-50)*e.config.Channels) / e.config.Channels
	s.band = narrow
	for i, least := range [...]int{5000, 7000, 10000} {
		if perChannel > least {
			s.band = wide + i
		}
	}
	for i := range m.streams {
		t := s
		switch {
		case i < m.coupled:
			t.bitrate = 2*base + max(0, extra+2*rate)
			t.mode, t.channels = modeMusic, 2
		case low == 1 && i == m.streams-1:
			t.bitrate = max(0, lowBase+rate/8)
			t.low = true
		default:
			t.bitrate = base + max(0, extra+rate)
		}
		e.settings = append(e.settings, t)
	}
}

// Config says what containers need to know. Files of MP4 and WebM hold what its
// methods AppendMP4 and Append return.
func (e *Encoder) Config() *Config { c := e.config; return &c }

// Encode adds samples and returns the packets that are complete.
func (e *Encoder) Encode(b *audio.Buffer) ([][]byte, error) {
	if e.ended {
		return nil, errors.New("opus: Encode after Flush")
	}
	if err := b.Validate(); err != nil {
		return nil, err
	}
	if b.Channels != e.format.Channels || b.SampleRate != e.format.SampleRate {
		return nil, errors.New("opus: the format of the samples has changed")
	}
	// Little at a time, to use less memory.
	var packets [][]byte
	for at := 0; at < b.Len(); at += e.format.SampleRate {
		x := b.Slice(at, min(at+e.format.SampleRate, b.Len()))
		if x.Bits != 0 {
			audio.Convert(&e.float, x, 0)
			x = &e.float
		}
		if e.resampler != nil {
			if err := e.resampler.Convert(&e.tmp, x); err != nil {
				return nil, err
			}
			x = &e.tmp
		}
		// Room for what comes at once, up to a part.
		rest := int64(b.Len()-at) * Rate / int64(e.format.SampleRate)
		for i, x := range e.pcm {
			if cap(x)-len(x) < int(min(rest, Rate)) {
				e.pcm[i] = slices.Grow(x, int(min(rest, 7*Rate))+encoderPast)
			}
		}
		e.add(x)
		if p := e.ready(false); packets == nil {
			packets = p
		} else {
			packets = append(packets, p...)
		}
	}
	return packets, nil
}

func (e *Encoder) add(b *audio.Buffer) {
	for i, k := range e.from {
		x := e.pcm[k]
		n := len(x)
		x = append(x, b.Float[i]...)
		for j, v := range x[n:] {
			if !(v > -100 && v < 100) {
				x[n+j] = 0 // not a sound
			}
		}
		e.pcm[k] = x
	}
	e.samples += int64(b.Len())
}

// Flush returns the last packets.
func (e *Encoder) Flush() ([][]byte, error) {
	if e.ended {
		return nil, nil
	}
	e.ended = true
	if e.resampler != nil {
		e.resampler.Flush(&e.tmp)
		e.add(&e.tmp)
	}
	if e.samples == 0 {
		return nil, nil
	}
	n := int64(e.size)
	left := (e.samples+int64(e.config.PreSkip)-e.position+n-1)/n*n + e.position - e.samples
	if left > 0 {
		for i := range e.pcm {
			e.pcm[i] = append(e.pcm[i], make([]float32, left)...)
		}
	}
	return e.ready(true), nil
}

// Samples returns how many samples at 48 kHz the sound has so far.
func (e *Encoder) Samples() int64 { return e.samples }
