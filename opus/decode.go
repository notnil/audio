package opus

import (
	"math"

	"github.com/notnil/audio"
)

// Decoder decodes packets, as they are in Ogg, Matroska and MP4 files. Encoders put
// some samples before the start of the sound: Config.PreSkip says how many to drop.
type Decoder struct {
	config  Config
	format  audio.Format
	streams []*stream
	targets []target // of the channels of all streams
	silent  []int    // channels of the output
	gain    float32
	out     audio.Buffer
	spare   []float32
}

// target has the channels of the output that a channel of a stream goes to.
type target []int

// NewDecoder prepares to decode a track.
func NewDecoder(config *Config) (*Decoder, error) {
	if err := config.validate(); err != nil {
		return nil, err
	}
	d := &Decoder{config: *config}
	streams, coupled := config.Streams, config.Coupled
	if config.Family == 0 {
		streams, coupled = 1, config.Channels-1
	}
	for i := range streams {
		channels := 1
		if i < coupled {
			channels = 2
		}
		d.streams = append(d.streams, newStream(channels))
	}
	var from []int
	d.format, from = config.format()
	d.targets = make([]target, streams+coupled)
	for i, k := range from {
		if k == 255 {
			d.silent = append(d.silent, i)
		} else {
			d.targets[k] = append(d.targets[k], i)
		}
	}
	d.gain = float32(math.Pow(10, float64(config.Gain)/(20*256)))
	return d, nil
}

// Format returns the format of the output.
func (d *Decoder) Format() audio.Format { return d.format }

// Config returns the configuration of the track.
func (d *Decoder) Config() *Config { c := d.config; return &c }

// Reset forgets the packets so far, for example to go on somewhere else. It takes 80 ms
// until the output is right again.
func (d *Decoder) Reset() {
	for _, s := range d.streams {
		s.reset()
	}
}

// Decode decodes a packet. The buffer is valid until the next call. After an error, the
// decoder goes on with the next packet.
func (d *Decoder) Decode(p []byte) (*audio.Buffer, error) {
	n := PacketSamples(p)
	if n == 0 {
		return nil, errDamaged
	}
	d.out.Reset(d.format, n)
	if err := d.decode(p, n, d.out.Float); err != nil {
		return nil, err
	}
	return &d.out, nil
}

// decode decodes a packet of n samples.
func (d *Decoder) decode(p []byte, n int, out [][]float32) error {
	// Look at all streams before the state of any changes.
	for i, s := range d.streams {
		rest, err := s.packet.parse(p, i < len(d.streams)-1)
		if err != nil {
			return err
		}
		if s.packet.size*len(s.packet.frames) != n {
			return errDamaged
		}
		p = rest
	}
	return d.run(n, out, (*stream).decode)
}

// Conceal makes up n samples, a multiple of 120, for packets that were lost. If the
// packet behind the gap is known, it may have a rough copy of what is missing. It still
// needs to be decoded after that.
func (d *Decoder) Conceal(n int, next []byte) (*audio.Buffer, error) {
	if n <= 0 || n%shortBlock != 0 || n > maxGap {
		return nil, formatError("bad length of a gap")
	}
	known := next != nil
	for i, s := range d.streams {
		if !known {
			break
		}
		rest, err := s.packet.parse(next, i < len(d.streams)-1)
		if err != nil {
			known = false
		}
		next = rest
	}
	d.out.Reset(d.format, n)
	d.run(n, d.out.Float, func(s *stream, out [][]float32) error {
		s.conceal(out, n, known)
		return nil
	})
	return &d.out, nil
}

const maxGap = 60 * Rate

// run lets each stream make n samples and puts them where they belong.
func (d *Decoder) run(n int, dst [][]float32, decode func(s *stream, out [][]float32) error) error {
	var failed error
	k := 0
	for _, s := range d.streams {
		out := &s.out
		for i := range s.channels {
			if t := d.targets[k+i]; len(t) > 0 {
				out[i] = dst[t[0]][:n]
				continue
			}
			if len(d.spare) < 2*n {
				d.spare = make([]float32, 2*n)
			}
			out[i] = d.spare[i*n:][:n]
		}
		if err := decode(s, out[:s.channels]); err != nil {
			failed = err
		}
		for i := range s.channels {
			if d.config.Gain != 0 {
				scale(out[i], d.gain)
			}
			if t := d.targets[k+i]; len(t) > 1 {
				for _, j := range t[1:] {
					copy(dst[j], out[i])
				}
			}
		}
		k += s.channels
	}
	for _, i := range d.silent {
		clear(dst[i][:n])
	}
	return failed
}

// stream decodes one stream with one or two channels.
type stream struct {
	channels int // of the output
	packet   packet
	reader   rangeDecoder
	speech   *speechDecoder
	music    *celtDecoder

	out      [2][]float32
	last     packet // without its frames
	mode     int    // of the last frame
	switched bool   // the last frame ended with a frame of the transform codec
	check    uint32 // the state after the last frame, which encoders know as well
}

func newStream(channels int) *stream {
	s := &stream{channels: channels, speech: &speechDecoder{mono: channels == 1}, music: newCELT(channels)}
	s.speech.reset()
	return s
}

func (s *stream) reset() {
	s.speech.reset()
	s.speech.channels = 0
	s.music.reset()
	s.last, s.mode, s.switched = packet{}, modeNone, false
}

func from(out [][]float32, at int) [][]float32 {
	if at == 0 {
		return out
	}
	if len(out) == 1 {
		return [][]float32{out[0][at:]}
	}
	return [][]float32{out[0][at:], out[1][at:]}
}

// decode decodes the packet that was parsed.
func (s *stream) decode(out [][]float32) error {
	p := &s.packet
	s.last = *p
	s.last.frames = nil
	var failed error
	for i, f := range p.frames {
		if err := s.frame(from(out, i*p.size), f, p.size, false); err != nil {
			failed = err
		}
	}
	return failed
}

func (s *stream) conceal(out [][]float32, n int, known bool) {
	p := &s.packet
	made := n
	if known && p.size <= n && p.mode != modeMusic && s.last.mode != modeMusic {
		made = n - p.size
	}
	for at := 0; at < made; {
		at += s.gap(from(out, at), made-at)
	}
	if made < n {
		f := p.frames[0]
		s.last = *p
		s.last.frames = nil
		s.frame(from(out, made), f, p.size, true)
	}
}

// gap makes up samples and returns how many, at most n.
func (s *stream) gap(out [][]float32, n int) int {
	mode := s.mode
	if s.switched {
		mode = modeMusic
	}
	if s.last.size != 0 {
		n = min(n, s.last.size)
	}
	switch {
	case mode == modeNone:
		for i := range out {
			clear(out[i][:n])
		}
		return n
	case n >= 960:
		n = 960
	case n > 480:
		n = 480
	case mode != modeSpeech && n > 240 && n < 480:
		n = 240
	}
	s.run(out, nil, n, mode, false)
	return n
}

func (s *stream) frame(out [][]float32, data []byte, n int, copied bool) error {
	if len(data) <= 1 {
		for at := 0; at < n; {
			at += s.gap(from(out, at), n-at)
		}
		return nil
	}
	return s.run(out, data, n, s.last.mode, copied)
}

const (
	quarter = 120 // samples of 2.5 ms
	halfway = 240
)

// run decodes a frame of n samples, or makes one up without data. If copied is set, it
// decodes the copy of the frame before that is in data.
func (s *stream) run(out [][]float32, data []byte, n, mode int, copied bool) error {
	var d *rangeDecoder
	var space [2][halfway]float32
	fading := [][]float32{space[0][:], space[1][:]}[:s.channels]
	change := data != nil && s.mode != modeNone &&
		(mode == modeMusic && s.mode != modeMusic && !s.switched || mode != modeMusic && s.mode == modeMusic)
	if change && mode == modeMusic {
		s.gap(fading, min(halfway, n))
	}
	if data != nil {
		d = &s.reader
		d.init(data)
	}

	var failed error
	if mode != modeMusic {
		if s.mode == modeMusic {
			s.speech.reset()
		}
		what := present
		if data == nil {
			what = missing
		} else if copied {
			what = redundant
		}
		dst := out
		if n < 480 {
			var tmp [2][480]float32
			dst = [][]float32{tmp[0][:], tmp[1][:]}[:s.channels]
		}
		for at := 0; at < n; {
			at += s.speech.decode(d, from(dst, at), what, at == 0, s.last.channels, s.last.rate, max(10, n/48))
		}
		if n < 480 {
			for i := range out {
				copy(out[i][:n], dst[i])
			}
		}
	}

	// A frame can end with a short frame of the transform codec, which hides the
	// change to or from that codec.
	var extra []byte
	first := false // it belongs to the start
	if !copied && mode != modeMusic && data != nil {
		need := 17
		if mode == modeHybrid {
			need = 37
		}
		if d.tell()+need <= 8*len(data) && (mode == modeSpeech || d.flag(12)) {
			first = d.flag(1)
			size := 0
			if mode == modeHybrid {
				size = int(d.uniform(256)) + 2
			} else {
				size = len(data) - (d.tell()+7)>>3
			}
			if rest := len(data) - size; rest*8 >= d.tell() {
				extra = data[rest:]
				data = data[:rest]
			} else {
				data = data[:0]
			}
			d.data = data
		}
	}
	if extra != nil {
		change = false
	}
	if change && mode != modeMusic {
		s.gap(fading, min(halfway, n))
	}
	m := s.music
	if d != nil {
		m.end = s.last.end
		m.coded = s.last.channels
	}
	var check uint32
	var ending [2][halfway]float32
	short := [][]float32{ending[0][:], ending[1][:]}[:s.channels]
	if extra != nil && first {
		m.start = 0
		if err := m.decode(short, halfway, extra, nil, false); err != nil {
			failed = err
		}
		check = m.seed
	}
	m.start = 0
	if mode != modeMusic {
		m.start = 17
	}
	if mode != modeSpeech {
		if mode != s.mode && s.mode != modeNone && !s.switched {
			m.reset()
		}
		body := data
		if copied {
			body = nil
		}
		if err := m.decode(out, n, body, d, mode == modeHybrid); err != nil {
			failed = err
		}
		s.check = m.seed
	} else {
		if s.mode == modeHybrid && !(extra != nil && first && s.switched) {
			// Let the upper bands fade out.
			m.start = 0
			m.decode(out, quarter, []byte{0xff, 0xff}, nil, true)
		}
		s.check = 0
		if d != nil {
			s.check = d.size
		}
	}
	if extra != nil && !first {
		m.reset()
		m.start = 0
		if err := m.decode(short, halfway, extra, nil, false); err != nil {
			failed = err
		}
		check = m.seed
		for i := range out {
			fade(out[i][n-quarter:n], out[i][n-quarter:], short[i][quarter:])
		}
	}
	if extra != nil && first && (s.mode != modeSpeech || s.switched) {
		for i := range out {
			copy(out[i][:quarter], short[i])
			fade(out[i][quarter:2*quarter], short[i][quarter:], out[i][quarter:])
		}
	}
	if change {
		for i := range out {
			if n >= halfway {
				copy(out[i][:quarter], fading[i])
				fade(out[i][quarter:2*quarter], fading[i][quarter:], out[i][quarter:])
			} else {
				fade(out[i][:quarter], fading[i], out[i])
			}
		}
	}
	if len(data) <= 1 {
		s.check = 0
	} else {
		s.check ^= check
	}
	s.mode = mode
	s.switched = extra != nil && !first
	return failed
}

// fade goes from a to b.
func fade(dst, a, b []float32) {
	for i := range dst {
		w := window[i] * window[i]
		dst[i] = float32(w*b[i]) + float32((1-w)*a[i])
	}
}

// snapshot is the state of a stream after a frame of the transform codec.
type snapshot struct {
	ok       bool
	switched bool
	celt     celtState
	mem      [2][history + shortBlock/2]float32
}

func (s *stream) save(t *snapshot) {
	m := s.music
	t.ok = s.mode == modeMusic && m.kind == frameNormal
	t.switched = s.switched
	t.celt = m.celtState
	// A loss sets these before it uses them.
	t.celt.background = [2][bandCount]float32{} // see record
	t.celt.period, t.celt.decay, t.celt.predictor = 0, [2]float32{}, [2][predictorOrder]float32{}
	for i := range s.channels {
		copy(t.mem[i][:], m.mem[i][m.at-history:])
	}
}

// same reports if two streams go on in the same way, down to the last bit.
func (t *snapshot) same(o *snapshot) bool {
	if !t.ok || !o.ok || t.switched != o.switched || t.celt != o.celt {
		return false
	}
	for j := range t.mem {
		for i, v := range &t.mem[j] {
			if math.Float32bits(v) != math.Float32bits(o.mem[j][i]) {
				return false
			}
		}
	}
	for i, v := range t.celt.low {
		if math.Float32bits(v) != math.Float32bits(o.celt.low[i]) {
			return false
		}
	}
	return true
}

// plain reports if all frames of a packet are normal ones of the transform codec.
func (d *Decoder) plain(b []byte) bool {
	var p packet
	for i := range d.streams {
		rest, err := p.parse(b, i < len(d.streams)-1)
		if err != nil || p.mode != modeMusic {
			return false
		}
		for _, f := range p.frames {
			if len(f) <= 1 {
				return false
			}
		}
		b = rest
	}
	return true
}
