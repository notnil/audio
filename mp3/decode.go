package mp3

import (
	"github.com/notnil/audio"
)

// maxBack is how far the data of a frame can begin before the frame, in bytes.
const maxBack = 511

// Decoder decodes single frames, as MP4 and Matroska files have them.
type Decoder struct {
	state  state
	main   []byte // the data of frames before, and that of this one
	format audio.Format
	out    audio.Buffer
}

// NewDecoder returns a decoder. The format comes from the first frame.
func NewDecoder() *Decoder {
	d := new(Decoder)
	d.state.reset()
	return d
}

// Format returns the format of the last frame.
func (d *Decoder) Format() audio.Format { return d.format }

// Reset forgets the frames before.
func (d *Decoder) Reset() {
	d.state.reset()
	d.main = d.main[:0]
}

// Decode decodes a frame. The buffer is valid until the next call. The first frame after a
// Reset can need data from those before. It is silent then.
func (d *Decoder) Decode(frame []byte) (*audio.Buffer, error) {
	h, ok := parseHeader(frame)
	if !ok {
		return nil, errHeader
	}
	if h.bitrate > 0 && len(frame) < h.size || len(frame) < h.bodyAt() {
		return nil, errDamaged
	}
	if h.bitrate > 0 {
		frame = frame[:h.size]
	}
	d.format = h.format()
	d.out.Reset(d.format, h.samples())
	f := piece{header: h}
	err := f.parse(frame)
	keep := min(len(d.main), maxBack)
	d.main = append(d.main[:0], d.main[len(d.main)-keep:]...)
	f.from = len(d.main) - f.side.back
	f.missing = f.from < 0
	d.main = append(d.main, frame[f.body:]...)
	f.to = len(d.main)
	d.main = append(d.main, make([]byte, padding)...)
	if e := d.state.decode(&f, d.main, d.out.Float); err == nil {
		err = e
	}
	d.main = d.main[:f.to]
	if err != nil {
		return nil, err
	}
	return &d.out, nil
}

func (h *header) format() audio.Format {
	return audio.Format{SampleRate: h.sampleRate(), Channels: h.channels}
}

// piece is what is known about a frame before it is decoded.
type piece struct {
	header   header
	side     side
	body     int // where the main data begins in the frame
	from, to int // the main data, together with that of other frames
	bad      bool
	missing  bool // some of the data was in frames that are lost, which is no error

	// for Reader
	pos  int64
	lost bool // damaged data came before it
	err  error
}

// parse reads the side information.
func (f *piece) parse(frame []byte) error {
	h := &f.header
	f.body = h.bodyAt()
	if h.layer != 3 {
		return nil
	}
	n := h.sideSize()
	if len(frame) < f.body+n {
		f.bad = true
		f.body = len(frame)
		return errDamaged
	}
	var data [32 + padding]byte
	copy(data[:], frame[f.body:][:n])
	f.body += n
	if err := f.side.read(h, &bits{data: data[:]}); err != nil {
		f.bad = true
		return err
	}
	return nil
}

// state is what decoding needs from the frames before.
type state struct {
	channels [2]channel
	x        [2][lines]float32
	sub      samples
	unused   audio.Buffer
}

func (s *state) reset() {
	for i := range s.channels {
		s.channels[i] = channel{quiet: [4]bool{true, true, true, true}}
	}
}

// decode writes the samples of a frame. Out has silence or what is left of the frames
// before if there is an error.
func (s *state) decode(f *piece, main []byte, out [][]float32) error {
	h := &f.header
	if h.layer != 3 {
		return s.decodeOld(f, main, out)
	}
	bad := f.bad || f.missing
	b := bits{data: main[:f.to+padding], pos: 8 * max(f.from, 0)}
	for i := range h.granules() {
		var tops [2]int
		row := &f.side.granules[i]
		for c := range h.channels {
			g, ch := &row[c], &s.channels[c]
			end := b.pos + g.bits
			if bad || end > 8*f.to {
				bad = true
				break
			}
			if i == 0 {
				ch.factors, ch.places = factors{}, factors{}
			}
			ch.factors.read(&b, h, g, c == 1 && h.joint && h.extension&1 != 0, &ch.places)
			if b.pos > end {
				bad = true
				break
			}
			tops[c] = g.spectrum(&b, end, h, &ch.factors, &s.x[c])
			b.pos = end
		}
		if bad {
			tops = [2]int{}
			for c := range h.channels {
				clear(s.x[c][:])
			}
		} else if h.channels == 2 && h.joint {
			top := max(tops[0], tops[1])
			switch {
			case h.extension&1 != 0:
				h.intensity(&s.x[0], &s.x[1], &row[1], &s.channels[1].places)
				tops = [2]int{lines, lines}
			case h.extension&2 != 0:
				both(s.x[0][:top], s.x[1][:top])
				tops = [2]int{top, top}
			}
		}
		for c := range h.channels {
			g := row[c]
			if bad {
				g = granule{}
			}
			fixed := 0
			if g.mixed {
				fixed = 2
				if h.version == 2 && h.rate == 2 {
					fixed = 4
				}
			}
			x, top := &s.x[c], tops[c]
			joints := 31
			if g.block == blockShort {
				g.layout.reorder(x)
				joints = fixed - 1
				if top > 0 {
					top = min(lines, top+3*(int(g.layout.starts[len(g.layout.starts)-1]))) // not known
				}
			}
			if joints > 0 && top > 0 {
				n := min(joints, (top+17)/18)
				smooth(x, n)
				top = min(lines, max(top, 18*n+8))
			}
			s.channels[c].transform(x, &g, top, fixed, &s.sub)
			s.channels[c].synthesize(&s.sub, 18, out[c][i*lines:][:lines])
		}
	}
	if bad && !f.missing {
		return errDamaged
	}
	return nil
}
