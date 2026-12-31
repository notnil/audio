package vorbis

import (
	"encoding/binary"
	"fmt"
	mathbits "math/bits"
	"slices"

	"github.com/notnil/audio"
)

// Config describes a stream. It comes from the header of a file.
type Config struct {
	SampleRate int
	Channels   int

	// Headers are the three packets at the start of each stream: identification,
	// comments and setup.
	Headers [3][]byte

	sizes     [2]int // how many lines short and long blocks have
	codebooks []codebook
	floors    []floor
	residues  []residue
	mappings  []mapping
	modes     []mode
}

type mode struct {
	long    int // 1 for long blocks
	mapping *mapping
}

// mapping says how channels are encoded.
type mapping struct {
	pairs []pair
	mux   []uint8 // the part of each channel
	parts []part
	list  [][]int // the channels of each part
}

// pair is two channels that are stored as magnitude and angle.
type pair struct{ magnitude, angle int }

type part struct {
	floor   floor
	residue *residue
}

func formatError(s string) error { return &audio.FormatError{Format: "vorbis", Reason: s} }

// ParseConfig reads the private data that Matroska and WebM files have for a track: the three
// headers, with their lengths before them.
func ParseConfig(b []byte) (*Config, error) {
	short := formatError("short header")
	if len(b) < 3 || b[0] != 2 {
		return nil, short
	}
	b = b[1:]
	var sizes [2]int
	for i := range sizes {
		for {
			if len(b) == 0 {
				return nil, short
			}
			v := b[0]
			b = b[1:]
			sizes[i] += int(v)
			if v != 255 {
				break
			}
		}
	}
	if len(b) < sizes[0]+sizes[1] {
		return nil, short
	}
	return NewConfig(b[:sizes[0]], b[sizes[0]:][:sizes[1]], b[sizes[0]+sizes[1]:])
}

// Append adds the data that ParseConfig reads to b.
func (c *Config) Append(b []byte) []byte {
	b = append(b, 2)
	for _, h := range c.Headers[:2] {
		n := len(h)
		for ; n >= 255; n -= 255 {
			b = append(b, 255)
		}
		b = append(b, byte(n))
	}
	for _, h := range c.Headers {
		b = append(b, h...)
	}
	return b
}

func isHeader(b []byte, kind byte) bool {
	return len(b) >= 7 && b[0] == kind && string(b[1:7]) == "vorbis"
}

// NewConfig reads the three packets that every stream starts with.
func NewConfig(identification, comments, setup []byte) (*Config, error) {
	c := &Config{Headers: [3][]byte{slices.Clone(identification), slices.Clone(comments), slices.Clone(setup)}}
	b := identification
	if !isHeader(b, 1) || len(b) < 30 {
		return nil, formatError("no header")
	}
	if v := binary.LittleEndian.Uint32(b[7:]); v != 0 {
		return nil, fmt.Errorf("vorbis: %w: version %d", audio.ErrUnsupported, v)
	}
	c.Channels = int(b[11])
	c.SampleRate = int(min(binary.LittleEndian.Uint32(b[12:]), 1<<31-1))
	a, z := b[28]&15, b[28]>>4
	if a < 6 || z > 13 || a > z {
		return nil, formatError("bad sizes of blocks")
	}
	c.sizes = [2]int{1 << (a - 1), 1 << (z - 1)}
	if c.Channels == 0 || c.SampleRate == 0 || b[29]&1 == 0 {
		return nil, formatError("bad header")
	}
	if !isHeader(setup, 5) {
		return nil, formatError("no setup header")
	}
	if err := c.parse(&bits{b: setup[7:]}); err != nil {
		return nil, err
	}
	return c, nil
}

// parse reads the setup.
func (c *Config) parse(r *bits) error {
	bad := formatError("bad setup")
	budget := maxValues
	c.codebooks = make([]codebook, r.read(8)+1)
	for i := range c.codebooks {
		if err := c.codebooks[i].parse(r, &budget); err != nil {
			return err
		}
	}
	for range r.read(6) + 1 {
		if r.read(16) != 0 {
			return bad
		}
	}
	c.floors = make([]floor, r.read(6)+1)
	for i := range c.floors {
		var err error
		switch r.read(16) {
		case 0:
			c.floors[i], err = c.parseSpectral(r)
		case 1:
			c.floors[i], err = c.parseLines(r)
		default:
			err = bad
		}
		if err != nil {
			return err
		}
	}
	c.residues = make([]residue, r.read(6)+1)
	for i := range c.residues {
		if err := c.residues[i].parse(r, c); err != nil {
			return err
		}
	}
	c.mappings = make([]mapping, r.read(6)+1)
	for i := range c.mappings {
		m := &c.mappings[i]
		if r.read(16) != 0 {
			return bad
		}
		parts := 1
		if r.flag() {
			parts = int(r.read(4)) + 1
		}
		if r.flag() {
			width := mathbits.Len(uint(c.Channels - 1))
			m.pairs = make([]pair, r.read(8)+1)
			for i := range m.pairs {
				p := pair{int(r.read(width)), int(r.read(width))}
				if p.magnitude == p.angle || max(p.magnitude, p.angle) >= c.Channels {
					return bad
				}
				m.pairs[i] = p
			}
		}
		if r.read(2) != 0 {
			return bad
		}
		m.mux = make([]uint8, c.Channels)
		m.list = make([][]int, parts)
		for i := range m.mux {
			if parts > 1 {
				m.mux[i] = uint8(r.read(4))
			}
			if int(m.mux[i]) >= parts {
				return bad
			}
			m.list[m.mux[i]] = append(m.list[m.mux[i]], i)
		}
		for range parts {
			r.read(8)
			f, x := int(r.read(8)), int(r.read(8))
			if f >= len(c.floors) || x >= len(c.residues) {
				return bad
			}
			m.parts = append(m.parts, part{c.floors[f], &c.residues[x]})
		}
	}
	c.modes = make([]mode, r.read(6)+1)
	for i := range c.modes {
		long := int(r.read(1))
		if r.read(32) != 0 { // the window and the transform
			return bad
		}
		m := int(r.read(8))
		if m >= len(c.mappings) {
			return bad
		}
		c.modes[i] = mode{long, &c.mappings[m]}
	}
	if !r.flag() || r.over() {
		return bad
	}
	return nil
}

const (
	fl  = audio.FrontLeft
	fr  = audio.FrontRight
	fc  = audio.FrontCenter
	lfe = audio.LowFrequency
	bl  = audio.BackLeft
	br  = audio.BackRight
	bc  = audio.BackCenter
	sl  = audio.SideLeft
	sr  = audio.SideRight
)

// speakers has the order of channels in streams.
var speakers = [9][]audio.Layout{
	1: {fc},
	2: {fl, fr},
	3: {fl, fc, fr},
	4: {fl, fr, bl, br},
	5: {fl, fc, fr, bl, br},
	6: {fl, fc, fr, bl, br, lfe},
	7: {fl, fc, fr, sl, sr, bc, lfe},
	8: {fl, fc, fr, sl, sr, bl, br, lfe},
}

// format returns the format of the output, and which channel of it each one of the stream is.
func (c *Config) format() (audio.Format, []int) {
	f := audio.Format{SampleRate: c.SampleRate, Channels: c.Channels}
	to := make([]int, c.Channels)
	for i := range to {
		to[i] = i
	}
	if c.Channels > 8 {
		return f, to
	}
	for _, s := range speakers[c.Channels] {
		f.Layout |= s
	}
	for i, s := range speakers[c.Channels] {
		to[i] = f.Layout.Index(s)
	}
	if f.Layout == audio.DefaultLayout(f.Channels) {
		f.Layout = 0
	}
	return f, to
}
