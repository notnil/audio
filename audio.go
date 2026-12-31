// Package audio has the types that the audio codecs of this module share:
// buffers of samples, their formats, and the interfaces to read and write files.
//
// Open reads any file whose package the program imports:
//
//	import (
//		"github.com/notnil/audio"
//		_ "github.com/notnil/audio/flac"
//		_ "github.com/notnil/audio/wav"
//	)
//
//	r, err := audio.Open(file)
//	for {
//		b, err := r.Next()
//		if err == io.EOF {
//			break
//		}
//		...
//	}
//
// Package pcm turns buffers into the bytes that sound devices take, and package
// resample changes the sample rate.
package audio

import (
	"errors"
	"fmt"
	"math/bits"
	"time"
)

// Format describes samples.
type Format struct {
	// SampleRate is the number of samples per second in each channel.
	SampleRate int

	Channels int

	// Layout says which speaker each channel is for. Zero stands for
	// DefaultLayout(Channels).
	Layout Layout

	// Bits is the size of integer samples, from 1 to 32, or zero for floating
	// point samples.
	Bits int
}

// Float reports if the samples are floating point numbers.
func (f Format) Float() bool { return f.Bits == 0 }

// Speakers returns the layout, or the default one if it is not set.
func (f Format) Speakers() Layout {
	if f.Layout != 0 {
		return f.Layout
	}
	return DefaultLayout(f.Channels)
}

// Duration returns how long a number of samples per channel lasts.
func (f Format) Duration(samples int64) time.Duration {
	if f.SampleRate <= 0 {
		return 0
	}
	rate := int64(f.SampleRate)
	return time.Duration(samples/rate)*time.Second +
		time.Duration(samples%rate*int64(time.Second)/rate)
}

// Samples returns how many samples per channel start in a duration.
func (f Format) Samples(d time.Duration) int64 {
	rate := int64(f.SampleRate)
	return int64(d/time.Second)*rate + int64(d%time.Second)*rate/int64(time.Second)
}

// Validate reports formats that make no sense.
func (f Format) Validate() error {
	switch {
	case f.SampleRate <= 0:
		return fmt.Errorf("audio: bad sample rate %d", f.SampleRate)
	case f.Channels <= 0:
		return fmt.Errorf("audio: bad number of channels %d", f.Channels)
	case f.Bits < 0 || f.Bits > 32:
		return fmt.Errorf("audio: bad sample size of %d bits", f.Bits)
	case f.Layout != 0 && f.Layout.Channels() != f.Channels:
		return fmt.Errorf("audio: the layout has %d speakers for %d channels", f.Layout.Channels(), f.Channels)
	}
	return nil
}

// Layout is a set of speakers, with the bits that WAV files use. Channels are
// always in the order of the bits, whatever order a codec stores them in.
type Layout uint32

// Speakers.
const (
	FrontLeft Layout = 1 << iota
	FrontRight
	FrontCenter
	LowFrequency
	BackLeft
	BackRight
	FrontLeftOfCenter
	FrontRightOfCenter
	BackCenter
	SideLeft
	SideRight
	TopCenter
	TopFrontLeft
	TopFrontCenter
	TopFrontRight
	TopBackLeft
	TopBackCenter
	TopBackRight
)

// Common layouts.
const (
	Mono       = FrontCenter
	Stereo     = FrontLeft | FrontRight
	Surround30 = Stereo | FrontCenter
	Quad       = Stereo | BackLeft | BackRight
	Surround50 = Surround30 | SideLeft | SideRight
	Surround51 = Surround50 | LowFrequency
	Surround61 = Surround51 | BackCenter
	Surround71 = Surround51 | BackLeft | BackRight
)

// Channels returns the number of speakers.
func (l Layout) Channels() int { return bits.OnesCount32(uint32(l)) }

// Index returns the channel of a speaker, or -1 if the layout does not have it.
func (l Layout) Index(speaker Layout) int {
	if speaker.Channels() != 1 || l&speaker == 0 {
		return -1
	}
	return bits.OnesCount32(uint32(l & (speaker - 1)))
}

// DefaultLayout returns the usual layout for a number of channels, or zero if
// there is none.
func DefaultLayout(channels int) Layout {
	if channels < 1 || channels > 8 {
		return 0
	}
	return [...]Layout{Mono, Stereo, Surround30, Quad, Surround50, Surround51, Surround61, Surround71}[channels-1]
}

// Buffer holds a piece of audio. Each channel has its own slice, and all of them
// have the same length. Int is used if Format.Bits is set and Float otherwise.
type Buffer struct {
	Format

	// Int has samples from -1<<(Bits-1) to 1<<(Bits-1)-1.
	Int [][]int32

	// Float has samples whose full scale is from -1 to 1. They may exceed it.
	Float [][]float32

	// Pos is the position of the first sample in the file, in samples per
	// channel. Encoders ignore it.
	Pos int64
}

// NewBuffer returns a silent buffer with n samples in each channel.
func NewBuffer(f Format, n int) *Buffer {
	b := new(Buffer)
	b.Reset(f, n)
	for _, s := range b.Int {
		clear(s)
	}
	for _, s := range b.Float {
		clear(s)
	}
	return b
}

// Reset sets the format and length of a buffer. It keeps the memory if that is
// large enough, and then the samples have undefined values.
func (b *Buffer) Reset(f Format, n int) {
	b.Format, b.Pos = f, 0
	if f.Float() {
		b.Int, b.Float = b.Int[:0], resize(b.Float, f.Channels, n)
	} else {
		b.Int, b.Float = resize(b.Int, f.Channels, n), b.Float[:0]
	}
}

func resize[T any](s [][]T, channels, n int) [][]T {
	if cap(s) < channels {
		s = append(s[:cap(s)], make([][]T, channels-cap(s))...)
	}
	s = s[:channels]
	for i := range s {
		if cap(s[i]) < n {
			s[i] = make([]T, n)
		}
		s[i] = s[i][:n]
	}
	return s
}

// Len returns the number of samples in each channel.
func (b *Buffer) Len() int {
	switch {
	case len(b.Int) > 0 && b.Bits != 0:
		return len(b.Int[0])
	case len(b.Float) > 0 && b.Bits == 0:
		return len(b.Float[0])
	}
	return 0
}

// Validate reports buffers whose samples do not fit their format.
func (b *Buffer) Validate() error {
	if err := b.Format.Validate(); err != nil {
		return err
	}
	n := b.Len()
	ok := len(b.Int) == b.Channels
	if b.Bits == 0 {
		ok = len(b.Float) == b.Channels
		for _, s := range b.Float {
			ok = ok && len(s) == n
		}
	} else {
		for _, s := range b.Int {
			ok = ok && len(s) == n
		}
	}
	if !ok {
		return errors.New("audio: the samples of a buffer do not match its format")
	}
	return nil
}

// Slice returns the samples from lo to hi. It shares their memory.
func (b *Buffer) Slice(lo, hi int) *Buffer {
	s := &Buffer{Format: b.Format, Pos: b.Pos + int64(lo)}
	if b.Bits == 0 {
		s.Float = make([][]float32, len(b.Float))
		for i, c := range b.Float {
			s.Float[i] = c[lo:hi:hi]
		}
		return s
	}
	s.Int = make([][]int32, len(b.Int))
	for i, c := range b.Int {
		s.Int[i] = c[lo:hi:hi]
	}
	return s
}

// Clone returns a copy with its own memory.
func (b *Buffer) Clone() *Buffer {
	c := &Buffer{Format: b.Format, Pos: b.Pos}
	c.Append(b)
	return c
}

// Append adds the samples of o, which must have the same number of channels and
// the same kind of samples.
func (b *Buffer) Append(o *Buffer) {
	if b.Bits == 0 {
		if len(b.Float) == 0 {
			b.Float = make([][]float32, len(o.Float))
		}
		for i := range b.Float {
			b.Float[i] = append(b.Float[i], o.Float[i]...)
		}
		return
	}
	if len(b.Int) == 0 {
		b.Int = make([][]int32, len(o.Int))
	}
	for i := range b.Int {
		b.Int[i] = append(b.Int[i], o.Int[i]...)
	}
}

// Reader reads the audio of a file.
type Reader interface {
	// Format returns the format of the file. The few files whose format changes
	// on the way have the current one in each buffer.
	Format() Format

	// Len returns the number of samples per channel, or -1 if the file does not
	// say.
	Len() int64

	// Next returns the next samples, or io.EOF after the last ones. The buffer
	// belongs to the caller until the next call, which may use it again.
	//
	// A *FormatError reports damage. The next call continues behind it if that
	// is possible; Pos of the buffer then tells how much is missing.
	Next() (*Buffer, error)

	// SeekTo makes Next continue at a sample. It needs an io.Seeker.
	SeekTo(sample int64) error

	// Metadata returns the tags and pictures of the file, never nil.
	Metadata() *Metadata
}

// Writer writes audio to a file.
type Writer interface {
	// Write adds the samples of a buffer. Its length can be anything. The writer
	// does not keep the buffer.
	Write(b *Buffer) error

	// Close completes the file. It does not close the writer underneath.
	Close() error
}

// Metadata describes a recording.
type Metadata struct {
	// Tags have the names that Vorbis comments use, such as TITLE, ARTIST, ALBUM,
	// DATE and TRACKNUMBER, in upper case. A name can occur several times.
	Tags []Tag

	Pictures []Picture
}

// Tag is a named text.
type Tag struct{ Name, Value string }

// Picture is an image file, such as the cover of an album.
type Picture struct {
	// Type is what the picture shows, with the numbers that ID3 and FLAC use: 3
	// is the front cover, 4 the back cover.
	Type        int
	MIME        string
	Description string

	// Width, Height and Depth, the bits per pixel, are zero if not known.
	Width, Height, Depth int

	Data []byte
}

// Get returns the first value of a tag, or an empty string. The name must be in
// upper case.
func (m *Metadata) Get(name string) string {
	for _, t := range m.Tags {
		if t.Name == name {
			return t.Value
		}
	}
	return ""
}

// ErrUnsupported is wrapped by errors about features of a format that this
// module does not implement.
var ErrUnsupported = errors.New("unsupported feature")

// ErrNotSeekable is returned by SeekTo if the file is a stream.
var ErrNotSeekable = errors.New("audio: the source cannot seek")

// FormatError reports data that breaks the rules of its format.
type FormatError struct {
	Format string
	Reason string
}

func (e *FormatError) Error() string { return e.Format + ": " + e.Reason }
