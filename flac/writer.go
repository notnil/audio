package flac

import (
	"crypto/md5"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"io"
	"math"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
)

// Options changes how a file is written.
type Options struct {
	// Effort goes from 1, the fastest, to 9, the smallest files. The default is
	// 5. It does not change the sound, as that is always exact.
	Effort int

	// Workers is the number of blocks to compress at once. The default is the
	// number of CPUs. The output does not depend on it.
	Workers int

	// Samples is the number of samples per channel, if it is known beforehand.
	// The start of the file then has it even if the output cannot seek, and there
	// is a table that helps players to seek.
	Samples int64

	// Metadata has the tags and pictures to store.
	Metadata *audio.Metadata

	// Ogg puts the frames into an Ogg file, as for broadcasts. Its name should end in .oga.
	Ogg bool
}

// Writer compresses a file. It implements audio.Writer. It works on several
// blocks at once, but only during calls of its methods.
type Writer struct {
	w      io.Writer
	seeker io.WriteSeeker // or nil
	base   int64          // position of the file in the output
	ogg    *oggSink       // or nil
	info   StreamInfo
	block  int
	expect int64 // Options.Samples

	workers  int
	encoders []encoder
	pending  [][]int32 // samples that are not compressed yet
	total    int64     // number of samples before them
	groups   []group
	hash     hash.Hash
	raw      []byte

	points  []seekPoint
	table   int64 // position of the seek table
	written int64 // bytes of frames
	sizes   group

	finished bool
	err      error
}

// group is one or more compressed frames.
type group struct {
	b                  []byte
	minBlock, maxBlock int
	minFrame, maxFrame int
	frames             []frameEnd
}

// frameEnd is where a frame ends in its group, and its number of samples.
type frameEnd struct{ at, block int }

// add counts a frame. The last one of a file does not count for the smallest
// block.
func (g *group) add(b []byte, block int) {
	g.b = append(g.b, b...)
	g.frames = append(g.frames, frameEnd{len(g.b), block})
	g.minBlock, g.maxBlock = min(g.minBlock, block), max(g.maxBlock, block)
	g.minFrame, g.maxFrame = min(g.minFrame, len(b)), max(g.maxFrame, len(b))
}

func (g *group) reset() {
	*g = group{b: g.b[:0], frames: g.frames[:0], minBlock: math.MaxInt, minFrame: math.MaxInt}
}

// seekInterval is the number of seconds between points in the seek table.
const seekInterval = 10

// NewWriter writes the start of a file. If w is an io.WriteSeeker, Close completes
// it with the number of samples and their check sum. Otherwise these stay
// unknown, which is allowed.
//
// The samples must be integers with 4 to 32 bits. Use audio.Convert for others.
func NewWriter(w io.Writer, f audio.Format, o *Options) (*Writer, error) {
	if err := f.Validate(); err != nil {
		return nil, err
	}
	if o == nil {
		o = &Options{}
	}
	effort := o.Effort
	if effort == 0 {
		effort = 5
	}
	switch {
	case f.Float():
		return nil, errors.New("flac: files cannot have floating point samples")
	case f.Bits < 4:
		return nil, fmt.Errorf("flac: files cannot have samples of %d bits", f.Bits)
	case f.Channels > 8:
		return nil, fmt.Errorf("flac: files cannot have %d channels", f.Channels)
	case f.SampleRate >= 1<<20:
		return nil, fmt.Errorf("flac: files cannot have %d samples per second", f.SampleRate)
	case effort < 1 || effort > 9:
		return nil, fmt.Errorf("flac: bad effort %d", effort)
	}
	d := &Writer{w: w, workers: par.Workers(o.Workers), hash: md5.New(), expect: o.Samples}
	if s, ok := w.(io.WriteSeeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, d.base = s, pos
		}
	}
	d.info.Format = f
	d.block = blockSize(effort, f.SampleRate)
	d.info.MinBlock, d.info.MaxBlock = d.block, d.block
	if efforts[effort].split {
		d.info.MinBlock = smallestBlock
	}
	if o.Samples > 0 {
		d.info.Samples = o.Samples
	}
	d.encoders = make([]encoder, d.workers)
	for i := range d.encoders {
		d.encoders[i].settings = settingsFor(effort, f.SampleRate)
	}
	d.pending = make([][]int32, f.Channels)

	if o.Ogg {
		d.ogg = newOggSink(w)
	}
	head := append([]byte("fLaC"), 0, 0, 0, infoSize)
	head = d.info.append(head)
	if d.seeker != nil && d.ogg == nil && o.Samples > 0 {
		if n := min(o.Samples/(seekInterval*int64(f.SampleRate)), 1<<15); n > 0 {
			head = appendBlockHeader(head, blockSeekTable, int(18*n))
			d.table = int64(len(head))
			for range n {
				head = append(head, "\xff\xff\xff\xff\xff\xff\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00"...)
			}
			d.points = make([]seekPoint, 0, n)
		}
	}
	var meta audio.Metadata
	if o.Metadata != nil {
		meta = *o.Metadata
	}
	meta.Tags = slices.DeleteFunc(slices.Clone(meta.Tags), func(t audio.Tag) bool { return t.Name == layoutTag })
	if l := f.Speakers(); l != 0 && l != audio.DefaultLayout(f.Channels) {
		meta.Tags = append(meta.Tags, audio.Tag{Name: layoutTag, Value: fmt.Sprintf("0x%04X", uint32(l))})
	}
	if d.ogg != nil {
		return d, d.ogg.start(&d.info, &meta)
	}
	for i := range meta.Pictures {
		head = appendPicture(head, &meta.Pictures[i])
	}
	last := len(head)
	head = appendComment(head, meta.Tags)
	head[last] |= 0x80
	if _, err := w.Write(head); err != nil {
		return nil, err
	}
	return d, nil
}

// Write adds the samples of a buffer. It must have the format of the file.
func (d *Writer) Write(b *audio.Buffer) error {
	if d.err != nil {
		return d.err
	}
	if d.finished {
		return errors.New("flac: write after Close")
	}
	if err := b.Validate(); err != nil {
		return err
	}
	if b.Channels != d.info.Channels || b.SampleRate != d.info.SampleRate || b.Bits != d.info.Bits {
		return fmt.Errorf("flac: %d channels with %d bits at %d Hz in a file with %d channels with %d bits at %d Hz",
			b.Channels, b.Bits, b.SampleRate, d.info.Channels, d.info.Bits, d.info.SampleRate)
	}
	// One worker is fastest if the samples stay in its cache.
	batch := d.block
	if d.workers > 1 {
		batch *= 8 * d.workers
	}
	for lo, n := 0, b.Len(); lo < n; {
		hi := min(n, lo+batch-len(d.pending[0]))
		for c, s := range b.Int {
			d.pending[c] = append(d.pending[c], s[lo:hi]...)
		}
		lo = hi
		if len(d.pending[0]) == batch {
			if d.err = d.compress(); d.err != nil {
				return d.err
			}
		}
	}
	return nil
}

// compress writes all pending samples.
func (d *Writer) compress() error {
	n := len(d.pending[0])
	if n == 0 {
		return nil
	}
	count := (n + d.block - 1) / d.block
	for len(d.groups) < count {
		d.groups = append(d.groups, group{})
	}
	// The check sum of the samples is one more task. It is the first one as it
	// takes the longest.
	par.EachWorker(count+1, d.workers, func(worker, i int) {
		if i == 0 {
			d.addHash()
			return
		}
		i--
		var channels [8][]int32
		x := channels[:len(d.pending)]
		lo, hi := i*d.block, min((i+1)*d.block, n)
		for c, s := range d.pending {
			x[c] = s[lo:hi]
		}
		d.groups[i].reset()
		d.encoders[worker].block(&d.groups[i], x, &d.info.Format, d.total+int64(lo), d.block)
	})
	for i := range d.encoders {
		if d.encoders[i].tooLarge {
			return fmt.Errorf("flac: samples do not fit %d bits", d.info.Bits)
		}
	}
	for i := range d.groups[:count] {
		g := &d.groups[i]
		start := d.total + int64(i*d.block)
		if next := int64(len(d.points)+1) * seekInterval * int64(d.info.SampleRate); len(d.points) < cap(d.points) &&
			start+int64(d.block) > next {
			d.points = append(d.points, seekPoint{start, d.written})
		}
		if d.ogg != nil {
			if err := d.ogg.write(g, d.info.SampleRate); err != nil {
				return err
			}
		} else if _, err := d.w.Write(g.b); err != nil {
			return err
		}
		if d.written == 0 {
			d.sizes = *g
			d.sizes.b, d.sizes.frames = nil, nil
		}
		d.written += int64(len(g.b))
		d.sizes.minFrame = min(d.sizes.minFrame, g.minFrame)
		d.sizes.maxFrame = max(d.sizes.maxFrame, g.maxFrame)
		d.sizes.minBlock = min(d.sizes.minBlock, g.minBlock)
		d.sizes.maxBlock = max(d.sizes.maxBlock, g.maxBlock)
	}
	d.total += int64(n)
	for c := range d.pending {
		d.pending[c] = d.pending[c][:0]
	}
	return nil
}

func (d *Writer) addHash() {
	b := audio.Buffer{Format: d.info.Format, Int: d.pending}
	// Parts that fit the cache are faster.
	const step = 4096
	for lo, n := 0, b.Len(); lo < n; lo += step {
		var channels [8][]int32
		part := audio.Buffer{Format: d.info.Format, Int: channels[:len(d.pending)]}
		for c, s := range d.pending {
			part.Int[c] = s[lo:min(lo+step, n)]
		}
		d.raw = appendRaw(d.raw[:0], &part)
		d.hash.Write(d.raw)
	}
}

// Close completes the file. It does not close the writer underneath.
func (d *Writer) Close() error {
	if d.finished || d.err != nil {
		return d.err
	}
	d.finished = true
	d.err = d.finish()
	return d.err
}

func (d *Writer) finish() error {
	if err := d.compress(); err != nil {
		return err
	}
	if d.ogg != nil {
		if err := d.ogg.pages.Flush(true); err != nil {
			return err
		}
	}
	if d.seeker == nil {
		if d.expect > 0 && d.expect != d.total {
			return fmt.Errorf("flac: %d samples, but the start of the file says %d", d.total, d.expect)
		}
		return nil
	}
	d.info.Samples = d.total
	if d.written > 0 {
		d.info.MinFrame, d.info.MaxFrame = d.sizes.minFrame, d.sizes.maxFrame
		if d.encoders[0].split {
			d.info.MinBlock, d.info.MaxBlock = max(d.sizes.minBlock, 16), max(d.sizes.maxBlock, 16)
		}
	}
	d.hash.Sum(d.info.MD5[:0])
	end, err := d.seeker.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	if d.ogg != nil {
		if _, err := d.seeker.Seek(d.base, io.SeekStart); err != nil {
			return err
		}
		// The first page has nothing else.
		if err := newOggSink(d.w).first(&d.info, d.ogg.headers); err != nil {
			return err
		}
		_, err = d.seeker.Seek(end, io.SeekStart)
		return err
	}
	if _, err := d.seeker.Seek(d.base+8, io.SeekStart); err != nil {
		return err
	}
	if _, err := d.seeker.Write(d.info.append(nil)); err != nil {
		return err
	}
	if len(d.points) > 0 {
		var b []byte
		for _, p := range d.points {
			b = binary.BigEndian.AppendUint64(b, uint64(p.sample))
			b = binary.BigEndian.AppendUint64(b, uint64(p.offset))
			b = binary.BigEndian.AppendUint16(b, uint16(d.block))
		}
		if _, err := d.seeker.Seek(d.base+d.table, io.SeekStart); err != nil {
			return err
		}
		if _, err := d.seeker.Write(b); err != nil {
			return err
		}
	}
	_, err = d.seeker.Seek(end, io.SeekStart)
	return err
}

// Encode writes a buffer as a complete file.
func Encode(w io.Writer, b *audio.Buffer, o *Options) error {
	var opts Options
	if o != nil {
		opts = *o
	}
	opts.Samples = int64(b.Len())
	// The start of the file depends on what follows, so it needs an output that
	// can seek.
	var file memory
	d, err := NewWriter(&file, b.Format, &opts)
	if err != nil {
		return err
	}
	if err := d.Write(b); err != nil {
		return err
	}
	if err := d.Close(); err != nil {
		return err
	}
	_, err = w.Write(file.b)
	return err
}

// memory is a file in memory.
type memory struct {
	b   []byte
	pos int
}

func (m *memory) Write(p []byte) (int, error) {
	n := copy(m.b[m.pos:], p)
	m.b = append(m.b, p[n:]...)
	m.pos += len(p)
	return len(p), nil
}

func (m *memory) Seek(offset int64, whence int) (int64, error) {
	if whence == io.SeekCurrent {
		offset += int64(m.pos)
	}
	m.pos = int(offset)
	return offset, nil
}
