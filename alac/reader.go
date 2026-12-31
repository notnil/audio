package alac

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"

	"github.com/notnil/audio"
	"github.com/notnil/audio/internal/par"
)

func init() {
	audio.Register("alac", match, func(r io.Reader) (audio.Reader, error) { return NewReader(r) })
}

func match(head []byte) bool {
	// The first chunk always describes the samples.
	return len(head) >= 32 && string(head[:4]) == "caff" && string(head[8:12]) == "desc" && string(head[28:32]) == "alac"
}

const (
	maxMeta = 1 << 26 // bytes of a chunk without sound
	batch   = 1 << 15 // samples per channel for each worker
	unknown = -1
)

// Reader reads CAF files. It implements audio.Reader. With more than one worker it decodes several
// packets at once, but only during calls of its methods.
type Reader struct {
	// Workers is the number of goroutines. The default is the number of CPUs. The output does not
	// depend on it.
	Workers int

	src      io.Reader
	seeker   io.Seeker // or nil
	config   *Config
	metadata audio.Metadata
	start    int64   // of the first packet, if the source can seek
	size     int64   // of all packets
	offsets  []int64 // of each packet, and the end of the last one
	length   int64
	skip     int64 // samples before the sound

	packet   int   // the next one to read
	audible  int64 // leave out everything before this sample
	jobs     []job
	next     int
	ready    int
	decoders []*Decoder
	data     []byte
	err      error
}

type job struct {
	data []byte
	pos  int64
	out  audio.Buffer
	err  error
}

// NewReader reads the start of a CAF file with Apple Lossless. The table of its packets is often
// behind them, and then r must be an io.Seeker.
func NewReader(r io.Reader) (*Reader, error) {
	d := &Reader{src: r}
	base := int64(0)
	if s, ok := r.(io.Seeker); ok {
		if pos, err := s.Seek(0, io.SeekCurrent); err == nil {
			d.seeker, base = s, pos
		}
	}
	var head [8]byte
	if _, err := io.ReadFull(r, head[:]); err != nil {
		return nil, short(err, "not a CAF file")
	}
	if string(head[:4]) != "caff" {
		return nil, formatError("not a CAF file")
	}
	if v := binary.BigEndian.Uint16(head[4:]); v != 1 {
		return nil, fmt.Errorf("alac: %w: version %d of CAF", audio.ErrUnsupported, v)
	}
	at := base + 8
	var table, desc []byte
	found := false
	for !found || table == nil {
		var head [12]byte
		if _, err := io.ReadFull(r, head[:]); err != nil {
			if found {
				err = short(err, "no table of the packets")
			}
			return nil, short(err, "no packets")
		}
		at += 12
		kind, size := string(head[:4]), int64(binary.BigEndian.Uint64(head[4:]))
		if size < 0 && (kind != "data" || size != unknown) || size > math.MaxInt64-at {
			return nil, formatError("a chunk of %d bytes", size)
		}
		switch kind {
		case "desc", "kuki", "pakt", "info":
			body, err := chunk(r, size)
			if err != nil {
				return nil, err
			}
			switch kind {
			case "desc":
				if len(body) < 32 {
					return nil, formatError("the description is too short")
				}
				if string(body[8:12]) != "alac" {
					return nil, fmt.Errorf("alac: %w: CAF with %q", audio.ErrUnsupported, body[8:12])
				}
				desc = body
			case "kuki":
				if d.config, err = ParseConfig(body); err != nil {
					return nil, err
				}
			case "pakt":
				table = append([]byte{}, body...)
			case "info":
				d.parseInfo(body)
			}
		case "data":
			if _, err := io.CopyN(io.Discard, r, 4); err != nil {
				return nil, short(err, "no packets")
			}
			d.start, found = at+4, true
			if d.size = max(size-4, 0); size == unknown {
				d.size = unknown
			}
			if table != nil && d.config != nil {
				break
			}
			if d.seeker == nil {
				return nil, fmt.Errorf("alac: the table of the packets is at the end: %w", audio.ErrNotSeekable)
			}
			if size == unknown {
				return nil, formatError("no table of the packets")
			}
			if _, err := d.seeker.Seek(at+size, io.SeekStart); err != nil {
				return nil, err
			}
		default:
			if _, err := io.CopyN(io.Discard, r, size); err != nil {
				return nil, short(err, "the file ends in a chunk")
			}
		}
		at += max(size, 0)
	}
	if desc == nil || d.config == nil {
		return nil, formatError("no configuration")
	}
	if err := d.parseTable(table); err != nil {
		return nil, err
	}
	if d.seeker != nil {
		if _, err := d.seeker.Seek(d.start, io.SeekStart); err != nil {
			return nil, err
		}
	}
	return d, nil
}

func short(err error, reason string) error {
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		return formatError("%s", reason)
	}
	return err
}

func chunk(r io.Reader, size int64) ([]byte, error) {
	if size > maxMeta {
		return nil, formatError("a chunk of %d bytes is too large", size)
	}
	b, err := io.ReadAll(io.LimitReader(r, size))
	if err == nil && int64(len(b)) < size {
		err = formatError("the file ends in a chunk")
	}
	return b, err
}

// parseTable reads the sizes of all packets.
func (d *Reader) parseTable(b []byte) error {
	if len(b) < 24 {
		return formatError("the table of the packets is too short")
	}
	be := binary.BigEndian
	count, valid := be.Uint64(b), int64(be.Uint64(b[8:]))
	priming := int64(int32(be.Uint32(b[16:])))
	b = b[24:]
	if count > uint64(len(b)) || valid < 0 || priming < 0 {
		return formatError("%d packets with %d samples in a table of %d bytes", count, valid, len(b))
	}
	d.offsets = make([]int64, 1, count+1)
	at := int64(0)
	for range count {
		size := int64(0)
		for {
			if len(b) == 0 || size >= 1<<24 {
				return formatError("bad table of the packets")
			}
			c := b[0]
			b = b[1:]
			size = size<<7 | int64(c&127)
			if c < 128 {
				break
			}
		}
		at += size
		d.offsets = append(d.offsets, at)
	}
	if d.size != unknown && at > d.size {
		return formatError("%d bytes for packets with %d", d.size, at)
	}
	if most := int64(count) * int64(d.config.PacketSamples); priming > most || valid > most-priming {
		return formatError("%d samples in %d packets", valid, count)
	}
	d.length, d.skip = valid, priming
	return nil
}

// infoTags has the names of CAF for those that do not differ only in their case.
var infoTags = [...][2]string{
	{"track number", "TRACKNUMBER"},
	{"year", "DATE"},
	{"comments", "COMMENT"},
	{"encoding application", "ENCODER"},
}

func (d *Reader) parseInfo(b []byte) {
	if len(b) < 4 {
		return
	}
	for b = b[4:]; ; {
		name, rest, ok := bytes.Cut(b, []byte{0})
		value, after, ok2 := bytes.Cut(rest, []byte{0})
		if !ok || !ok2 {
			return
		}
		b = after
		tag := string(bytes.ToUpper(name))
		for _, t := range infoTags {
			if string(name) == t[0] {
				tag = t[1]
			}
		}
		if len(name) > 0 && len(value) > 0 {
			d.metadata.Tags = append(d.metadata.Tags, audio.Tag{Name: tag, Value: string(bytes.ToValidUTF8(value, []byte("\ufffd")))})
		}
	}
}

// Format returns the format of the samples.
func (d *Reader) Format() audio.Format { return d.config.Format() }

// Config describes the stream.
func (d *Reader) Config() *Config { return d.config }

// Len returns the number of samples per channel.
func (d *Reader) Len() int64 { return d.length }

// Metadata returns the tags.
func (d *Reader) Metadata() *audio.Metadata { return &d.metadata }

// Next returns the next samples, or io.EOF behind the last ones. After an *audio.FormatError, the
// next call goes on with the next packet.
func (d *Reader) Next() (*audio.Buffer, error) {
	for {
		if d.next == d.ready {
			if d.err != nil {
				return nil, d.err
			}
			d.read()
			continue
		}
		j := &d.jobs[d.next]
		d.next++
		if j.err != nil {
			return nil, j.err
		}
		lo := int(min(max(d.audible-j.pos, 0), int64(j.out.Len())))
		hi := int(min(max(d.length-j.pos, 0), int64(j.out.Len())))
		if lo >= hi {
			continue
		}
		j.out.Pos = j.pos
		if lo > 0 || hi < j.out.Len() {
			return j.out.Slice(lo, hi), nil
		}
		return &j.out, nil
	}
}

// read decodes the next packets.
func (d *Reader) read() {
	d.next, d.ready = 0, 0
	workers := par.Workers(d.Workers)
	n := 1
	if workers > 1 {
		n = max(1, batch*workers/d.config.PacketSamples)
	}
	size := int64(d.config.PacketSamples)
	n = int(min(int64(n), (d.length+d.skip+size-1)/size-int64(d.packet))) // others have no sound
	first := int64(d.packet)*size - d.skip
	if n <= 0 {
		d.err = io.EOF
		return
	}
	from := d.offsets[d.packet]
	// The table can lie, so let the memory grow with the data.
	total := int(d.offsets[d.packet+n] - from)
	d.data = d.data[:0]
	for len(d.data) < total {
		step := min(total-len(d.data), max(1<<20, len(d.data)))
		d.data = slices.Grow(d.data, step)
		m, err := io.ReadFull(d.src, d.data[len(d.data):len(d.data)+step])
		d.data = d.data[:len(d.data)+m]
		if err != nil {
			if d.err = err; err == io.EOF || err == io.ErrUnexpectedEOF {
				d.err = io.EOF
			}
			break
		}
	}
	for len(d.jobs) < n {
		d.jobs = append(d.jobs, job{})
	}
	for len(d.decoders) < min(workers, n) {
		d.decoders = append(d.decoders, newDecoder(d.config))
	}
	jobs := d.jobs[:n]
	for i := range jobs {
		j := &jobs[i]
		lo, hi := int(d.offsets[d.packet+i]-from), int(d.offsets[d.packet+i+1]-from)
		j.pos = first + int64(i*d.config.PacketSamples)
		j.data, j.err = nil, nil
		if hi > len(d.data) {
			jobs = jobs[:i]
			if d.err == io.EOF {
				j.err = formatError("the file ends in packet %d of %d", d.packet+i, len(d.offsets)-1)
				jobs = jobs[:i+1]
			}
			break
		}
		j.data = d.data[lo:hi]
	}
	par.EachWorker(len(jobs), workers, func(worker, i int) {
		if j := &jobs[i]; j.err == nil {
			j.err = d.decoders[worker].decode(&j.out, j.data)
		}
	})
	d.ready = len(jobs)
	d.packet += n
}

// SeekTo makes Next continue at a sample.
func (d *Reader) SeekTo(sample int64) error {
	if d.seeker == nil {
		return audio.ErrNotSeekable
	}
	if sample < 0 {
		return errors.New("alac: seeking to a negative position")
	}
	sample = min(sample, d.length)
	packet := min(int((sample+d.skip)/int64(d.config.PacketSamples)), len(d.offsets)-1)
	if _, err := d.seeker.Seek(d.start+d.offsets[packet], io.SeekStart); err != nil {
		return err
	}
	d.packet, d.audible, d.next, d.ready, d.err = packet, sample, 0, 0, nil
	return nil
}

// Decode reads a whole CAF file.
func Decode(r io.Reader) (*audio.Buffer, error) {
	d, err := NewReader(r)
	if err != nil {
		return nil, err
	}
	return audio.ReadAll(d)
}
