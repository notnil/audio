package audio

import (
	"bytes"
	"errors"
	"io"
	"slices"
	"sync"
)

type fileFormat struct {
	name  string
	match func(head []byte) bool
	open  func(io.Reader) (Reader, error)
}

var registry struct {
	sync.RWMutex
	formats []fileFormat
}

// headSize is how much of a file Open looks at.
const headSize = 64

// Register adds a format to those that Open recognizes. Match gets the first 64
// bytes of a file, or fewer if it is shorter.
func Register(name string, match func(head []byte) bool, open func(io.Reader) (Reader, error)) {
	registry.Lock()
	defer registry.Unlock()
	registry.formats = append(registry.formats, fileFormat{name, match, open})
}

// Open recognizes the format of a file and prepares to read it. The package of
// the format must be imported. If r is an io.Seeker, the reader can seek.
func Open(r io.Reader) (Reader, error) {
	head := make([]byte, headSize)
	n, err := io.ReadFull(r, head)
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, err
	}
	head = head[:n]
	// Pipes and terminals have a Seek method that fails.
	if s, ok := r.(io.Seeker); !ok {
		r = io.MultiReader(bytes.NewReader(head), r)
	} else if _, err := s.Seek(int64(-n), io.SeekCurrent); err != nil {
		r = io.MultiReader(bytes.NewReader(head), r)
	}
	registry.RLock()
	list := registry.formats
	registry.RUnlock()
	for _, f := range list {
		if f.match(head) {
			return f.open(r)
		}
	}
	return nil, errors.New("audio: unknown format; is its package imported?")
}

// ReadAll returns the remaining audio of a file in one buffer. It fails if the
// format changes on the way.
func ReadAll(r Reader) (*Buffer, error) {
	all := &Buffer{Format: r.Format()}
	first := true
	for {
		b, err := r.Next()
		if err == io.EOF {
			return all, nil
		}
		if err != nil {
			return all, err
		}
		if first {
			all.Format, all.Pos, first = b.Format, b.Pos, false
			// The length can be a lie, so do not trust it with much memory.
			n := int(min(max(r.Len()-b.Pos, 0), 1<<24))
			if b.Bits == 0 {
				all.Float = make([][]float32, b.Channels)
				for i := range all.Float {
					all.Float[i] = slices.Grow(all.Float[i], n)
				}
			} else {
				all.Int = make([][]int32, b.Channels)
				for i := range all.Int {
					all.Int[i] = slices.Grow(all.Int[i], n)
				}
			}
		}
		if b.Format != all.Format {
			return all, errors.New("audio: the format changes within the file")
		}
		all.Append(b)
	}
}

// Copy writes the remaining audio of r to w. It does not close w.
func Copy(w Writer, r Reader) error {
	for {
		b, err := r.Next()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
		if err := w.Write(b); err != nil {
			return err
		}
	}
}
