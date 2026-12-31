package opus

import (
	"sync"

	"github.com/notnil/audio/internal/par"
)

// Files are encoded in parts at the same time. Each part has its own encoder, which
// starts a little earlier so that it knows the sound. The first frame of a part does not
// need the frames before, and the last frame does without the filter for the pitch, since
// the next part cannot know it.
//
// This works for music only. The state of the speech codec cannot be guessed, so if one
// of the two parts has speech where they meet, the encoder of the first one goes on with
// the second one. Where that happens depends on the sound alone, not on the number of
// goroutines.
const (
	partLength = 5 * Rate
	warmUp     = 2 * Rate / 5
	lookahead  = 2 * Rate
	soundSize  = 2 * hearStep // samples at 48 kHz
)

// hearing has what the listeners of the streams found out ahead of time.
type hearing struct {
	ears []*ear
	from int64 // position of the first sound
	to   int64 // of the first sample that they will not know after listen
}

// ear lets other goroutines have the sounds that it has already.
type ear struct {
	listener *listener
	lock     sync.Mutex
	more     sync.Cond
	sounds   []sound
	to       int64
}

func newEar(depth int) *ear {
	a := &ear{listener: newListener(depth)}
	a.more.L = &a.lock
	return a
}

func (a *ear) publish(to int64) {
	a.lock.Lock()
	a.sounds, a.to = a.listener.sounds, to
	a.lock.Unlock()
	a.more.Broadcast()
}

// view gives a listener the sounds up to a position.
func (h *hearing) view(l *listener, stream int, to int64) {
	to = min(to, h.to)
	a := h.ears[stream]
	a.lock.Lock()
	for a.to < to {
		a.more.Wait()
	}
	sounds := a.sounds
	a.lock.Unlock()
	l.sounds = sounds[:min(int64(len(sounds)), max(0, to-h.from)/soundSize)]
}

// seek sets the sound that is next.
func (h *hearing) seek(l *listener, position int64) {
	eighths := int(position-h.from) / shortBlock
	l.read, l.part = eighths>>3, eighths&7
}

// input returns the samples of a stream.
func (e *Encoder) input(stream int) [][]float32 {
	coupled := len(e.pcm) - len(e.streams)
	if stream < coupled {
		return e.pcm[2*stream : 2*stream+2]
	}
	return e.pcm[stream+coupled : stream+coupled+1]
}

// encodePacket encodes the packet at an index of pcm, which can be one before e.at.
func (e *Encoder) encodePacket(s *streamEncoder, stream, at int) []byte {
	var x [2][]float32
	in := e.input(stream)
	for j := range in {
		x[j] = in[j][at : at+e.size]
	}
	position := e.position + int64(at-e.at)
	if s.ahead {
		e.hearing.view(s.listener, stream, position+int64(e.size)+lookahead)
	}
	s.music.plain = e.part > 0 && (position/int64(e.size)+1)%int64(e.part) == 0
	return s.encode(nil, x[:len(in)], e.size, 6*(maxBytes+1), stream < len(e.streams)-1)
}

// ready encodes the packets that have all samples they need.
func (e *Encoder) ready(last bool) [][]byte {
	total := len(e.pcm[0])
	n := len(e.streams)
	packet := int(e.position / int64(e.size))
	count := max(0, total-e.at) / e.size
	if len(e.hearing.ears) > 0 && !last {
		count = max(0, total-lookahead-e.at) / e.size
	}
	parts := 1
	if e.part > 0 {
		if !last {
			// Enough for all goroutines.
			whole := (packet+count)/e.part*e.part - packet
			if whole < e.part*((e.workers+n-1)/n) {
				whole = 0
			}
			count = max(0, whole)
		}
		parts = (count + e.part - 1) / e.part
	}
	if count == 0 {
		return nil
	}
	wait := e.listen()

	packets := make([][]byte, count*n)
	ends := make([]*streamEncoder, parts*n) // the encoders after each part
	span := func(k int) (from, to int) {
		if e.part == 0 {
			return 0, count
		}
		return k * e.part, min(count, (k+1)*e.part)
	}
	run := func(s *streamEncoder, stream, from, to int) {
		for k := from; k < to; k++ {
			packets[k*n+stream] = e.encodePacket(s, stream, e.at+k*e.size)
		}
	}
	try := func(k, stream int) *streamEncoder {
		from, to := span(k)
		s := newStreamEncoder(len(e.input(stream)), e.settings[stream])
		at := e.at + from*e.size
		warm := (warmUp + e.size - 1) / e.size * e.size
		e.hearing.seek(s.listener, e.position+int64(from*e.size-warm))
		for i := at - warm; i < at; i += e.size {
			e.encodePacket(s, stream, i)
		}
		s.fresh = true
		run(s, stream, from, from+1)
		if packets[from*n+stream][0] < 16<<3 || s.lastMode != modeMusic {
			return nil // speech
		}
		run(s, stream, from+1, to)
		return s
	}
	serial := e.workers == 1
	tasks := parts * n
	par.Each(tasks, e.workers, func(i int) {
		k, stream := i/n, i%n
		if packet+k == 0 || k == 0 && e.part == 0 {
			from, to := span(k)
			s := e.streams[stream]
			run(s, stream, from, to)
			ends[i] = s
		} else if !serial {
			ends[i] = try(k, stream)
		}
	})
	par.Each(n, e.workers, func(stream int) {
		s := e.streams[stream]
		for k := range parts {
			i := k*n + stream
			if packet+k == 0 || e.part == 0 {
				s = ends[i]
				continue
			}
			if s.lastMode == modeMusic {
				if serial {
					ends[i] = try(k, stream)
				}
				if ends[i] != nil {
					s = ends[i]
					continue
				}
			}
			from, to := span(k)
			run(s, stream, from, to)
		}
		e.streams[stream] = s
	})

	wait()
	e.at += count * e.size
	e.position += int64(count * e.size)
	e.drop()
	if n == 1 {
		return packets
	}
	for k := range count {
		p := packets[k*n]
		for _, q := range packets[k*n+1 : (k+1)*n] {
			p = append(p, q...)
		}
		packets[k] = p
	}
	return packets[:count]
}

// listen lets the listeners hear all samples, and returns a function that waits for them.
func (e *Encoder) listen() (wait func()) {
	h := &e.hearing
	from := e.at + int(h.to-e.position)
	n := (len(e.pcm[0]) - from) / soundSize * soundSize
	if len(h.ears) == 0 || n <= 0 {
		return func() {}
	}
	start := h.to
	h.to += int64(n)
	run := func(i int) {
		a := h.ears[i]
		var x [2][]float32
		in := e.input(i)
		for at := 0; at < n; {
			step := min(n-at, Rate)
			for j := range in {
				x[j] = in[j][from+at:]
			}
			if e.settings[i].effort >= 7 {
				a.listener.add(x[:len(in)], step)
			}
			at += step
			a.publish(start + int64(at))
		}
	}
	if e.workers == 1 {
		for i := range h.ears {
			run(i)
		}
		return func() {}
	}
	var all sync.WaitGroup
	for i := range h.ears {
		all.Go(func() { run(i) })
	}
	return all.Wait
}

// drop forgets samples and sounds that no part will need.
func (e *Encoder) drop() {
	const keep = Rate
	if e.at > len(e.pcm[0])/2+keep || e.at > 20*Rate {
		n := e.at - keep
		for i, x := range e.pcm {
			e.pcm[i] = x[:copy(x, x[n:])]
		}
		e.at = keep
	}
	h := &e.hearing
	old := int(e.position-keep-h.from) / soundSize
	if len(h.ears) == 0 || old < 1000 {
		return
	}
	for i, l := range h.ears {
		if x := l.listener.sounds; len(x) >= old {
			l.listener.sounds = x[:copy(x, x[old:])]
			l.publish(h.to)
		}
		e.streams[i].listener.read -= old
	}
	h.from += int64(old * soundSize)
}
