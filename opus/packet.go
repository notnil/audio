package opus

import "github.com/notnil/audio"

func formatError(reason string) error { return &audio.FormatError{Format: "opus", Reason: reason} }

var errDamaged = formatError("damaged packet")

// Rate is the sampling rate of all output. Encoders may start from other rates, but
// the codec works at this one.
const Rate = 48000

// Modes of a frame.
const (
	modeNone   = iota
	modeSpeech // up to 8 kHz
	modeHybrid // speech and transform codec
	modeMusic  // transform codec
)

// packet is what a stream has in a packet.
type packet struct {
	mode     int
	end      int // bands of the transform codec
	rate     int // of the speech codec in kHz
	size     int // samples of a frame
	channels int
	frames   [][]byte
}

// frameSize returns the samples of each frame, from the first byte of a packet.
func frameSize(b byte) int {
	k := uint(b >> 3 & 3)
	switch {
	case b >= 0x80:
		return 120 << k
	case b >= 0x60:
		return 480 << (k & 1)
	case k == 3:
		return 2880
	}
	return 480 << k
}

// PacketSamples returns how many samples at 48 kHz a packet lasts, or zero if it is
// damaged.
func PacketSamples(p []byte) int {
	if len(p) == 0 {
		return 0
	}
	n := 1
	switch p[0] & 3 {
	case 1, 2:
		n = 2
	case 3:
		if len(p) < 2 {
			return 0
		}
		n = int(p[1] & 63)
	}
	if n *= frameSize(p[0]); n > maxPacket {
		return 0
	}
	return n
}

const (
	maxPacket = 5760 // samples, 120 ms
	maxBytes  = 1275 // of a frame
)

func readSize(b []byte) (int, []byte, bool) {
	if len(b) >= 1 && b[0] < 252 {
		return int(b[0]), b[1:], true
	}
	if len(b) >= 2 {
		return int(b[0]) + 4*int(b[1]), b[2:], true
	}
	return 0, nil, false
}

// parse splits the data of a stream into frames. All streams of a packet but the last
// one say where they end; rest is what comes behind.
func (p *packet) parse(b []byte, delimited bool) (rest []byte, err error) {
	if len(b) == 0 {
		return nil, errDamaged
	}
	head := b[0]
	b = b[1:]
	p.size = frameSize(head)
	p.channels = 1 + int(head>>2&1)
	p.frames = p.frames[:0]
	p.rate = 16
	switch {
	case head >= 0x80:
		p.mode = modeMusic
		p.end = [4]int{13, 17, 19, 21}[head>>5&3]
	case head >= 0x60:
		p.mode = modeHybrid
		p.end = 19 + 2*int(head>>4&1)
	default:
		p.mode = modeSpeech
		p.end = [3]int{13, 17, 17}[head>>5&3]
		p.rate = 8 + 4*int(head>>5&3)
	}

	count, same, padding := 1, true, 0
	switch head & 3 {
	case 1:
		count = 2
	case 2:
		count, same = 2, false
	case 3:
		if len(b) == 0 {
			return nil, errDamaged
		}
		k := b[0]
		b = b[1:]
		count = int(k & 63)
		same = k&0x80 == 0
		if count == 0 || count*p.size > maxPacket {
			return nil, errDamaged
		}
		for more := k&0x40 != 0; more; {
			if len(b) == 0 {
				return nil, errDamaged
			}
			more = b[0] == 255
			padding += min(int(b[0]), 254)
			b = b[1:]
		}
		if padding > len(b) {
			return nil, errDamaged
		}
	}
	var sizes [48]int
	sum := 0
	ok := true
	body := b[:len(b)-padding]
	if !same {
		for i := range count - 1 {
			if sizes[i], body, ok = readSize(body); !ok {
				return nil, errDamaged
			}
			sum += sizes[i]
		}
	}
	last := 0
	if delimited {
		if last, body, ok = readSize(body); !ok {
			return nil, errDamaged
		}
	} else if same {
		if len(body)%count != 0 {
			return nil, errDamaged
		}
		last = len(body) / count
	} else {
		last = len(body) - sum
	}
	sizes[count-1] = last
	if same {
		for i := range count - 1 {
			sizes[i] = last
		}
		sum = last * (count - 1)
	}
	if last < 0 || last > maxBytes || sum+last > len(body) {
		return nil, errDamaged
	}
	for _, n := range sizes[:count] {
		p.frames = append(p.frames, body[:n:n])
		body = body[n:]
	}
	if !delimited {
		return nil, nil
	}
	return body[:len(body)+padding][padding:], nil
}
