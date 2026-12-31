package mp3

import "github.com/notnil/audio"

func formatError(reason string) error { return &audio.FormatError{Format: "mp3", Reason: reason} }

var (
	errHeader  = formatError("no frame header")
	errDamaged = formatError("damaged frame")
)

// header is that of a frame.
type header struct {
	version   int // 0, 1 and 2 for MPEG 1, 2 and 2.5
	layer     int // 1 to 3
	rate      int // 0, 1 and 2 for 44.1, 48 and 32 kHz of MPEG 1
	bitrate   int // per second, or 0 if the size of frames is not in the header
	channels  int
	joint     bool
	extension int // of joint stereo
	protected bool
	size      int // bytes with the header, or only the padding if bitrate is 0
}

const headerSize = 4

var bitrates = [2][3][15]uint16{
	{
		{0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448},
		{0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384},
		{0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320},
	},
	{
		{0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256},
		{0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
		{0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160},
	},
}

func parseHeader(b []byte) (h header, ok bool) {
	if len(b) < headerSize || b[0] != 0xff || b[1]&0xe0 != 0xe0 {
		return h, false
	}
	h.version = [4]int{2, -1, 1, 0}[b[1]>>3&3]
	h.layer = 4 - int(b[1]>>1&3)
	h.protected = b[1]&1 == 0
	index := int(b[2] >> 4)
	h.rate = int(b[2] >> 2 & 3)
	if h.version < 0 || h.layer == 4 || index == 15 || h.rate == 3 || h.version == 2 && h.layer != 3 {
		return h, false
	}
	h.channels = 2
	switch b[3] >> 6 {
	case 1:
		h.joint = true
		h.extension = int(b[3] >> 4 & 3)
	case 3:
		h.channels = 1
	}
	h.bitrate = int(bitrates[min(h.version, 1)][h.layer-1][index]) * 1000
	slot := 1
	if h.layer == 1 {
		slot = 4
	}
	h.size = h.samples() / 8 * h.bitrate / h.sampleRate() / slot * slot
	if b[2]&2 != 0 {
		h.size += slot
	}
	return h, true
}

func (h *header) sampleRate() int {
	return [3]int{44100, 48000, 32000}[h.rate] >> h.version
}

// samples returns how many samples a frame has for each channel.
func (h *header) samples() int {
	switch {
	case h.layer == 1:
		return 384
	case h.layer == 3 && h.version > 0:
		return 576
	}
	return 1152
}

func (h *header) granules() int { return 2 - min(h.version, 1) }

// same reports if two frames can belong to the same stream.
func (h *header) same(o *header) bool {
	return h.version == o.version && h.layer == o.layer && h.rate == o.rate && (h.bitrate == 0) == (o.bitrate == 0)
}

// sideSize returns the size of the side information of layer 3.
func (h *header) sideSize() int {
	switch {
	case h.version == 0 && h.channels == 2:
		return 32
	case h.version == 0 || h.channels == 2:
		return 17
	}
	return 9
}

// bodyAt returns where the data after the header and check sum begins.
func (h *header) bodyAt() int {
	if h.protected {
		return headerSize + 2
	}
	return headerSize
}
