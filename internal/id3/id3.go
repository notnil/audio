// Package id3 reads and writes the tags of MP3 files.
package id3

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"strconv"
	"strings"
	"unicode/utf16"

	"github.com/notnil/audio"
)

// HeaderSize is how much of a file Size needs.
const HeaderSize = 10

// OldSize is the size of the old tag at the end of a file.
const OldSize = 128

// Size returns the size of the tag that starts with b, together with its header, or 0 if
// there is none.
func Size(b []byte) int64 {
	if len(b) < HeaderSize || string(b[:3]) != "ID3" || b[3] == 255 || b[4] == 255 {
		return 0
	}
	n := int64(HeaderSize)
	if b[5]&16 != 0 {
		n += HeaderSize // a footer
	}
	size, ok := number(b[6:10])
	if !ok {
		return 0
	}
	return n + int64(size)
}

// number reads a size with 7 bits in each byte.
func number(b []byte) (n int, ok bool) {
	for _, v := range b {
		if v >= 128 {
			return 0, false
		}
		n = n<<7 | int(v)
	}
	return n, true
}

// names are those of Vorbis comments for the texts of ID3.
var names = map[string]string{
	"TIT1": "GROUPING", "TIT2": "TITLE", "TIT3": "SUBTITLE", "TALB": "ALBUM", "TOAL": "ORIGINALALBUM",
	"TRCK": "TRACKNUMBER", "TPOS": "DISCNUMBER", "TSRC": "ISRC", "TPE1": "ARTIST", "TPE2": "ALBUMARTIST",
	"TPE3": "CONDUCTOR", "TPE4": "REMIXER", "TEXT": "LYRICIST", "TCOM": "COMPOSER", "TCON": "GENRE",
	"TDRC": "DATE", "TYER": "DATE", "TDOR": "ORIGINALDATE", "TORY": "ORIGINALDATE", "TBPM": "BPM",
	"TKEY": "KEY", "TLAN": "LANGUAGE", "TMED": "MEDIA", "TMOO": "MOOD", "TCOP": "COPYRIGHT",
	"TPUB": "ORGANIZATION", "TENC": "ENCODED-BY", "TSSE": "ENCODER", "TSOA": "ALBUMSORT",
	"TSOP": "ARTISTSORT", "TSOT": "TITLESORT", "TSO2": "ALBUMARTISTSORT", "TSOC": "COMPOSERSORT",
	"TSST": "DISCSUBTITLE", "TCMP": "COMPILATION",
}

// old are the short names of version 2.2.
var old = map[string]string{
	"TT1": "TIT1", "TT2": "TIT2", "TT3": "TIT3", "TAL": "TALB", "TOT": "TOAL", "TRK": "TRCK",
	"TPA": "TPOS", "TRC": "TSRC", "TP1": "TPE1", "TP2": "TPE2", "TP3": "TPE3", "TP4": "TPE4",
	"TXT": "TEXT", "TCM": "TCOM", "TCO": "TCON", "TYE": "TYER", "TOR": "TORY", "TBP": "TBPM",
	"TKE": "TKEY", "TLA": "TLAN", "TMT": "TMED", "TCR": "TCOP", "TPB": "TPUB", "TEN": "TENC",
	"TSS": "TSSE", "TSA": "TSOA", "TSP": "TSOP", "TST": "TSOT", "TS2": "TSO2", "TSC": "TSOC",
	"TCP": "TCMP", "TXX": "TXXX", "COM": "COMM", "ULT": "USLT",
}

// Read adds what a whole tag has to m. It stops where the tag is damaged.
func Read(b []byte, m *audio.Metadata) {
	size := Size(b)
	if size == 0 {
		return
	}
	version, flags := b[3], b[5]
	b = b[HeaderSize:min(size, int64(len(b)))]
	if flags&128 != 0 && version < 4 {
		b = unescape(b)
	}
	if flags&64 != 0 && version > 2 {
		// An extended header.
		if len(b) < 4 {
			return
		}
		n := int(min(binary.BigEndian.Uint32(b), 1<<30)) + 4
		if version > 3 {
			n, _ = number(b[:4])
		}
		if n > len(b) {
			return
		}
		b = b[n:]
	}
	idSize, headSize := 4, 10
	if version < 3 {
		idSize, headSize = 3, 6
	}
	for len(b) >= headSize && b[0] != 0 {
		id := string(b[:idSize])
		var n int
		var kind byte // of the format
		switch {
		case version < 3:
			n = int(b[3])<<16 | int(b[4])<<8 | int(b[5])
		case version == 3:
			n = int(min(binary.BigEndian.Uint32(b[4:]), 1<<30))
			kind = b[9]
		default:
			// Some programs write the size as version 2.3 has it.
			n = int(min(binary.BigEndian.Uint32(b[4:]), 1<<30))
			if v, ok := number(b[4:8]); ok && (n > len(b)-headSize || !starts(b[headSize+n:]) || starts(b[min(headSize+v, len(b)):])) {
				n = v
			}
			kind = b[9]
		}
		b = b[headSize:]
		if n > len(b) {
			return
		}
		data := b[:n]
		b = b[n:]
		switch {
		case version == 3 && kind&0xc0 != 0, version > 3 && kind&0x0c != 0:
			continue // compressed or encrypted
		case version == 3 && kind&0x20 != 0, version > 3 && kind&0x40 != 0:
			data = data[min(1, n):] // a group
		}
		if version > 3 {
			if kind&1 != 0 {
				data = data[min(4, len(data)):]
			}
			if kind&2 != 0 {
				data = unescape(data)
			}
		}
		if version < 3 {
			if id == "PIC" {
				picture(data, true, m)
				continue
			}
			id = old[id]
		}
		frame(id, data, m)
	}
}

// starts reports if b can begin with a frame.
func starts(b []byte) bool {
	if len(b) == 0 || b[0] == 0 {
		return true
	}
	if len(b) < 4 {
		return false
	}
	for _, c := range b[:4] {
		if (c < 'A' || c > 'Z') && (c < '0' || c > '9') {
			return false
		}
	}
	return true
}

// unescape removes the zeros that keep a tag free of what looks like a frame.
func unescape(b []byte) []byte {
	return bytes.ReplaceAll(b, []byte{255, 0}, []byte{255})
}

func frame(id string, data []byte, m *audio.Metadata) {
	add := func(name, value string) {
		if value != "" {
			m.Tags = append(m.Tags, audio.Tag{Name: name, Value: value})
		}
	}
	if len(data) < 2 {
		return
	}
	kind := data[0]
	switch id {
	case "APIC":
		picture(data, false, m)
	case "COMM", "USLT":
		if len(data) < 4 {
			return
		}
		about, value := split(kind, data[4:])
		if strings.HasPrefix(about, "iTun") {
			return // not for people
		}
		name := "COMMENT"
		if id == "USLT" {
			name = "LYRICS"
		}
		add(name, strings.TrimRight(text(kind, value), "\x00"))
	case "TXXX":
		name, value := split(kind, data[1:])
		name = strings.ToUpper(name)
		if valid(name) {
			for v := range strings.SplitSeq(text(kind, value), "\x00") {
				add(name, v)
			}
		}
	default:
		name := names[id]
		if name == "" {
			return
		}
		for v := range strings.SplitSeq(text(kind, data[1:]), "\x00") {
			switch name {
			case "GENRE":
				v = genre(v)
			case "TRACKNUMBER", "DISCNUMBER":
				first, all, _ := strings.Cut(v, "/")
				add(name, first)
				add(strings.TrimSuffix(name, "NUMBER")+"TOTAL", all)
				continue
			}
			add(name, v)
		}
	}
}

// valid reports if a name can be that of a tag.
func valid(name string) bool {
	for _, c := range name {
		if c < ' ' || c > '}' || c == '=' {
			return false
		}
	}
	return name != ""
}

func picture(data []byte, old bool, m *audio.Metadata) {
	if len(data) < 6 {
		return
	}
	kind := data[0]
	data = data[1:]
	var p audio.Picture
	if old {
		switch s := string(data[:3]); s {
		case "JPG":
			p.MIME = "image/jpeg"
		default:
			p.MIME = "image/" + strings.ToLower(s)
		}
		data = data[3:]
	} else {
		mime, rest, ok := bytes.Cut(data, []byte{0})
		if !ok || len(rest) == 0 {
			return
		}
		p.MIME, data = text(0, mime), rest
	}
	p.Type = int(data[0])
	p.Description, data = split(kind, data[1:])
	p.Data = bytes.Clone(data)
	if len(data) > 0 {
		m.Pictures = append(m.Pictures, p)
	}
}

// split returns the text before the first zero and the data after it.
func split(kind byte, b []byte) (string, []byte) {
	if kind == 1 || kind == 2 {
		for i := 0; i+1 < len(b); i += 2 {
			if b[i] == 0 && b[i+1] == 0 {
				return text(kind, b[:i]), b[i+2:]
			}
		}
		return text(kind, b), nil
	}
	a, b, _ := bytes.Cut(b, []byte{0})
	return text(kind, a), b
}

// text converts to UTF-8. Zeros between values stay, those at the end do not.
func text(kind byte, b []byte) string {
	var s string
	switch kind {
	case 1, 2:
		order := binary.ByteOrder(binary.BigEndian)
		if kind == 1 && len(b) > 1 && b[0] == 0xff {
			order = binary.LittleEndian
		}
		var u []uint16
		for ; len(b) > 1; b = b[2:] {
			// Each value has a mark of its own.
			if v := order.Uint16(b); v != 0xfeff {
				u = append(u, v)
			}
		}
		s = string(utf16.Decode(u))
	case 3:
		s = strings.ToValidUTF8(string(b), "\ufffd")
	default:
		r := make([]rune, len(b))
		for i, c := range b {
			r[i] = rune(c)
		}
		s = string(r)
	}
	return strings.TrimRight(s, "\x00")
}

// genre returns the name for texts such as "17" and "(17)Rock".
func genre(s string) string {
	number := s
	if strings.HasPrefix(s, "(") && !strings.HasPrefix(s, "((") {
		n, rest, ok := strings.Cut(s[1:], ")")
		if !ok {
			return s
		}
		if rest != "" {
			return rest
		}
		number = n
	}
	switch number {
	case "RX":
		return "Remix"
	case "CR":
		return "Cover"
	}
	if i, err := strconv.Atoi(number); err == nil && i >= 0 && i < len(genres) {
		return genres[i]
	}
	return s
}

// ReadOld adds what the last 128 bytes of a file have, if they are a tag.
func ReadOld(b []byte, m *audio.Metadata) bool {
	if len(b) != OldSize || string(b[:3]) != "TAG" {
		return false
	}
	add := func(name string, b []byte) {
		b, _, _ = bytes.Cut(b, []byte{0})
		if s := strings.TrimRight(text(0, b), " "); s != "" {
			m.Tags = append(m.Tags, audio.Tag{Name: name, Value: s})
		}
	}
	add("TITLE", b[3:33])
	add("ARTIST", b[33:63])
	add("ALBUM", b[63:93])
	add("DATE", b[93:97])
	add("COMMENT", b[97:127])
	if b[125] == 0 && b[126] != 0 {
		m.Tags = append(m.Tags, audio.Tag{Name: "TRACKNUMBER", Value: strconv.Itoa(int(b[126]))})
	}
	if int(b[127]) < len(genres) {
		m.Tags = append(m.Tags, audio.Tag{Name: "GENRE", Value: genres[b[127]]})
	}
	return true
}

// ids has the texts for the names of tags.
var ids = func() map[string]string {
	t := make(map[string]string)
	for id, name := range names {
		if id != "TYER" && id != "TORY" {
			t[name] = id
		}
	}
	return t
}()

// Append adds a tag of version 2.4 to b, or nothing if m is empty.
func Append(b []byte, m *audio.Metadata) []byte {
	if m == nil || len(m.Tags)+len(m.Pictures) == 0 {
		return b
	}
	start := len(b)
	b = append(b, "ID3\x04\x00\x00\x00\x00\x00\x00"...)
	frame := func(id string, data []byte) {
		b = append(b, id...)
		b = appendNumber(b, len(data))
		b = append(b, 0, 0)
		b = append(b, data...)
	}
	// Values of the same name are together in a frame.
	var order []string
	values := make(map[string][]string)
	for _, t := range m.Tags {
		value := strings.ReplaceAll(t.Value, "\x00", " ")
		if value == "" {
			continue
		}
		if values[t.Name] == nil {
			order = append(order, t.Name)
		}
		values[t.Name] = append(values[t.Name], value)
	}
	for _, name := range order {
		list := values[name]
		switch name {
		case "TRACKTOTAL", "DISCTOTAL":
			if number := strings.TrimSuffix(name, "TOTAL") + "NUMBER"; values[number] != nil {
				continue // it is there
			}
		case "TRACKNUMBER", "DISCNUMBER":
			if all := values[strings.TrimSuffix(name, "NUMBER")+"TOTAL"]; all != nil {
				list = []string{list[0] + "/" + all[0]}
			}
		case "COMMENT", "LYRICS":
			id := "COMM"
			if name == "LYRICS" {
				id = "USLT"
			}
			for i, v := range list {
				about := "" // it must differ between the frames
				if i > 0 {
					about = strconv.Itoa(i + 1)
				}
				frame(id, []byte("\x03und"+about+"\x00"+v))
			}
			continue
		}
		all := strings.Join(list, "\x00")
		if id := ids[name]; id != "" {
			frame(id, []byte("\x03"+all))
		} else {
			frame("TXXX", []byte("\x03"+strings.ReplaceAll(name, "\x00", " ")+"\x00"+all))
		}
	}
	for i := range m.Pictures {
		p := &m.Pictures[i]
		clean := func(s string) string { return strings.ReplaceAll(s, "\x00", " ") }
		data := []byte("\x03" + cmp.Or(clean(p.MIME), "image/") + "\x00" + string(rune(p.Type&127)) + clean(p.Description) + "\x00")
		frame("APIC", append(data, p.Data...))
	}
	size := len(b) - start - HeaderSize
	if size >= 1<<28 {
		return b[:start] // there is no way to write it
	}
	appendNumber(b[:start+6], size)
	return b
}

func appendNumber(b []byte, n int) []byte {
	return append(b, byte(n>>21&127), byte(n>>14&127), byte(n>>7&127), byte(n&127))
}

var genres = strings.Split("Blues,Classic Rock,Country,Dance,Disco,Funk,Grunge,Hip-Hop,Jazz,Metal,New Age,Oldies,Other,Pop,R&B,Rap,Reggae,Rock,Techno,Industrial,Alternative,Ska,Death Metal,Pranks,Soundtrack,Euro-Techno,Ambient,Trip-Hop,Vocal,Jazz+Funk,Fusion,Trance,Classical,Instrumental,Acid,House,Game,Sound Clip,Gospel,Noise,Alternative Rock,Bass,Soul,Punk,Space,Meditative,Instrumental Pop,Instrumental Rock,Ethnic,Gothic,Darkwave,Techno-Industrial,Electronic,Pop-Folk,Eurodance,Dream,Southern Rock,Comedy,Cult,Gangsta,Top 40,Christian Rap,Pop/Funk,Jungle,Native American,Cabaret,New Wave,Psychedelic,Rave,Showtunes,Trailer,Lo-Fi,Tribal,Acid Punk,Acid Jazz,Polka,Retro,Musical,Rock & Roll,Hard Rock,Folk,Folk-Rock,National Folk,Swing,Fast Fusion,Bebop,Latin,Revival,Celtic,Bluegrass,Avantgarde,Gothic Rock,Progressive Rock,Psychedelic Rock,Symphonic Rock,Slow Rock,Big Band,Chorus,Easy Listening,Acoustic,Humour,Speech,Chanson,Opera,Chamber Music,Sonata,Symphony,Booty Bass,Primus,Porn Groove,Satire,Slow Jam,Club,Tango,Samba,Folklore,Ballad,Power Ballad,Rhythmic Soul,Freestyle,Duet,Punk Rock,Drum Solo,A Cappella,Euro-House,Dance Hall,Goa,Drum & Bass,Club-House,Hardcore Techno,Terror,Indie,BritPop,Afro-Punk,Polsk Punk,Beat,Christian Gangsta Rap,Heavy Metal,Black Metal,Crossover,Contemporary Christian,Christian Rock,Merengue,Salsa,Thrash Metal,Anime,JPop,Synthpop", ",")
