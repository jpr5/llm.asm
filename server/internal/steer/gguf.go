package steer

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	maxFile    = 64 << 20
	maxWidth   = 32768 // the engines' own limit
	maxLayer   = 254
	maxRank    = 32
	maxTensors = 2 * 4095 // directions, and as many probes: the engines' own limit
	maxKeys    = 256
	maxString  = 1 << 16
)

// value is a metadata value: a text, or a number or bool as its type and bits.
type value struct {
	typ  uint32
	text string
	bits uint64
}

const (
	tU32    = 4
	tI32    = 5
	tF32    = 6
	tBool   = 7
	tString = 8
	tArray  = 9
	tU64    = 10
	tI64    = 11
	tF64    = 12
)

var sizes = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, tU32: 4, tI32: 4, tF32: 4, tBool: 1, tU64: 8, tI64: 8, tF64: 8}

// cursor takes values off the front of b; after the first one that isn't there, all are zero and bad is set.
type cursor struct {
	b   []byte
	at  int
	bad bool
}

func (c *cursor) take(n uint64) []byte {
	if c.bad || n > uint64(len(c.b)-c.at) {
		c.bad = true
		return nil
	}
	v := c.b[c.at : c.at+int(n)]
	c.at += int(n)
	return v
}

func (c *cursor) u32() uint32 {
	if v := c.take(4); v != nil {
		return binary.LittleEndian.Uint32(v)
	}
	return 0
}

func (c *cursor) u64() uint64 {
	if v := c.take(8); v != nil {
		return binary.LittleEndian.Uint64(v)
	}
	return 0
}

func (c *cursor) str() string {
	n := c.u64()
	if n > maxString {
		c.bad = true
		return ""
	}
	return string(c.take(n))
}

var errShort = errors.New("the file is cut off, or a length in it is wrong")

// name is a tensor's place in the file's scheme: direction.N, direction.N.j, probe.N or probe.N.j.
type name struct {
	probe    bool
	layer, j int
}

func (n name) String() string {
	s := "direction."
	if n.probe {
		s = "probe."
	}
	s += strconv.Itoa(n.layer)
	if n.j > 0 {
		s += "." + strconv.Itoa(n.j)
	}
	return s
}

// parseName takes a name in the one way of writing it.
func parseName(s string) (name, error) {
	kind, rest, _ := strings.Cut(s, ".")
	id, row, more := strings.Cut(rest, ".")
	n := name{probe: kind == "probe"}
	var err1, err2 error
	n.layer, err1 = strconv.Atoi(id)
	if more {
		n.j, err2 = strconv.Atoi(row)
	}
	switch {
	case err1 != nil || err2 != nil || n.String() != s:
		return n, fmt.Errorf("tensor %.80q: a steering file has direction.N, direction.N.j, probe.N and probe.N.j", s)
	case n.layer < 0 || n.layer > maxLayer:
		return n, fmt.Errorf("%s: layers 0 to %d can be steered", s, maxLayer)
	case n.j < 0 || n.j >= maxRank:
		return n, fmt.Errorf("%s: a layer has at most %d directions", s, maxRank)
	}
	return n, nil
}

// container reads the whole file as GGUF: its keys, and its tensors, which are vectors of one width and fill it to its end.
func container(b []byte) (meta map[string]value, tensors map[name][]byte, width int, err error) {
	fail := func(format string, args ...any) (map[string]value, map[name][]byte, int, error) {
		return nil, nil, 0, fmt.Errorf(format, args...)
	}
	if len(b) > maxFile {
		return fail("more than %d MiB: no steering file is that long", maxFile>>20)
	}
	c := &cursor{b: b}
	if string(c.take(4)) != "GGUF" {
		return fail("not a GGUF file")
	}
	version, count, keys := c.u32(), c.u64(), c.u64()
	switch {
	case c.bad:
		return nil, nil, 0, errShort
	case version != 3:
		return fail("GGUF version %d: only 3 is taken", version)
	case count == 0 || count > maxTensors:
		return fail("%d directions: a steering file has 1 to %d", count, maxTensors)
	case keys > maxKeys:
		return fail("%d keys: a steering file has at most %d", keys, maxKeys)
	}
	meta = map[string]value{}
	for range keys {
		k := c.str()
		v := value{typ: c.u32()}
		if n, ok := sizes[v.typ]; ok {
			var w [8]byte
			copy(w[:], c.take(uint64(n)))
			v.bits = binary.LittleEndian.Uint64(w[:])
		} else if v.typ == tString {
			v.text = c.str()
		} else if v.typ == tArray && strings.HasPrefix(k, "general.") { // tags, languages: read past
			typ, n := c.u32(), c.u64()
			if size, ok := sizes[typ]; ok && n <= maxFile {
				c.take(n * uint64(size))
			} else if typ == tString && n <= maxFile {
				for i := uint64(0); i < n && !c.bad; i++ {
					c.str()
				}
			} else {
				c.bad = true
			}
		} else if !c.bad {
			return fail("key %.80q has a value of type %d: a steering file has plain numbers and texts", k, v.typ)
		}
		if c.bad {
			return nil, nil, 0, errShort
		}
		if _, twice := meta[k]; twice {
			return fail("key %.80q is there twice", k)
		}
		if !utf8.ValidString(k) || !utf8.ValidString(v.text) {
			return fail("key %.80q or its value is no UTF-8 text", k)
		}
		meta[k] = v
	}
	align := uint64(32)
	if v, ok := meta["general.alignment"]; ok {
		if align = v.bits; v.typ != tU32 || align == 0 || align%8 != 0 || align > 1<<16 {
			return fail("general.alignment is no multiple of 8 up to %d", 1<<16)
		}
	}
	round := func(n uint64) uint64 { return (n + align - 1) / align * align }

	at := map[name]uint64{}
	var next uint64
	for range count {
		s, dims := c.str(), c.u32()
		if !c.bad && dims != 1 {
			return fail("%.80q has %d dimensions: a direction has one", s, dims)
		}
		w, typ, offset := c.u64(), c.u32(), c.u64()
		if c.bad {
			return nil, nil, 0, errShort
		}
		n, err := parseName(s)
		if err != nil {
			return nil, nil, 0, err
		}
		if _, twice := at[n]; twice {
			return fail("%s is there twice", s)
		}
		if typ != 0 {
			return fail("%s has type %d: only F32 is taken", s, typ)
		}
		if w == 0 || w > maxWidth || w%32 != 0 {
			return fail("%s has %d values: a model's width is a multiple of 32, up to %d", s, w, maxWidth)
		}
		if width == 0 {
			width = int(w)
		}
		if int(w) != width {
			return fail("%s has %d values, and the tensor before it %d", s, w, width)
		}
		if offset != round(next) {
			return fail("%s begins at %d and not at %d: the tensors lie one after the other", s, offset, round(next))
		}
		at[n] = offset
		next = offset + w*4
	}
	if pad := c.take(round(uint64(c.at)) - uint64(c.at)); !c.bad && len(bytes.Trim(pad, "\x00")) > 0 {
		return fail("something stands between the list of tensors and the first one")
	}
	data := c.take(next)
	if c.bad {
		return nil, nil, 0, errShort
	}
	rest := c.b[c.at:] // zeros up to the alignment, or nothing
	if n := uint64(len(rest)); n > 0 && n != round(next)-next || len(bytes.Trim(rest, "\x00")) > 0 {
		return fail("%d bytes after the last tensor", n)
	}
	tensors = map[name][]byte{}
	for n, o := range at {
		v := data[o:][:width*4]
		for i := 0; i < len(v); i += 4 {
			if binary.LittleEndian.Uint32(v[i:])&0x7f800000 == 0x7f800000 {
				return fail("%s has a value that is no finite number", n)
			}
		}
		tensors[n] = v
	}
	return meta, tensors, width, nil
}

// dot is a sum in binary64, for the checks here: the engine has its own (docs/EXACT.md).
func dot(a, b []byte) float64 {
	var s float64
	for i := 0; i < len(a); i += 4 {
		x := math.Float32frombits(binary.LittleEndian.Uint32(a[i:]))
		y := math.Float32frombits(binary.LittleEndian.Uint32(b[i:]))
		s += float64(x) * float64(y)
	}
	return s
}
