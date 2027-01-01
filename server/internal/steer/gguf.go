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

	"llm-asm/server/internal/modelgate"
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

var errLong = errors.New("a text in the file is longer than any that a steering file has")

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
	h, err := modelgate.Look(bytes.NewReader(b), int64(len(b)))
	switch {
	case err != nil:
		return nil, nil, 0, err
	case len(h.Tensors) == 0 || len(h.Tensors) > maxTensors:
		return fail("%d directions: a steering file has 1 to %d", len(h.Tensors), maxTensors)
	case len(h.Keys) > maxKeys:
		return fail("%d keys: a steering file has at most %d", len(h.Keys), maxKeys)
	}
	meta = map[string]value{}
	for _, k := range h.Keys {
		v := value{typ: k.Type}
		if modelgate.Width(k.Type) > 0 {
			var w [8]byte
			copy(w[:], b[k.From:k.To])
			v.bits = binary.LittleEndian.Uint64(w[:])
		} else if k.Type == tString {
			v.text = string(b[k.From+8 : k.To])
		} else if !strings.HasPrefix(k.Name, "general.") { // (tags, languages: read past)
			return fail("key %.80q has a value of type %d: a steering file has plain numbers and texts", k.Name, k.Type)
		}
		if k.Name == "" || len(v.text) > maxString {
			return nil, nil, 0, errLong
		}
		if !utf8.ValidString(k.Name) || !utf8.ValidString(v.text) {
			return fail("key %.80q or its value is no UTF-8 text", k.Name)
		}
		meta[k.Name] = v
	}
	if h.Align%8 != 0 || h.Align > 1<<16 {
		return fail("general.alignment is no multiple of 8 up to %d", 1<<16)
	}
	align := uint64(h.Align)
	round := func(n uint64) uint64 { return (n + align - 1) / align * align }

	at := map[name]uint64{}
	next := uint64(h.Data)
	for _, t := range h.Tensors {
		if len(t.Dims) != 1 {
			return fail("%.80q has %d dimensions: a direction has one", t.Name, len(t.Dims))
		}
		n, err := parseName(t.Name)
		if err != nil {
			return nil, nil, 0, err
		}
		w := t.Dims[0]
		if t.Type != 0 {
			return fail("%s has type %d: only F32 is taken", t.Name, t.Type)
		}
		if w > maxWidth || w%32 != 0 {
			return fail("%s has %d values: a model's width is a multiple of 32, up to %d", t.Name, w, maxWidth)
		}
		if width == 0 {
			width = int(w)
		}
		if int(w) != width {
			return fail("%s has %d values, and the tensor before it %d", t.Name, w, width)
		}
		if t.At != round(next) {
			return fail("%s begins at %d and not at %d: the tensors lie one after the other", t.Name, t.At, round(next))
		}
		at[n] = t.At
		next = t.At + t.Size
	}
	if len(bytes.Trim(b[h.End:h.Data], "\x00")) > 0 {
		return fail("something stands between the list of tensors and the first one")
	}
	rest := b[next:] // zeros up to the alignment, or nothing
	if n := uint64(len(rest)); n > 0 && n != round(next)-next || len(bytes.Trim(rest, "\x00")) > 0 {
		return fail("%d bytes after the last tensor", n)
	}
	tensors = map[name][]byte{}
	for n, o := range at {
		v := b[o:][:width*4]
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
