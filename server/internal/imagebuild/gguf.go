package imagebuild

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
)

// GGUF is the key table and the tensor table of a model file. The file can come from
// anybody: every length is held against the file's size before it is used.
type GGUF struct {
	Path    string
	Size    int64
	kv      map[string]value
	order   []string // the keys, as in the file
	Tensors []Tensor
	byName  map[string]*Tensor

	tiStart, tiEnd, align, data int64
}

// value is a key's value: bool, int64, uint64, float64, []byte (a string) or list.
type value struct {
	v          any
	kind       uint32
	start, end int64 // the key and its value in the file
}

// list is an array: numbers as they are in the file, or strings, or anything else.
type list struct {
	kind uint32
	n    int
	raw  []byte
	strs [][]byte
	any  []any
}

type Tensor struct {
	Name string
	Dims []uint64
	Type string // the type's name, or "type N"
}

const (
	kindBool   = 7
	kindString = 8
	kindArray  = 9
)

var scalarSize = map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

func scalar(kind uint32, b []byte) any {
	le := binary.LittleEndian
	switch kind {
	case 0:
		return int64(b[0])
	case 1:
		return int64(int8(b[0]))
	case 2:
		return int64(le.Uint16(b))
	case 3:
		return int64(int16(le.Uint16(b)))
	case 4:
		return int64(le.Uint32(b))
	case 5:
		return int64(int32(le.Uint32(b)))
	case 6:
		return float64(math.Float32frombits(le.Uint32(b)))
	case 7:
		return b[0] != 0
	case 10:
		if u := le.Uint64(b); u > math.MaxInt64 {
			return u
		} else {
			return int64(u)
		}
	case 11:
		return int64(le.Uint64(b))
	}
	return math.Float64frombits(le.Uint64(b))
}

// at is element i of an array of numbers.
func (l *list) at(i int) any {
	n := scalarSize[l.kind]
	return scalar(l.kind, l.raw[i*n:(i+1)*n])
}

type headerReader struct {
	r         *bufio.Reader
	pos, size int64
}

var errEnds = errors.New("the file ends inside its header")

// headerMost: the largest vocabularies make headers of some 30 MB. The file can be sparse,
// so its size alone is no limit to what is read into memory.
const headerMost = 1 << 30

func (h *headerReader) bytes(n int64) ([]byte, error) {
	if n > headerMost-h.pos && n <= h.size-h.pos {
		return nil, refuse("a header of more than %d MiB: not a model file", headerMost>>20)
	}
	if n > h.size-h.pos {
		return nil, refuse("%v", errEnds)
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(h.r, b); err != nil {
		return nil, refuse("%v", errEnds)
	}
	h.pos += n
	return b, nil
}

func (h *headerReader) u32() (uint32, error) {
	b, err := h.bytes(4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b), nil
}

func (h *headerReader) u64() (uint64, error) {
	b, err := h.bytes(8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b), nil
}

func (h *headerReader) str() ([]byte, error) {
	n, err := h.u64()
	if err != nil {
		return nil, err
	}
	if n > uint64(h.size) {
		return nil, refuse("a string longer than the file")
	}
	return h.bytes(int64(n))
}

func (h *headerReader) value(kind uint32, depth int) (any, error) {
	if kind == kindString {
		return h.str()
	}
	if kind != kindArray {
		n, ok := scalarSize[kind]
		if !ok {
			return nil, refuse("metadata value of unknown type %d", kind)
		}
		b, err := h.bytes(int64(n))
		if err != nil {
			return nil, err
		}
		return scalar(kind, b), nil
	}
	if depth > 8 {
		return nil, refuse("arrays within arrays within arrays: not a model file")
	}
	et, err := h.u32()
	if err != nil {
		return nil, err
	}
	n, err := h.u64()
	if err != nil {
		return nil, err
	}
	if n > 1<<24 {
		return nil, refuse("an array of %d entries", n)
	}
	l := &list{kind: et, n: int(n)}
	if sz, ok := scalarSize[et]; ok {
		l.raw, err = h.bytes(int64(n) * int64(sz))
		return l, err
	}
	for range n {
		v, err := h.value(et, depth+1)
		if err != nil {
			return nil, err
		}
		if s, ok := v.([]byte); ok {
			l.strs = append(l.strs, s)
		} else {
			l.any = append(l.any, v)
		}
	}
	return l, nil
}

// ReadGGUF reads the header; the tensor data is not touched.
func ReadGGUF(path string) (*GGUF, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() {
		return nil, refuse("%s is not a file", path)
	}
	g := &GGUF{Path: path, Size: st.Size(), kv: map[string]value{}, byName: map[string]*Tensor{}}
	h := &headerReader{r: bufio.NewReaderSize(f, 1<<20), size: g.Size}
	if m, err := h.bytes(4); err != nil || string(m) != "GGUF" {
		return nil, refuse("%s is not a GGUF file", path)
	}
	v, err := h.u32()
	if err != nil {
		return nil, err
	}
	if v != 3 {
		return nil, refuse("GGUF version %d: the engine reads version 3 only", v)
	}
	nt, err := h.u64()
	if err != nil {
		return nil, err
	}
	nkv, err := h.u64()
	if err != nil {
		return nil, err
	}
	if nkv > 1<<16 || nt > 1<<20 {
		return nil, refuse("GGUF header: %d keys, %d tensors: not a model file", nkv, nt)
	}
	for range nkv {
		x := value{start: h.pos}
		k, err := h.str()
		if err != nil {
			return nil, err
		}
		if x.kind, err = h.u32(); err != nil {
			return nil, err
		}
		if x.v, err = h.value(x.kind, 0); err != nil {
			return nil, err
		}
		x.end = h.pos
		key := decode(k)
		// which of the two counts would be each reader's own choice
		if _, twice := g.kv[key]; twice {
			return nil, refuse("%s is in the file twice", key)
		}
		g.kv[key] = x
		g.order = append(g.order, key)
	}
	g.tiStart = h.pos
	for range nt {
		k, err := h.str()
		if err != nil {
			return nil, err
		}
		t := Tensor{Name: decode(k)}
		nd, err := h.u32()
		if err != nil {
			return nil, err
		}
		if nd < 1 || nd > 4 {
			return nil, refuse("tensor %s has %d dimensions", t.Name, nd)
		}
		for range nd {
			d, err := h.u64()
			if err != nil {
				return nil, err
			}
			t.Dims = append(t.Dims, d)
		}
		ty, err := h.u32()
		if err != nil {
			return nil, err
		}
		if _, err := h.u64(); err != nil {
			return nil, err
		}
		t.Type = typeName(ty)
		if g.byName[t.Name] != nil {
			return nil, refuse("tensor %s is in the file twice", t.Name)
		}
		g.byName[t.Name] = &t
		g.Tensors = append(g.Tensors, t)
	}
	g.tiEnd = h.pos
	g.align = 32
	if a, ok := g.kv["general.alignment"]; ok {
		n, _ := a.v.(int64)
		if a.kind != 4 || n <= 0 || n&(n-1) != 0 {
			return nil, refuse("general.alignment is %s: not a power of two below 2^32", repr(a.v))
		}
		g.align = n
	}
	if g.align > g.Size {
		return nil, refuse("%v", errEnds)
	}
	g.data = (g.tiEnd + g.align - 1) / g.align * g.align
	if g.data > g.Size {
		return nil, refuse("%v", errEnds)
	}
	return g, nil
}

func (g *GGUF) get(key string) any { return g.kv[key].v }

func (g *GGUF) has(key string) bool { _, ok := g.kv[key]; return ok }

// num is a whole number, 0 when the file has none; of a value for each layer the largest.
func (g *GGUF) num(key string) (int64, error) {
	v := g.get(key)
	switch x := v.(type) {
	case nil:
		return 0, nil
	case int64:
		return x, nil
	case *list:
		var most int64
		for i := range x.n {
			if x.raw == nil {
				break
			}
			n, ok := x.at(i).(int64)
			if !ok {
				return 0, refuse("%s holds something else than whole numbers", key)
			}
			if i == 0 || n > most {
				most = n
			}
		}
		if x.raw != nil {
			return most, nil
		}
	}
	return 0, refuse("%s is %s: not a whole number", key, repr(v))
}

// WriteWith writes a copy of the file with the string value of key replaced: the header
// is written again, the tensor table and the data are copied as they are (a tensor's
// offset counts from the data section, which is aligned again).
func (g *GGUF) WriteWith(out, key string, text []byte) error {
	if g.kv[key].kind != kindString {
		return refuse("%s is not a string key of this file", key)
	}
	src, err := os.Open(g.Path)
	if err != nil {
		return err
	}
	defer src.Close()
	var head bytes.Buffer
	le := binary.LittleEndian
	put := func(v any) { binary.Write(&head, le, v) }
	head.WriteString("GGUF")
	put(uint32(3))
	put(uint64(len(g.Tensors)))
	put(uint64(len(g.order)))
	piece := func(from, to int64) error {
		_, err := io.Copy(&head, io.NewSectionReader(src, from, to-from))
		return err
	}
	for _, k := range g.order {
		if k == key {
			put(uint64(len(k)))
			head.WriteString(k)
			put(uint32(kindString))
			put(uint64(len(text)))
			head.Write(text)
		} else if err := piece(g.kv[k].start, g.kv[k].end); err != nil {
			return err
		}
	}
	if err := piece(g.tiStart, g.tiEnd); err != nil {
		return err
	}
	head.Write(make([]byte, (g.align-int64(head.Len())%g.align)%g.align))
	return writeFile(out, func(w io.Writer) error {
		if _, err := w.Write(head.Bytes()); err != nil {
			return err
		}
		_, err := io.Copy(w, io.NewSectionReader(src, g.data, g.Size-g.data))
		return err
	})
}

// writeFile writes a file beside its place and moves it there when it is whole, so that
// a file read meanwhile (the input itself, under the same name) stays as it was.
func writeFile(path string, write func(io.Writer) error) error {
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	w := bufio.NewWriterSize(f, 1<<20)
	if err = write(w); err == nil {
		err = w.Flush()
	}
	if err == nil {
		err = f.Chmod(0o644)
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	return err
}
