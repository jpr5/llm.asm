package imagebuild

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"io"
	"math"
	"os"
	"path/filepath"

	"llm-asm/server/internal/access"
	"llm-asm/server/internal/modelgate"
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

// headerMost: the largest vocabularies make headers of some 30 MB. The file can be sparse,
// so its size alone is no limit to what is read into memory.
const headerMost = 1 << 30

// readValue takes a key's value out of the header; the gate has looked at all of its lengths.
func readValue(head []byte, k *modelgate.Key) any {
	b, le := head[k.From:k.To], binary.LittleEndian
	text := func() []byte {
		n := 8 + le.Uint64(b)
		s := b[8:n:n]
		b = b[n:]
		return s
	}
	switch {
	case k.Type == kindString:
		return text()
	case k.Type != kindArray:
		return scalar(k.Type, b)
	}
	l := &list{kind: k.Of, n: int(k.Count)}
	if k.Of != kindString {
		l.raw = b
		return l
	}
	l.strs = make([][]byte, k.Count)
	for i := range l.strs {
		l.strs[i] = text()
	}
	return l
}

// ReadGGUF looks at all of the header (package modelgate) and reads it; the tensor data is not touched.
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
	h, err := modelgate.Look(f, st.Size())
	if err != nil {
		return nil, refuse("%v", err)
	}
	if h.End > headerMost {
		return nil, refuse("a header of more than %d MiB: not a model file", headerMost>>20)
	}
	head := make([]byte, h.End)
	if _, err := f.ReadAt(head, 0); err != nil && err != io.EOF {
		return nil, err
	}
	g := &GGUF{Path: path, Size: st.Size(), kv: map[string]value{}, byName: map[string]*Tensor{}, tiStart: h.List, tiEnd: h.End, align: h.Align, data: h.Data}
	for i := range h.Keys {
		k := &h.Keys[i]
		n := int64(le64(head[k.Start:]))
		key := decode(head[k.Start+8:][:n])
		if _, twice := g.kv[key]; twice { // (two names that aren't UTF-8 can read alike)
			return nil, refuse("%s is in the file twice", key)
		}
		g.kv[key] = value{v: readValue(head, k), kind: k.Type, start: k.Start, end: k.To}
		g.order = append(g.order, key)
	}
	for i := range h.Tensors {
		t := &Tensor{Name: decode(head[h.Tensors[i].NameAt:][:h.Tensors[i].NameLen]), Dims: h.Tensors[i].Dims, Type: typeName(h.Tensors[i].Type)}
		if g.byName[t.Name] != nil {
			return nil, refuse("tensor %s is in the file twice", t.Name)
		}
		g.byName[t.Name] = t
		g.Tensors = append(g.Tensors, *t)
	}
	return g, nil
}

// NamesTable says whether the model's own keys speak of a table of n-gram rows, which then is in a second file or in this one.
func (g *GGUF) NamesTable() bool {
	arch, _ := g.get("general.architecture").([]byte)
	return g.has(decode(arch) + ".ple.ngram_size")
}

// CheckTable looks at a model's second file, its table of n-gram rows, as at the first one: all of its header, and that the table is in it.
func CheckTable(path string) error {
	h, err := modelgate.File(path)
	if err != nil {
		return refuse("%v", err)
	}
	if !h.Has("per_layer_token_embd.weight") {
		return refuse("%s has no per_layer_token_embd.weight: it isn't a model's table of n-gram rows", path)
	}
	return nil
}

func le64(b []byte) uint64 { return binary.LittleEndian.Uint64(b) }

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
// offset counts from the data section, which is aligned again). It gives the copy's sha256.
func (g *GGUF) WriteWith(out, key string, text []byte) (sum string, err error) {
	if g.kv[key].kind != kindString {
		return "", refuse("%s is not a string key of this file", key)
	}
	src, err := os.Open(g.Path)
	if err != nil {
		return "", err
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
			return "", err
		}
	}
	if err := piece(g.tiStart, g.tiEnd); err != nil {
		return "", err
	}
	head.Write(make([]byte, (g.align-int64(head.Len())%g.align)%g.align))
	h := sha256.New()
	err = writeFile(out, func(w io.Writer) error {
		w = io.MultiWriter(w, h)
		if _, err := w.Write(head.Bytes()); err != nil {
			return err
		}
		_, err := io.Copy(w, io.NewSectionReader(src, g.data, g.Size-g.data))
		return err
	})
	return hex.EncodeToString(h.Sum(nil)), err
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
		err = access.Like(f, path)
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	return err
}
