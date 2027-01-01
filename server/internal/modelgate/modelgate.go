// Package modelgate is the one gate for model files as this server and tie have it: a GGUF file's whole header is looked at, whoever
// uses which part of it, before anything of it is used.  The engines have the same gate (shared/model_gate.asm, aarch64/model_gate.s),
// with the same reasons, types and limits (shared/model_rules.inc; rules.go is written from it), and refuse the same files with the
// same line: tests/gate/gate_test.py holds all of them against one reference.
package modelgate

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"io"
	"math/bits"
	"os"
	"strings"
)

// Refused says why a file is none that an engine takes: the reason's number, and the key or the tensor that it is about.
type Refused struct {
	Why  int
	what string // "key", "tensor" or nothing
	name string // its first 64 bytes, as they are shown
	at   uint64 // where its name stands, and how long that is
	long uint64
}

func (e *Refused) Error() string {
	s := "model file"
	if e.what != "" {
		s += ", " + e.what + " " + e.name
	}
	return s + ": " + reasons[e.Why]
}

// Key is a key and where its value stands in the file, behind its type: From to To.  A list has the type of its entries and
// their number, and its place is that of the entries.
type Key struct {
	Name     string // "" if it is longer than anybody asks for
	Type     uint32
	Of       uint32
	Count    uint64
	From, To int64
	Start    int64 // of the whole entry
}

// Tensor is a tensor with its place in the file.
type Tensor struct {
	Name     string
	Dims     []uint64
	Type     uint32
	At, Size uint64

	NameAt, NameLen uint64
}

// Header is what the gate has looked at.
type Header struct {
	Keys       []Key
	Tensors    []Tensor
	List, Data int64 // where the list of the tensors begins, and where their data does
	End        int64 // the list's end
	Align      int64
}

const (
	typeU32, typeF32, typeText, typeList = 4, 6, 8, 9
	nameMost                             = 1024 // bytes of a name that are kept
)

// Width is the size of a value of a type, 0 for texts, lists and what GGUF doesn't have.
func Width(t uint32) uint64 {
	if t < uint32(len(widths)) {
		return widths[t]
	}
	return 0
}

var widths = [...]uint64{1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8}

type cursor struct {
	file     io.ReaderAt
	r        *bufio.Reader
	at, size uint64
	what     string
	name     []byte
	named    uint64
	long     uint64
	err      error
}

func (c *cursor) refuse(why int) error {
	if c.err != nil {
		return c.err
	}
	shown := make([]byte, min(len(c.name), 64))
	for i := range shown {
		if shown[i] = '?'; c.name[i] >= 0x21 && c.name[i] <= 0x7e {
			shown[i] = c.name[i]
		}
	}
	c.err = &Refused{why, c.what, string(shown), c.named, c.long}
	return c.err
}

func (c *cursor) left(n uint64) bool {
	if c.err == nil && n > c.size-c.at {
		c.refuse(short)
	}
	return c.err == nil
}

func (c *cursor) skip(n uint64) {
	if !c.left(n) {
		return
	}
	if c.at += n; n > uint64(c.r.Buffered()) { // (what is long isn't read)
		c.r.Reset(io.NewSectionReader(c.file, int64(c.at), int64(c.size-c.at)))
	} else {
		c.r.Discard(int(n))
	}
}

func (c *cursor) take(n uint64) []byte {
	b := make([]byte, n)
	if c.left(n) {
		if _, err := io.ReadFull(c.r, b); err != nil {
			c.refuse(read)
		}
		c.at += n
	}
	return b
}

// number is a little-endian number of n bytes, 0 where the file has ended.
func (c *cursor) number(n int) uint64 {
	if !c.left(uint64(n)) {
		return 0
	}
	b, err := c.r.Peek(n)
	if err != nil {
		c.refuse(read)
		return 0
	}
	v := uint64(binary.LittleEndian.Uint32(b))
	if n == 8 {
		v = binary.LittleEndian.Uint64(b)
	}
	c.r.Discard(n)
	c.at += uint64(n)
	return v
}

func (c *cursor) u32() uint32 { return uint32(c.number(4)) }
func (c *cursor) u64() uint64 { return c.number(8) }

// length is that of a text that follows and lies inside the file.
func (c *cursor) length() uint64 {
	n := c.u64()
	if c.err == nil && n > textMost {
		c.refuse(long)
	}
	if !c.left(n) {
		return 0
	}
	return n
}

func (c *cursor) called(what string) []byte {
	c.about("", nil, 0, 0)
	n := c.length()
	if c.err != nil {
		return nil
	}
	at := c.at
	c.about(what, c.take(n), at, n)
	return c.name
}

func (c *cursor) about(what string, name []byte, at, n uint64) {
	c.what, c.name, c.named, c.long = what, name, at, n
}

func (c *cursor) values(t uint32, n uint64) {
	switch {
	case c.err != nil:
	case t == typeText:
		for first := c.at; n > 0 && c.err == nil; n-- {
			c.skip(c.length())
			if c.err == nil && c.at-first >= 1<<32 {
				c.refuse(long)
			}
		}
	case Width(t) == 0:
		c.refuse(value)
	case n > c.size/Width(t):
		c.refuse(short)
	default:
		c.skip(n * Width(t))
	}
}

// one is the number that a key has as its only value; 0 for a text.
func (c *cursor) one(t uint32) (v uint64) {
	if Width(t) == 0 {
		c.values(t, 1)
		return 0
	}
	for i, b := range c.take(Width(t)) {
		v |= uint64(b) << (8 * i)
	}
	return v
}

// row is what a key's value may be: sets of bits by GGUF's types, for one value and for the entries of a list, and the ends of
// one number, a FLOAT32's by its bits.
type row struct {
	one, each uint32
	low, high uint64
}

// fits holds a key's value against its row, which stands under the name behind the family's.
func (c *cursor) fits(k *Key, v uint64) {
	_, name, _ := strings.Cut(k.Name, ".")
	r, ok := rows[name]
	switch {
	case c.err != nil || !ok:
	case k.Type == typeList:
		if r.each>>k.Of&1 == 0 {
			c.refuse(keytype)
		}
	case r.one>>k.Type&1 == 0:
		c.refuse(keytype)
	case k.Type == typeText:
	case k.Type == typeF32 && v>>23&255 == 255, v < r.low, v > r.high:
		c.refuse(outOfRange)
	}
}

// seen is the names that were there: a long one by its fingerprint.
type seen map[string]bool

func (s seen) twice(name []byte) bool {
	k := string(name)
	if len(name) > nameMost {
		h := sha256.Sum256(name)
		k = "\x00" + string(h[:]) + strings.Repeat("\x00", nameMost)
	}
	was := s[k]
	s[k] = true
	return was
}

func kept(name []byte) string {
	if len(name) > nameMost {
		return ""
	}
	return string(name)
}

// File looks at the file at path.
func File(path string) (*Header, error) {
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
		return nil, &Refused{Why: read}
	}
	return Look(f, st.Size())
}

// Look looks at a file of size bytes.
func Look(r io.ReaderAt, size int64) (*Header, error) { return look(r, size, 0, tensorsMost) }

// LookBeside looks at a file that stands beside a model (--mtp): all of its layers may be for drafts.
func LookBeside(r io.ReaderAt, size int64) (*Header, error) {
	return lookAt(r, size, 0, tensorsMost, true)
}

// look: with a least alignment and room for so many tensors, as the engines' gates have them.
func look(r io.ReaderAt, size int64, least, room uint64) (*Header, error) {
	return lookAt(r, size, least, room, false)
}

func lookAt(r io.ReaderAt, size int64, least, room uint64, beside bool) (*Header, error) {
	c := &cursor{file: r, r: bufio.NewReaderSize(io.NewSectionReader(r, 0, size), 1<<16), size: uint64(size)}
	if size < 4 || string(c.take(4)) != "GGUF" {
		return nil, c.refuse(magic)
	}
	if v := c.u32(); c.err == nil && v != 3 {
		return nil, c.refuse(version)
	}
	tensors, keys := c.u64(), c.u64()
	if c.err == nil && (tensors > min(room, tensorsMost) || keys > keysMost) {
		return nil, c.refuse(many)
	}
	h := &Header{Align: int64(max(least, 32))}
	names := seen{}
	layers, drafts := uint64(1)<<32, uint64(0) // the fewest layers, and the most of them for drafts, whatever family's
	for ; keys > 0 && c.err == nil; keys-- {
		k := Key{Start: int64(c.at)}
		name := c.called("key")
		if c.err == nil && names.twice(name) {
			return nil, c.refuse(key2)
		}
		k.Name, k.Type, k.From = kept(name), c.u32(), int64(c.at)
		switch {
		case c.err != nil:
		case k.Name == "general.alignment":
			var a uint32
			if k.Type == typeU32 {
				a = c.u32()
			}
			if c.err == nil && (a == 0 || a&(a-1) != 0) {
				return nil, c.refuse(align)
			}
			h.Align = int64(max(least, uint64(a)))
		case k.Type == typeList:
			k.Of = c.u32()
			if c.err == nil && k.Of == typeList {
				return nil, c.refuse(value)
			}
			k.Count = c.u64()
			k.From = int64(c.at)
			c.values(k.Of, k.Count)
			c.fits(&k, 0)
		default:
			v := c.one(k.Type)
			c.fits(&k, v)
			switch _, name, _ := strings.Cut(k.Name, "."); name {
			case "block_count":
				layers = min(layers, v)
			case "nextn_predict_layers":
				drafts = max(drafts, v)
			}
		}
		k.To = int64(c.at)
		h.Keys = append(h.Keys, k)
	}
	if c.err == nil && drafts >= layers && !beside {
		c.about("", nil, 0, 0)
		return nil, c.refuse(allDrafts)
	}
	h.List = int64(c.at)
	names = seen{}
	var shown [][]byte // each tensor's name, for the second round
	for ; tensors > 0 && c.err == nil; tensors-- {
		name := c.called("tensor")
		t := Tensor{Name: kept(name), NameAt: c.named, NameLen: c.long}
		n := c.u32()
		if c.err == nil && (n < 1 || n > 4) {
			return nil, c.refuse(dims)
		}
		for ; n > 0 && c.err == nil; n-- {
			d := c.u64()
			if c.err == nil && d == 0 {
				return nil, c.refuse(empty)
			}
			t.Dims = append(t.Dims, d)
		}
		t.Type = c.u32()
		if c.err != nil {
			break
		}
		b, ok := Blocks[t.Type]
		if !ok {
			return nil, c.refuse(kind)
		}
		if t.Dims[0]%b[0] != 0 {
			return nil, c.refuse(blocks)
		}
		count, over := uint64(1), uint64(0)
		for _, d := range t.Dims {
			var hi uint64
			hi, count = bits.Mul64(count, d)
			over |= hi
		}
		hi, bytes := bits.Mul64(count/b[0], b[1])
		if over|hi != 0 {
			return nil, c.refuse(wrap)
		}
		if names.twice(name) {
			return nil, c.refuse(twice)
		}
		t.At, t.Size = c.u64(), bytes
		h.Tensors, shown = append(h.Tensors, t), append(shown, name[:min(len(name), 64)])
	}
	if c.err != nil {
		return nil, c.err
	}
	h.End = int64(c.at)
	a := uint64(h.Align)
	data := (c.at + a - 1) / a * a
	h.Data = int64(data)
	c.about("", nil, 0, 0)
	if len(h.Tensors) == 0 {
		return h, nil
	}
	if data > c.size {
		return nil, c.refuse(outside)
	}
	for i := range h.Tensors {
		t := &h.Tensors[i]
		c.about("tensor", shown[i], t.NameAt, t.NameLen)
		at := t.At + data
		if at%16 != 0 {
			return nil, c.refuse(place)
		}
		if at < data || at > c.size || t.Size > c.size-at {
			return nil, c.refuse(outside)
		}
		t.At = at
		for j := range i {
			if o := &h.Tensors[j]; at < o.At+o.Size && o.At < at+t.Size {
				return nil, c.refuse(over)
			}
		}
	}
	return h, nil
}

// NoGGUF says of an error that the file is another kind of file, or a GGUF file of another version.
func NoGGUF(err error) bool {
	var no *Refused
	return errors.As(err, &no) && (no.Why == magic || no.Why == version)
}

// Key is the key of this name, or nil.
func (h *Header) Key(name string) *Key {
	for i := range h.Keys {
		if h.Keys[i].Name == name && name != "" {
			return &h.Keys[i]
		}
	}
	return nil
}

// Has says whether there is a tensor of this name.
func (h *Header) Has(name string) bool {
	for i := range h.Tensors {
		if h.Tensors[i].Name == name {
			return true
		}
	}
	return false
}

// Value is what stands in the file for a key: a number's bytes, the entries of a list, and of a text the text alone.
func (k *Key) Value(r io.ReaderAt) ([]byte, error) {
	at := k.From
	if k.Type == typeText {
		at += 8
	}
	b := make([]byte, k.To-at)
	if n, err := r.ReadAt(b, at); n < len(b) {
		return nil, err
	}
	return b, nil
}

// Text is the value of a key that is a text; "" and false for any other.
func (h *Header) Text(r io.ReaderAt, name string) (string, bool) {
	k := h.Key(name)
	if k == nil || k.Type != typeText {
		return "", false
	}
	b, err := k.Value(r)
	return string(b), err == nil
}
