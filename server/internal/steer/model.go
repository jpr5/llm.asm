package steer

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"slices"
	"strings"
)

// Model is what a model's GGUF file says of itself, as far as a steering file has to fit it.
type Model struct {
	Arch   string // general.architecture
	Name   string // general.name, or empty
	Width  int    // embedding_length
	Layers int    // block_count
}

// kinds are the models that the engines steer, by general.architecture, with the names that steering files have for
// them: the model_type of Hugging Face's config.json, or llama.cpp's own.
var kinds = map[string][]string{
	"qwen3": {"qwen3"},
}

// streams are models that carry several copies of the residual stream: the ones that fold is for.
var streams = []string{"deepseek41"}

// plain is a name without case and signs, so that qwen3_moe, Qwen3-MoE and qwen3moe are one.
func plain(s string) string {
	return strings.Map(func(r rune) rune {
		if r >= 'a' && r <= 'z' || r >= '0' && r <= '9' {
			return r
		}
		return -1
	}, strings.ToLower(s))
}

// For says whether the file can steer this model, and adds a warning if it names another one.
func (f *File) For(m *Model) error {
	names, ok := kinds[m.Arch]
	switch {
	case f.Place == fold && !slices.Contains(streams, m.Arch):
		return fmt.Errorf("the file steers at %s, a place that only models with several copies of the residual stream have, and this model (%q) has one", fold, m.Arch)
	case !ok:
		return fmt.Errorf("this model is %q, and TIE doesn't steer that kind yet", m.Arch)
	case f.Hint != "" && plain(f.Hint) != plain(m.Arch) && !slices.ContainsFunc(names, func(n string) bool { return plain(n) == plain(f.Hint) }):
		return fmt.Errorf("the file is for %q models (controlvector.model_hint), and this model is %q", f.Hint, m.Arch)
	case f.Width != m.Width:
		return fmt.Errorf("the file is for models of width %d, and this model's is %d", f.Width, m.Width)
	case f.Layers[len(f.Layers)-1] >= m.Layers:
		return fmt.Errorf("the file has a direction for layer %d, and this model has the layers 0 to %d", f.Layers[len(f.Layers)-1], m.Layers-1)
	}
	base := strings.TrimSuffix(plain(path.Base(f.Base)), "gguf")
	if name := plain(m.Name); f.Base != "" && name != "" && !strings.Contains(base, name) && !strings.Contains(name, base) {
		f.warn("the file says that it was made for %q, and this model calls itself %q: a direction fits the model it was made from", f.Base, m.Name)
	}
	return nil
}

// ErrNoGGUF: the model is in another format, which doesn't say what a steering file could be held to.
var ErrNoGGUF = errors.New("not a GGUF file of version 2 or 3")

var errModel = errors.New("the model's GGUF header can't be read")

// ReadModel reads the head of a model's GGUF file, no further than it has to.
func ReadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return readModel(bufio.NewReaderSize(f, 1<<16))
}

func readModel(r *bufio.Reader) (*Model, error) {
	le := binary.LittleEndian
	bad := false
	take := func(n int) []byte { // up to maxString
		b := make([]byte, n)
		if _, err := io.ReadFull(r, b); err != nil {
			bad = true
		}
		return b
	}
	skip := func(n uint64) {
		for n > 0 && !bad {
			part := min(n, 1<<20)
			if _, err := r.Discard(int(part)); err != nil {
				bad = true
			}
			n -= part
		}
	}
	u32 := func() uint32 { return le.Uint32(take(4)) }
	u64 := func() uint64 { return le.Uint64(take(8)) }
	head := take(24)
	if v := le.Uint32(head[4:]); bad || string(head[:4]) != "GGUF" || v != 2 && v != 3 {
		return nil, ErrNoGGUF
	}
	m := &Model{}
	numbers := map[string]int{}
	for n := le.Uint64(head[16:]); n > 0 && !bad; n-- {
		size := u64()
		if size > maxString {
			return nil, errModel
		}
		key, typ := string(take(int(size))), u32()
		if bytes, ok := sizes[typ]; ok {
			var w [8]byte
			copy(w[:], take(bytes))
			if v := le.Uint64(w[:]); (typ == tU32 || typ == tI32 || typ == tU64 || typ == tI64) && v < 1<<31 {
				numbers[key] = int(v)
			}
		} else if typ == tString {
			if size = u64(); size <= maxString && (key == "general.architecture" || key == "general.name") {
				if s := string(take(int(size))); key == "general.name" {
					m.Name = s
				} else {
					m.Arch = s
				}
			} else {
				skip(size)
			}
		} else if typ == tArray {
			of, count := u32(), u64()
			if bytes, ok := sizes[of]; ok && count < 1<<40 {
				skip(count * uint64(bytes))
			} else if of == tString {
				for ; count > 0 && !bad; count-- {
					skip(u64())
				}
			} else {
				bad = true
			}
		} else {
			bad = true
		}
		m.Width, m.Layers = numbers[m.Arch+".embedding_length"], numbers[m.Arch+".block_count"]
		if m.Width > 0 && m.Layers > 0 && !strings.HasPrefix(key, "general.") { // those come first, the name with them
			return m, nil
		}
	}
	if m.Arch == "" || bad {
		return nil, errModel
	}
	return nil, fmt.Errorf("the model file names no %s.embedding_length and block_count", m.Arch)
}
