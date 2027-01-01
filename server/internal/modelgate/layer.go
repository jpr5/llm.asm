package modelgate

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
)

// A model whose guessing layer lies in a file of its own (mtp-NAME.gguf, the engines' --mtp): when that file is this model's.
// shared/mtp_rules.inc has the rules, layer_rules.go is written from it, and shared/parts_mtp.inc and aarch64/parts_mtp.inc ask the
// same in the engines, in the same words.  One thing more they ask alone, from the weights: that the file's embedding is the model's.

// Layer looks at such a file, all of its header (the gate) and against the model's files, in their order.
func Layer(model []string, file string) error {
	own, ownFile, family, layers, err := alone(model)
	if err != nil {
		return err
	}
	defer ownFile.Close()
	no := func(format string, v ...any) error {
		return fmt.Errorf("the guessing layer's file %s "+format, append([]any{file}, v...)...)
	}
	look := Look
	if family == smallModel {
		look = LookBeside
	}
	f, h, err := openedBy(file, look)
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, os.ErrPermission) {
		return no(layerOpen)
	}
	if err != nil {
		return fmt.Errorf("the guessing layer's file %s: %w", file, err)
	}
	defer f.Close()
	if family == smallModel {
		return small(model, own, ownFile, h, f, no)
	}
	if a, _ := h.Text(f, "general.architecture"); a != family {
		return no(layerArch)
	}
	n, _ := h.count(f, family+"."+layerCounts[0])
	guess, _ := h.count(f, family+"."+layerCounts[1])
	if n != layers+1 || guess != 1 {
		return no(layerLayers)
	}
	for i := range h.Keys {
		k := &h.Keys[i]
		name, its := strings.CutPrefix(k.Name, family+".")
		if !its || name == layerCounts[0] || name == layerCounts[1] {
			continue
		}
		o := own.Key(k.Name)
		if o == nil {
			continue
		}
		a, err := k.Value(f)
		b, err2 := o.Value(ownFile)
		if err != nil || err2 != nil {
			return errors.Join(err, err2)
		}
		if k.Type == typeList && o.Type == typeList { // one entry for each layer, the file's one more: the others are the model's
			if n, each := perLayer(b, uint64(layers)); each == 0 {
				continue
			} else if m, e := perLayer(a, uint64(layers)+1); m != n || e != each {
				continue
			} else {
				a, b = a[12:12+int(each)*int(layers)], b[12:]
			}
		}
		if k.Type != o.Type || !bytes.Equal(a, b) {
			return no("%s%s", layerKey, k.Name)
		}
	}
	if !h.Has(fmt.Sprintf("blk.%d.nextn.eh_proj.weight", layers)) {
		return no(layerNone)
	}
	return nil
}

// perLayer gives the type of a list's entries and the bytes of one; 0 bytes: it hasn't n of them, or they have no one size.
func perLayer(b []byte, n uint64) (kind uint32, size uint64) {
	if len(b) < 12 || binary.LittleEndian.Uint64(b[4:]) != n || n == 0 || (uint64(len(b))-12)%n != 0 {
		return 0, 0
	}
	kind = binary.LittleEndian.Uint32(b)
	if kind == typeText || kind == typeList {
		return 0, 0
	}
	return kind, (uint64(len(b)) - 12) / n
}

// Alone: a model whose guessing layer can be one of these files: of a family that has them, and without the layer inside.
func Alone(model []string) bool {
	_, f, _, _, err := alone(model)
	if err != nil {
		return false
	}
	f.Close()
	return true
}

// alone gives the header of the model's first file, which has its keys, its family and its layers.
func alone(model []string) (h *Header, f *os.File, family string, layers uint32, err error) {
	if len(model) == 0 {
		return nil, nil, "", 0, os.ErrNotExist
	}
	f, h, err = opened(model[0])
	if NoGGUF(err) {
		return nil, nil, "", 0, errors.New(layerKind)
	}
	if err != nil {
		return nil, nil, "", 0, fmt.Errorf("%s: %w", model[0], err)
	}
	family, _ = h.Text(f, "general.architecture")
	layers, ok := h.count(f, family+"."+layerCounts[0])
	inside, _ := h.count(f, family+"."+layerCounts[1])
	switch {
	case !slices.Contains(layerFamilies, family) && family != smallModel || !ok:
		err = errors.New(layerKind)
	case inside != 0:
		err = errors.New(layerTwo)
	}
	if err != nil {
		f.Close()
		return nil, nil, "", 0, err
	}
	return h, f, family, layers, nil
}

func opened(path string) (*os.File, *Header, error) { return openedBy(path, Look) }

func openedBy(path string, look func(io.ReaderAt, int64) (*Header, error)) (*os.File, *Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err == nil {
		var h *Header
		if h, err = look(f, st.Size()); err == nil {
			return f, h, nil
		}
	}
	f.Close()
	return nil, nil, err
}

// count is a key's whole number of 32 bits.
func (h *Header) count(f *os.File, name string) (uint32, bool) {
	k := h.Key(name)
	if k == nil || k.Type == typeText || k.Type == typeList {
		return 0, false
	}
	b, err := k.Value(f)
	if err != nil || len(b) != 4 {
		return 0, false
	}
	return binary.LittleEndian.Uint32(b), true
}
