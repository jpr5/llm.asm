package modelgate

import (
	"encoding/binary"
	"fmt"
	"os"
	"slices"
)

// A Gemma 4 model's file for guesses is a small model of its own, which reads the keys and values that the big one keeps: other rules
// than for a layer of the model's own kind (layer.go).  shared/gemma_mtp_rules.inc has them, layer_small_rules.go is written from it, and
// shared/gemma_mtp.inc and aarch64/gemma_mtp.inc ask the same in the engines, in the same words.  From the weights they ask alone: that
// no number is an infinity or a NaN, and that the divisors of the positions are the model's.

type smallSize struct {
	key, is    string
	step, most uint32
}

type smallTensor struct{ name, values, rows, kind string }

// small looks at such a file, whose header is h, against the model's files, the first one's header being own.
func small(model []string, own *Header, ownFile *os.File, h *Header, f *os.File, no func(string, ...any) error) error {
	if a, _ := h.Text(f, "general.architecture"); a != smallFile {
		return no(layerArch)
	}
	num := map[string]uint32{}
	for _, s := range smallSizes {
		v, ok := h.nth(f, smallFile+"."+s.key, 0)
		if !ok || v > s.most || v < s.step || v%s.step != 0 {
			return no("%s%s", smallKey, s.key)
		}
		num[s.is] = v
	}
	var width, tokens uint64 // the model's embedding, in whichever of its files
	for _, m := range model {
		g, l, err := opened(m)
		if err != nil {
			return err
		}
		g.Close()
		if t := l.tensor("token_embd.weight"); t != nil {
			width, tokens = t.Dims[0], dim(t, 1)
			break
		}
	}
	if width != uint64(num["W"]) {
		return no(smallWidth)
	}
	for _, name := range smallSame {
		a, b := h.Key(smallFile+"."+name), own.Key(smallModel+"."+name)
		if a == nil || b == nil {
			continue
		}
		v, err := a.Value(f)
		w, err2 := b.Value(ownFile)
		if err != nil || err2 != nil || a.Type != b.Type || b.Type < 4 || b.Type > 6 || !slices.Equal(v, w) {
			return no("%s%s", layerKey, name)
		}
	}
	if n, ok := own.nth(ownFile, smallModel+"."+smallHeads, 0); !ok || num["H"] > n {
		return no(smallNoHeads)
	}
	layers, _ := own.nth(ownFile, smallModel+"."+smallCount, 0)
	slides := make([]bool, num["N"])
	for i := range slides {
		s, ok := h.nth(f, smallFile+"."+smallPattern, uint64(i))
		if !ok {
			return no("%s%s", smallKey, smallPattern)
		}
		slides[i] = s != 0
		heads, ok := h.nth(f, smallFile+"."+smallKVs, uint64(i))
		if !ok {
			return no("%s%s", smallKey, smallKVs)
		}
		if heads == 0 || num["H"]%heads != 0 {
			return no(smallNoHeads)
		}
		j := int64(layers) - 1 // the model's last layer of this kind
		for ; j >= 0; j-- {
			if s, ok := own.nth(ownFile, smallModel+"."+smallPattern, uint64(j)); !ok || s != 0 == slides[i] {
				if !ok {
					j = -1
				}
				break
			}
		}
		if j < 0 {
			return no(smallNoHeads)
		}
		if n, ok := own.nth(ownFile, smallModel+"."+smallKVs, uint64(j)); !ok || n != heads {
			return no(smallNoHeads)
		}
	}
	at := map[string]uint64{"ONE": 1, "D": uint64(num["D"]), "F": uint64(num["F"]), "W": width, "W2": 2 * width, "V": tokens, "HG": uint64(num["HG"] / 2)}
	look := func(prefix string, l []smallTensor) error {
		for _, t := range l {
			g := h.tensor(prefix + t.name)
			vector := t.kind == "VEC" || t.kind == "DIV" // (F32; a matrix may be of any type that the engine reads)
			if g == nil || len(g.Dims) > 2 || dim(g, 0) != at[t.values] || dim(g, 1) != at[t.rows] || vector && g.Type != 0 {
				return no("%s%s", smallNoTensor, prefix+t.name)
			}
		}
		return nil
	}
	if err := look("", smallTops); err != nil {
		return err
	}
	for i, s := range slides {
		at["HD"] = uint64(num["HG"])
		if s {
			at["HD"] = uint64(num["HS"])
		}
		at["Q"] = at["HD"] * uint64(num["H"])
		if err := look(fmt.Sprintf("blk.%d.", i), smallLayers); err != nil {
			return err
		}
	}
	return nil
}

// nth is a key's whole number, of a list the i-th.
func (h *Header) nth(f *os.File, name string, i uint64) (uint32, bool) {
	k := h.Key(name)
	if k == nil || k.Type == typeText {
		return 0, false
	}
	b, err := k.Value(f)
	if err != nil {
		return 0, false
	}
	t := k.Type
	if t == typeList {
		if i >= k.Count {
			return 0, false
		}
		t = k.Of
	} else {
		i = 0
	}
	switch {
	case (t == 4 || t == 5) && uint64(len(b)) >= 4*i+4:
		return binary.LittleEndian.Uint32(b[4*i:]), true
	case t == 7 && uint64(len(b)) > i:
		return uint32(b[i]), true
	}
	return 0, false
}

func (h *Header) tensor(name string) *Tensor {
	for i := range h.Tensors {
		if h.Tensors[i].Name == name {
			return &h.Tensors[i]
		}
	}
	return nil
}

// dim is a tensor's i-th dimension, 1 where it has none.
func dim(t *Tensor, i int) uint64 {
	if i < len(t.Dims) {
		return t.Dims[i]
	}
	return 1
}
