package modelgate

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// smallTestFile writes a GGUF file of these keys, and of F32 tensors with these dimensions.
func smallTestFile(t *testing.T, keys []kv, tensors []Tensor) string {
	t.Helper()
	var b bytes.Buffer
	put := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { put(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	put(uint32(3))
	put(uint64(len(tensors)))
	put(uint64(len(keys)))
	for _, k := range keys {
		str(k.name)
		switch v := k.v.(type) {
		case string:
			put(uint32(typeText))
			str(v)
		case uint32:
			put(uint32(typeU32))
			put(v)
		case float32:
			put(uint32(typeF32))
			put(v)
		case []uint32:
			put([]uint32{typeList, typeU32})
			put(uint64(len(v)))
			put(v)
		case []bool:
			put([]uint32{typeList, 7})
			put(uint64(len(v)))
			put(v)
		}
	}
	at := uint64(0)
	for _, x := range tensors {
		str(x.Name)
		put(uint32(len(x.Dims)))
		put(x.Dims)
		put(x.Type)
		put(at)
		n := uint64(4)
		for _, d := range x.Dims {
			n *= d
		}
		at += (n + 31) / 32 * 32
	}
	b.Write(make([]byte, uint64(32-b.Len()%32)%32+at))
	p := filepath.Join(t.TempDir(), "f.gguf")
	if err := os.WriteFile(p, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// Gemma 4's small model for guesses beside a big one.  tests/gemma_mtp_test.py asks the engines the same.
func TestSmall(t *testing.T) {
	own := func(family string, layers uint32, pattern []bool, more ...kv) []kv {
		p := family + "."
		l := []kv{{"general.architecture", family}, {p + "block_count", layers}, {p + "attention.head_count", uint32(2)},
			{p + "attention.head_count_kv", []uint32{2, 2, 1}}, {p + "attention.sliding_window_pattern", pattern},
			{p + "attention.key_length", uint32(64)}, {p + "attention.key_length_swa", uint32(32)}, {p + "attention.sliding_window", uint32(9)},
			{p + "rope.freq_base", float32(1e6)}}
	next:
		for _, m := range more { // in place of the one there, or one more; nil: none
			for i := range l {
				if l[i].name == p+m.name || l[i].name == m.name {
					if l[i].v = m.v; m.v == nil {
						l = append(l[:i:i], l[i+1:]...)
					}
					continue next
				}
			}
			l = append(l, kv{p + m.name, m.v})
		}
		return l
	}
	kinds := []bool{true, true, false}
	big := func(more ...kv) string {
		return smallTestFile(t, own(smallModel, 3, kinds, append([]kv{{"embedding_length", uint32(64)}}, more...)...), []Tensor{{Name: "token_embd.weight", Dims: []uint64{64, 8}}})
	}
	sizes := []kv{{"embedding_length", uint32(32)}, {"feed_forward_length", uint32(96)}, {"embedding_length_out", uint32(64)}, {"nextn_predict_layers", uint32(3)}}
	tensors := func(change ...Tensor) []Tensor {
		at := map[string]uint64{"ONE": 1, "D": 32, "F": 96, "W": 64, "W2": 128, "V": 8, "HG": 32}
		var l []Tensor
		add := func(prefix string, rows []smallTensor) {
			for _, r := range rows {
				x := Tensor{Name: prefix + r.name, Dims: []uint64{at[r.values], at[r.rows]}}
				if r.rows == "ONE" {
					x.Dims = x.Dims[:1]
				}
				for _, c := range change {
					if c.Name == x.Name {
						x = c
					}
				}
				if x.Dims != nil {
					l = append(l, x)
				}
			}
		}
		add("", smallTops)
		for i, s := range kinds {
			if at["HD"] = 64; s {
				at["HD"] = 32
			}
			at["Q"] = 2 * at["HD"]
			add("blk."+string(rune('0'+i))+".", smallLayers)
		}
		return l
	}
	file := func(more ...kv) string {
		return smallTestFile(t, own(smallFile, 3, kinds, append(append([]kv{}, sizes...), more...)...), tensors())
	}
	with := func(change Tensor) string {
		return smallTestFile(t, own(smallFile, 3, kinds, sizes...), tensors(change))
	}
	model := big()
	for _, c := range []struct{ name, model, file, want string }{
		{"its own", model, file(), ""},
		{"none", model, filepath.Join(t.TempDir(), "x"), layerOpen},
		{"the model itself", model, model, layerArch},
		{"a model of another size", smallTestFile(t, own(smallModel, 3, kinds), []Tensor{{Name: "token_embd.weight", Dims: []uint64{128, 8}}}), file(), smallWidth},
		{"another width", model, file(kv{"embedding_length_out", uint32(128)}), smallWidth},
		{"no width", model, file(kv{"embedding_length", nil}), smallKey + "embedding_length"},
		{"an odd width", model, file(kv{"embedding_length", uint32(33)}), smallKey + "embedding_length"},
		{"too many layers", model, file(kv{"block_count", uint32(9)}), smallKey + "block_count"},
		{"another window", model, file(kv{"attention.sliding_window", uint32(10)}), layerKey + "attention.sliding_window"},
		{"another base", model, file(kv{"rope.freq_base", float32(1e5)}), layerKey + "rope.freq_base"},
		{"another type", model, file(kv{"rope.freq_base", uint32(1e6)}), "a value of a type that this key does not have"},
		{"more heads", model, file(kv{"attention.head_count", uint32(4)}), smallNoHeads},
		{"other KV heads", model, file(kv{"attention.head_count_kv", []uint32{2, 2, 2}}), smallNoHeads},
		{"no KV heads", model, file(kv{"attention.head_count_kv", []uint32{2, 0, 1}}), smallNoHeads},
		{"a short list", model, file(kv{"attention.head_count_kv", []uint32{2, 2}}), smallKey + smallKVs},
		{"no pattern", model, file(kv{"attention.sliding_window_pattern", nil}), smallKey + smallPattern},
		{"a model without global layers", big(kv{"attention.sliding_window_pattern", []bool{true, true, true}}), file(), smallNoHeads},
		{"without a tensor", model, with(Tensor{Name: "blk.1.ffn_up.weight"}), smallNoTensor + "blk.1.ffn_up.weight"},
		{"another shape", model, with(Tensor{Name: "blk.2.attn_q.weight", Dims: []uint64{32, 64}}), smallNoTensor + "blk.2.attn_q.weight"},
		{"another vocabulary", model, with(Tensor{Name: "token_embd.weight", Dims: []uint64{32, 9}}), smallNoTensor + "token_embd.weight"},
		{"a norm of halves", model, with(Tensor{Name: "output_norm.weight", Dims: []uint64{32}, Type: 1}), smallNoTensor + "output_norm.weight"},
	} {
		err := Layer([]string{c.model}, c.file)
		if (err == nil) != (c.want == "") || err != nil && !strings.HasSuffix(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.name, err, c.want)
		}
	}
	if !Alone([]string{model}) {
		t.Error("a Gemma 4 model can have such a file")
	}
}
