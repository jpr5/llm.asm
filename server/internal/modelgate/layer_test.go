package modelgate

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type kv struct {
	name string
	v    any // a text, a number, or a list of them
}

// ggufFile writes a file of these keys, and of these tensors with four numbers each.
func ggufFile(t *testing.T, name string, keys []kv, tensors ...string) string {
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
		case []bool:
			put(uint32(typeList))
			put(uint32(7))
			put(uint64(len(v)))
			put(v)
		}
	}
	for i, n := range tensors {
		str(n)
		put(uint32(1))
		put(uint64(4))
		put(uint32(0))
		put(uint64(32 * i))
	}
	b.Write(make([]byte, 32-b.Len()%32+32*len(tensors)))
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLayer(t *testing.T) {
	base := func(more ...kv) []kv {
		l := []kv{{"general.architecture", "qwen35"}, {"qwen35.embedding_length", uint32(256)}, {"qwen35.rope.freq_base", float32(1e7)}, {"qwen35.kind", "a"}}
		for _, m := range more { // in place of the one there, or one more
			found := false
			for i := range l {
				if l[i].name == m.name {
					l[i], found = m, true
				}
			}
			if !found {
				l = append(l, m)
			}
		}
		return l
	}
	const eh = "blk.4.nextn.eh_proj.weight"
	n4, n5, one := kv{"qwen35.block_count", uint32(4)}, kv{"qwen35.block_count", uint32(5)}, kv{"qwen35.nextn_predict_layers", uint32(1)}
	model := ggufFile(t, "model.gguf", base(n4, kv{"qwen35.recurrent", make([]bool, 4)}), "token_embd.weight")
	good := ggufFile(t, "mtp.gguf", base(n5, one, kv{"qwen35.recurrent", make([]bool, 5)}, kv{"qwen35.more", uint32(3)}), eh)
	text := filepath.Join(t.TempDir(), "text")
	os.WriteFile(text, []byte(strings.Repeat("no model\n", 9)), 0o644)
	for _, c := range []struct{ name, model, file, want string }{
		{"its own", model, good, ""},
		{"none", model, good + "x", "cannot be opened"},
		{"a text", model, text, "not a GGUF file"},
		{"the model itself", model, model, "does not have the one layer behind this model's last one"},
		{"another family", model, ggufFile(t, "f", []kv{{"general.architecture", "qwen35moe"}}, eh), "general.architecture is not the model's"},
		{"two layers more", model, ggufFile(t, "f", base(kv{"qwen35.block_count", uint32(6)}, one), eh), "does not have the one layer"},
		{"two guessing layers", model, ggufFile(t, "f", base(n5, kv{"qwen35.nextn_predict_layers", uint32(2)}), eh), "does not have the one layer"},
		{"another width", model, ggufFile(t, "f", base(n5, one, kv{"qwen35.embedding_length", uint32(512)}), eh), "the two differ in qwen35.embedding_length"},
		{"another number", model, ggufFile(t, "f", base(n5, one, kv{"qwen35.rope.freq_base", float32(1e6)}), eh), "the two differ in qwen35.rope.freq_base"},
		{"another text", model, ggufFile(t, "f", base(n5, one, kv{"qwen35.kind", "b"}), eh), "the two differ in qwen35.kind"},
		{"another type", model, ggufFile(t, "f", base(n5, one, kv{"qwen35.kind", uint32(1)}), eh), "the two differ in qwen35.kind"},
		{"no layer in it", model, ggufFile(t, "f", base(n5, one), "blk.3.nextn.eh_proj.weight"), "has no guessing layer"},
		{"a model with its layer inside", ggufFile(t, "m", base(n5, one), eh), good, "the model's own file has its guessing layer"},
		{"a model of another family", ggufFile(t, "m", []kv{{"general.architecture", "llama"}, {"llama.block_count", uint32(4)}}), good, "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5"},
		{"no GGUF model", text, good, "--mtp is for a GGUF model of Gemma 4, Nemotron 3.5 or Qwen3.5"},
	} {
		err := Layer([]string{c.model}, c.file)
		if (err == nil) != (c.want == "") || err != nil && !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want %q", c.name, err, c.want)
		}
	}
	if !Alone([]string{model}) || Alone([]string{ggufFile(t, "m", base(n5, one), eh)}) || Alone(nil) {
		t.Error("whether a model's guessing layer can be in a file of its own")
	}
}
