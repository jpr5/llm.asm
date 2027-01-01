package imagebuild

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode"
)

func ggufFile(kv [][3]any, tensors func(*bytes.Buffer) uint64) []byte {
	le := binary.LittleEndian
	var b, ti bytes.Buffer
	put := func(v any) { binary.Write(&b, le, v) }
	str := func(s string) { put(uint64(len(s))); b.WriteString(s) }
	n := tensors(&ti)
	b.WriteString("GGUF")
	put(uint32(3))
	put(n)
	put(uint64(len(kv)))
	for _, x := range kv {
		str(x[0].(string))
		put(uint32(x[1].(int)))
		if s, ok := x[2].(string); ok {
			str(s)
		} else {
			put(x[2])
		}
	}
	b.Write(ti.Bytes())
	b.Write(make([]byte, 64))
	return b.Bytes()
}

func noTensors(*bytes.Buffer) uint64 { return 0 }

// A model's second file is looked at as the first one is: its header by the gate, whoever wrote it, and the table has to be in it.
func TestSecondFile(t *testing.T) {
	table := func(name string, rows, at uint64) []byte {
		return ggufFile([][3]any{{"general.alignment", 4, uint32(16)}}, func(b *bytes.Buffer) uint64 {
			binary.Write(b, binary.LittleEndian, uint64(len(name)))
			b.WriteString(name)
			binary.Write(b, binary.LittleEndian, uint32(2))
			binary.Write(b, binary.LittleEndian, [2]uint64{4, rows})
			binary.Write(b, binary.LittleEndian, uint32(0))
			binary.Write(b, binary.LittleEndian, at)
			return 1
		})
	}
	const name = "per_layer_token_embd.weight"
	for what, x := range map[string]struct {
		file []byte
		want string
	}{
		"a table":                {table(name, 1, 0), ""},
		"another tensor":         {table("token_embd.weight", 1, 0), "has no " + name},
		"rows behind the end":    {table(name, 1<<40, 0), "tensor " + name + ": its data lies outside the file"},
		"a place that isn't one": {table(name, 1, 8), "tensor " + name + ": its data does not begin at a multiple of 16 bytes"},
		"no GGUF file":           {[]byte("a table of rows"), "not a GGUF file"},
		"cut in its header":      {table(name, 1, 0)[:60], "the file ends in the middle of its header"},
	} {
		path := filepath.Join(t.TempDir(), "table.gguf")
		if err := os.WriteFile(path, x.file, 0o600); err != nil {
			t.Fatal(err)
		}
		if err := CheckTable(path); (err == nil) != (x.want == "") || err != nil && !strings.Contains(err.Error(), x.want) {
			t.Errorf("%s: %v, want %q", what, err, x.want)
		}
	}
}

// A chat template is a program out of the model file: one that doesn't end, writes without end or asks for the process is
// refused in a line.  How soon is counted in steps (chatform.TestFindEnds), not by a clock.
func TestHostileTemplates(t *testing.T) {
	g := &GGUF{}
	for what, tpl := range map[string]string{
		"loops":     "{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}",
		"writes":    "{% for a in range(99999) %}{{ 'x' * 99999 }}{% endfor %}",
		"memory":    "{% set x = 'x' * 99999999999 %}{{ x }}",
		"no end":    "{% if %}",
		"escape":    "{{ ().__class__.__base__.__subclasses__() }}",
		"terminal":  "\x1b[2J{% if %}",
		"not UTF-8": "\xff\xfe",
	} {
		said := ""
		g.kv = map[string]value{"tokenizer.chat_template": {v: []byte(tpl), kind: 8}}
		r := &Report{Arch: "qwen3"}
		_, _, err := g.checkTemplate(r, CheckOptions{}, "qwen3", func(f string, a ...any) { said += fmt.Sprintf(f, a...) }, func(string, ...any) {})
		if err != nil || !strings.Contains(said, "none of the prompts that TIE has") || r.Fixed != nil {
			t.Errorf("%s: %v %q", what, err, said)
		}
	}
}

// Any bytes as a model file: a report or a refusal in words, never a panic, never a
// control character, never more memory than the file's size allows.
func FuzzModelFile(f *testing.F) {
	arch := [3]any{"general.architecture", 8, "llama"}
	one := func(b *bytes.Buffer) uint64 {
		le := binary.LittleEndian
		binary.Write(b, le, uint64(17))
		b.WriteString("token_embd.weight")
		binary.Write(b, le, uint32(2))
		binary.Write(b, le, [2]uint64{256, 2})
		binary.Write(b, le, uint32(8))
		binary.Write(b, le, uint64(0))
		return 1
	}
	f.Add(ggufFile([][3]any{arch, {"llama.block_count", 4, uint32(1)}, {"llama.embedding_length", 4, uint32(256)},
		{"llama.attention.head_count", 4, uint32(4)}, {"tokenizer.chat_template", 8, "x<|start_header_id|>"}}, one))
	f.Add(ggufFile([][3]any{arch, {"llama.attention.head_count", 9, []uint32{4, 2, 0, 4, 0}}, {"general.alignment", 4, uint32(0)}}, noTensors))
	f.Add(ggufFile([][3]any{{"general.architecture", 8, "\x1b[2J\n\x9b"}}, noTensors))
	f.Add(ggufFile([][3]any{arch, {"a", 9, bytes.Repeat([]byte{9, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0}, 50)}}, noTensors))
	f.Add(ggufFile([][3]any{arch, {"tokenizer.ggml.tokens", 9, []uint32{8, 1, 0, 1, 0, 'x'}}, {"tokenizer.ggml.token_type", 9, []uint32{5, 1, 0, 3}}}, noTensors))
	dir := f.TempDir()
	f.Fuzz(func(t *testing.T, b []byte) {
		if bytes.Contains(b, []byte("qwen3")) { // (an unknown template of a Qwen file starts Python: TestHostileTemplates)
			t.Skip()
		}
		p := filepath.Join(dir, "m.gguf")
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Skip()
		}
		var said string
		r, g, err := Check(p, CheckOptions{Raw: true})
		if err != nil {
			said = err.Error()
			if said == "" {
				t.Fatal("refused without a word")
			}
		} else {
			said = strings.Join(r.Summary("m.gguf"), "\n")
			r.ReportJSON()
			g.WriteWith(filepath.Join(dir, "o.gguf"), "tokenizer.chat_template", []byte("x"))
		}
		if i := strings.IndexFunc(said, func(r rune) bool { return r != '\n' && unicode.IsControl(r) }); i >= 0 {
			t.Fatalf("a control character: %q", said)
		}
	})
}
