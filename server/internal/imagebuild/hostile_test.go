package imagebuild

import (
	"bytes"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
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

// A chat template is a program out of the model file: one that does not end, or writes
// without end, is refused in a line.
func TestHostileTemplates(t *testing.T) {
	if exec.Command("python3", "-c", "import jinja2").Run() != nil {
		t.Skip("no jinja2")
	}
	templateSeconds = 2
	defer func() { templateSeconds = 30 }()
	for what, tpl := range map[string]string{
		"loops":     "{% for a in range(99999) %}{% for b in range(99999) %}{% endfor %}{% endfor %}",
		"writes":    "{% for a in range(99999) %}{{ 'x' * 99999 }}{% endfor %}",
		"memory":    "{% set x = 'x' * 99999999999 %}{{ x }}",
		"no end":    "{% if %}",
		"escape":    "{{ ().__class__.__base__.__subclasses__() }}",
		"terminal":  "\x1b[2J{% if %}",
		"not UTF-8": "\xff\xfe",
	} {
		start := time.Now()
		d, err := renderTemplate([]byte(tpl), knownTemplates("qwen3"))
		if time.Since(start) > 60*time.Second {
			t.Errorf("%s: %s", what, time.Since(start))
		}
		if err == nil {
			for _, x := range d.Differences {
				if x == nil {
					t.Errorf("%s: the same as a known one", what)
				} else if strings.Contains(*x, "subprocess") {
					t.Errorf("%s: %s", what, *x)
				}
			}
		} else if err.Error() == "" {
			t.Errorf("%s: refused without a word", what)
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
