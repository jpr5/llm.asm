package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// A model file as a test needs it: only the header, which is all that tie check reads.
type ggufKey struct {
	key   string
	kind  uint32
	value any
}
type ggufTensor struct {
	name string
	kind uint32
	dims []uint64
}
type ggufFile struct {
	keys    []ggufKey
	tensors []ggufTensor
	tail    []byte
}

func (f *ggufFile) set(key string, kind uint32, v any) *ggufFile {
	g := *f
	g.keys = slices.DeleteFunc(slices.Clone(f.keys), func(k ggufKey) bool { return k.key == key })
	if v != nil {
		g.keys = append(g.keys, ggufKey{key, kind, v})
	}
	return &g
}

func (f *ggufFile) tensor(name string, kind uint32, dims ...uint64) *ggufFile {
	g := *f
	g.tensors = append(slices.DeleteFunc(slices.Clone(f.tensors), func(t ggufTensor) bool { return t.name == name }), ggufTensor{name, kind, dims})
	return &g
}

func (f *ggufFile) bytes() []byte {
	var b bytes.Buffer
	put := func(v any) { binary.Write(&b, binary.LittleEndian, v) }
	str := func(s string) { put(uint64(len(s))); b.WriteString(s) }
	b.WriteString("GGUF")
	put(uint32(3))
	put(uint64(len(f.tensors)))
	put(uint64(len(f.keys)))
	for _, k := range f.keys {
		str(k.key)
		put(k.kind)
		switch v := k.value.(type) {
		case string:
			str(v)
		case []string:
			put(uint32(8))
			put(uint64(len(v)))
			for _, s := range v {
				str(s)
			}
		case []int32:
			put(uint32(5))
			put(uint64(len(v)))
			put(v)
		default:
			put(v)
		}
	}
	for _, t := range f.tensors {
		str(t.name)
		put(uint32(len(t.dims)))
		put(t.dims)
		put(t.kind)
		put(uint64(0))
	}
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(f.tail)
	return b.Bytes()
}

func jinja(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile("../../../aarch64/tests/" + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

func smallModel(arch, template string, tokens []string, kinds []int32) *ggufFile {
	f := (&ggufFile{tail: []byte(strings.Repeat("weights ", 1000))}).set("general.architecture", 8, arch).
		set("general.file_type", 4, uint32(15)).set(arch+".block_count", 4, uint32(2)).
		set(arch+".embedding_length", 4, uint32(256)).set(arch+".feed_forward_length", 4, uint32(512)).
		set(arch+".attention.head_count", 4, uint32(4)).set(arch+".attention.head_count_kv", 4, uint32(2)).
		set(arch+".attention.layer_norm_rms_epsilon", 6, float32(1e-6)).
		set("tokenizer.ggml.model", 8, "gpt2").set("tokenizer.ggml.tokens", 9, tokens).
		set("tokenizer.ggml.token_type", 9, kinds).set("tokenizer.chat_template", 8, template).
		tensor("token_embd.weight", 12, 256, uint64(len(tokens))).tensor("output_norm.weight", 0, 256)
	for l := range 2 {
		for _, m := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up"} {
			f = f.tensor(fmt.Sprintf("blk.%d.%s.weight", l, m), 12, 256, 256)
		}
		f = f.tensor(fmt.Sprintf("blk.%d.ffn_down.weight", l), 14, 512, 256).tensor(fmt.Sprintf("blk.%d.attn_norm.weight", l), 0, 256)
	}
	return f
}

func qwen3Model(t *testing.T) *ggufFile {
	tokens, kinds := make([]string, 151700), make([]int32, 151700)
	for i := range tokens {
		tokens[i], kinds[i] = fmt.Sprintf("t%d", i), 1
	}
	for i, s := range map[int]string{151643: "<|endoftext|>", 151644: "<|im_start|>", 151645: "<|im_end|>", 151667: "<think>", 151668: "</think>",
		872: "user", 77091: "assistant", 198: "\u010a", 271: "\u010a\u010a"} {
		tokens[i] = s
		if i > 151000 {
			kinds[i] = 3
		}
	}
	tokens[151680], kinds[151680] = "<|tie_ok|>", 4
	tokens[151681], kinds[151681] = "[PAD151681]", 5
	tokens[151682], kinds[151682] = "it's \"x\" é\u00a0", 3
	return smallModel("qwen3", jinja(t, "qwen3_chat_template.jinja"), tokens, kinds)
}

// checkBoth runs tie check (or another command) here and in scripts/tie, which have to
// exit alike and print the same, byte for byte.
func checkBoth(t *testing.T, args ...string) (int, string) {
	t.Helper()
	run := func(name string, a ...string) (int, string) {
		c := exec.Command(name, a...)
		c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_SCRIPT_ONLY=1")
		out, _ := c.CombinedOutput()
		return c.ProcessState.ExitCode(), string(out)
	}
	code, out := run(os.Args[0], args...)
	if _, err := exec.LookPath("python3"); err == nil {
		if c, o := run("python3", append([]string{"../../../scripts/tie"}, args...)...); c != code || o != out {
			t.Errorf("%q\nscripts/tie: exit %d\n%s\nthis program: exit %d\n%s", args, c, o, code, out)
		}
	}
	return code, out
}

func hasJinja() bool { return exec.Command("python3", "-c", "import jinja2.sandbox").Run() == nil }

func TestCheckAsTheScript(t *testing.T) {
	dir := t.TempDir()
	q3 := qwen3Model(t)
	few, kinds := []string{"a", "b", "<|x|>", "[PAD3]"}, []int32{1, 1, 3, 1}
	llama3 := "{{ '<|start_header_id|>' }} Cutting Knowledge Date"
	llama := smallModel("llama", llama3, few, kinds)
	equivalent := strings.Replace(jinja(t, "qwen3_chat_template.jinja"), "{%- for message in messages %}", "{#- the same -#}\n{%- for message in messages %}", 1)
	other := strings.Replace(jinja(t, "qwen3_chat_template.jinja"), `<|im_start|>assistant\n`, `<|im_start|>bot\n`, -1)
	q35 := smallModel("qwen35", jinja(t, "qwen35_chat_template.jinja"), few, kinds).set("qwen35.full_attention_interval", 4, uint32(4))
	inkling := smallModel("inkling2_loop", jinja(t, "inkling_chat_template.jinja"), few, kinds).tensor("blk.1.ffn_gate_up_exps.weight", 40, 256, 512, 2).
		set("inkling2_loop.attention.key_length", 4, uint32(4096)).set("inkling2_loop.loop.start", 4, uint32(0)).
		set("inkling2_loop.loop.end", 4, uint32(2)).set("inkling2_loop.loop.count", 4, uint32(60))
	for _, c := range []struct {
		what string
		file *ggufFile
		code int
		want string
		args []string
	}{
		{"qwen3", q3, 0, `added token 151680 '<|tie_ok|>' (user-defined)`, nil},
		{"llama", llama, 0, "template llama-3", nil},
		{"qwen35", q35, 0, "template qwen35_chat_template.jinja", nil},
		{"each other text of Qwen3", q3.set("tokenizer.chat_template", 8, jinja(t, "qwen3_chat_template_hf.jinja")), 0, "template qwen3_chat_template_hf.jinja", nil},
		{"an architecture", llama.set("general.architecture", 8, "gemma"), 2, "general.architecture is 'gemma': the engines read gemma4", nil},
		{"no architecture", llama.set("general.architecture", 8, nil), 2, "general.architecture is None", nil},
		{"an architecture that is a number", llama.set("general.architecture", 4, uint32(7)), 2, "general.architecture is 7", nil},
		{"an architecture that acts on the terminal", llama.set("general.architecture", 8, "\x1b]0;x\x07\xff"), 2, `general.architecture is '\x1b]0;x\x07`, nil},
		{"no layers", llama.set("llama.block_count", 4, nil), 2, "no llama.block_count in the file", nil},
		{"no interval", q35.set("qwen35.full_attention_interval", 4, nil), 2, "no qwen35.full_attention_interval", nil},
		{"too many layers", llama.set("llama.block_count", 4, uint32(300)), 2, "300 layers: at most 255", nil},
		{"MTP blocks", llama.set("llama.block_count", 4, uint32(256)).set("llama.nextn_predict_layers", 4, uint32(1)), 0, "255 layers", nil},
		{"dims", llama.set("llama.embedding_length", 4, uint32(100)).set("llama.feed_forward_length", 4, uint32(65536)), 2, "dim 100 and hidden dim 65536 must be multiples of 32", nil},
		{"a head of its own size", llama.set("llama.attention.key_length", 4, uint32(16384)), 2, "query width 65536: no matrix row", nil},
		{"heads", llama.set("llama.attention.head_count_kv", 4, uint32(3)), 2, "4 query heads is not a multiple of 3 KV heads", nil},
		{"a value for each layer", llama.set("llama.attention.head_count", 9, []int32{0, 4}).set("llama.attention.head_count_kv", 9, []int32{2, 0}).set("llama.feed_forward_length", 9, []int32{512, 0}), 0, "2 layers", nil},
		{"a type nobody reads", llama.tensor("blk.0.ffn_up.weight", 18, 256, 256), 2, "has type IQ3_XXS, which is not supported", nil},
		{"a type nobody knows", llama.tensor("blk.0.ffn_up.weight", 77, 256, 256), 2, "has type type 77, which", nil},
		{"rows", llama.tensor("blk.0.ffn_up.weight", 12, 64, 256), 2, "on rows of 64 weights (a multiple of 256 needed)", nil},
		{"a vector", llama.tensor("output_norm.weight", 8, 256), 2, "vector output_norm.weight has type Q8_0 (F32 expected)", nil},
		{"MXFP4", llama.tensor("blk.0.ffn_up_exps.weight", 39, 256, 256, 2), 2, "has type MXFP4", nil},
		{"MXFP4 of gpt-oss", smallModel("gpt-oss", "<|start|><|channel|>", few, kinds).tensor("blk.0.ffn_up_exps.weight", 39, 256, 256, 2), 0, "MXFP4 1", nil},
		{"Inkling 2, with a cache for every pass", inkling, 0, "template inkling-2", nil},
		{"NVFP4 of another", llama.tensor("blk.0.ffn_down_exps.weight", 40, 256, 256, 2), 2, "has type NVFP4", nil},
		{"many problems", llama.tensor("a", 18, 256, 256).tensor("b", 19, 256, 256).set("tokenizer.chat_template", 8, nil), 2, "tensor b has type IQ1_S", nil},
		{"no quant's number", llama.set("general.file_type", 4, uint32(99)), 0, "", nil},
		{"no quant", llama.set("general.file_type", 4, nil), 0, "", nil},
		{"no tokenizer", q3.set("tokenizer.ggml.model", 8, nil), 2, "tokenizer.ggml.model is None", nil},
		{"another tokenizer", q3.set("tokenizer.ggml.model", 8, "llama"), 2, "tokenizer.ggml.model is 'llama'", nil},
		{"no tokens", llama.set("tokenizer.ggml.tokens", 9, nil), 2, "no tokenizer.ggml.tokens", nil},
		{"no kinds", llama.set("tokenizer.ggml.token_type", 9, nil), 0, "(0 control or user-defined)", nil},
		{"few rows", llama.tensor("token_embd.weight", 12, 256, 3), 2, "the embedding has 3 rows for a vocabulary of 4 tokens", nil},
		{"more rows", llama.tensor("token_embd.weight", 12, 256, 9), 0, "note: the embedding has 9 rows, the vocabulary 4 tokens", nil},
		{"tokens elsewhere", q3.set("tokenizer.ggml.tokens", 9, few), 2, `token 151643 must be '<|endoftext|>' for the engine's Qwen3 chat template, the file has None`, nil},
		{"no template", llama.set("tokenizer.chat_template", 8, nil), 2, "the engine refuses a file without one", nil},
		{"no template, Qwen", q3.set("tokenizer.chat_template", 8, nil), 2, "the engine refuses a Qwen file without one", nil},
		{"an empty template", llama.set("tokenizer.chat_template", 8, ""), 2, "the chat template (0 bytes", nil},
		{"a template of nobody's", llama.set("tokenizer.chat_template", 8, "{{ messages }}"), 2, "none the engine knows for llama", nil},
		{"Nemotron", smallModel("nemotron_h_moe", `<|im_start|>assistant\n<think></think>`, few, kinds), 0, "template nemotron-3", nil},
		{"Nemotron without the BOS", smallModel("nemotron_h_moe", `<|im_start|>assistant\n<think></think>`, few, kinds).set("tokenizer.ggml.add_bos_token", 7, false), 0, "template granite-4", nil},
		{"Qwen3-Next", smallModel("qwen3next", "<|im_start|>", few, kinds), 0, "template qwen3-next", nil},
		{"Qwen4", smallModel("qwen4exp", jinja(t, "qwen4_chat_template.jinja"), few, kinds), 0, "template qwen4", nil},
		{"Qwen4, another", smallModel("qwen4exp", "<|im_start|>", few, kinds), 2, "none the engine knows for qwen4exp", nil},
		{"not GGUF", &ggufFile{}, 2, "general.architecture is None", nil},
		{"the same but for a comment", q3.set("tokenizer.chat_template", 8, equivalent), 0, "renders as qwen3_chat_template.jinja in all 78 test cases", []string{"jinja"}},
		{"another format", q3.set("tokenizer.chat_template", 8, other), 2, "If your model was trained on that format, pass --template-as qwen3", []string{"jinja"}},
		{"another format, vouched for", q3.set("tokenizer.chat_template", 8, other), 0, "on your word (--template-as qwen3); first difference: case 0", []string{"jinja", "--template-as", "qwen3"}},
		{"another family's", q3.set("tokenizer.chat_template", 8, other), 2, "--template-as qwen35 does not fit a qwen3 file", []string{"jinja", "--template-as", "qwen35"}},
		{"Qwen3.5 in another format", q35.set("tokenizer.chat_template", 8, other), 2, "each known qwen35 template (closest: case", []string{"jinja"}},
		{"Qwen3.5, vouched for", q35.set("tokenizer.chat_template", 8, other), 0, "qwen35_chat_template.jinja", []string{"jinja", "--template-as", "qwen35"}},
	} {
		args := c.args
		if len(args) > 0 {
			if args = args[1:]; !hasJinja() {
				continue
			}
		}
		f := filepath.Join(dir, "model.gguf")
		if err := os.WriteFile(f, c.file.bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		for _, how := range [][]string{nil, {"--raw"}, {"--json", "--raw"}} {
			code, out := checkBoth(t, slices.Concat([]string{"check"}, args, how, []string{f})...)
			if code != c.code || how == nil && !strings.Contains(out, c.want) {
				t.Errorf("%s %q: exit %d, want %d and %q:\n%s", c.what, how, code, c.code, c.want, out)
			}
			if code == 0 && len(how) > 0 && how[0] == "--json" && !json.Valid([]byte(out)) {
				t.Errorf("%s: no JSON\n%s", c.what, out)
			}
			if strings.ContainsAny(out, "\x00\x07\x1b") {
				t.Errorf("%s: %q", c.what, out)
			}
		}
		if c.code == 0 {
			for _, m := range []string{"arm64", "amd64"} {
				if code, out := checkBoth(t, "raw-memory", f, m); code != 0 {
					t.Errorf("%s: raw-memory: exit %d\n%s", c.what, code, out)
				}
			}
		}
	}

	// the file with the known template, the same from both, and what is in it
	if !hasJinja() {
		t.Skip("no jinja2")
	}
	f, fixed := filepath.Join(dir, "model.gguf"), filepath.Join(dir, "fixed.gguf")
	for _, aligned := range []*ggufFile{q3, q3.set("general.alignment", 4, uint32(64))} {
		os.WriteFile(f, aligned.set("tokenizer.chat_template", 8, equivalent).set("general.name", 8, "after it").bytes(), 0o644)
		var made [][]byte
		for _, name := range []string{"this program", "scripts/tie"} {
			os.Remove(fixed)
			c := exec.Command(os.Args[0], "check", "--write", fixed, f)
			if name != "this program" {
				c = exec.Command("python3", "../../../scripts/tie", "check", "--write", fixed, f)
			}
			c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_SCRIPT_ONLY=1")
			if out, err := c.CombinedOutput(); err != nil || !strings.HasSuffix(string(out), "wrote "+fixed+"\n") {
				t.Fatalf("%s: %v\n%s", name, err, out)
			}
			b, _ := os.ReadFile(fixed)
			made = append(made, b)
		}
		if !bytes.Equal(made[0], made[1]) {
			t.Error("--write: the two programs wrote different files")
		}
		if code, out := checkBoth(t, "check", fixed); code != 0 || !strings.Contains(out, "template qwen3_chat_template.jinja\n") {
			t.Errorf("the file written: exit %d\n%s", code, out)
		}
	}
	// in place: the file is read to its end before the new one takes its name
	if code, out := func() (int, string) {
		c := exec.Command(os.Args[0], "check", f, "--write", f)
		c.Env = append(os.Environ(), "TIE_TEST_MAIN=1")
		out, _ := c.CombinedOutput()
		return c.ProcessState.ExitCode(), string(out)
	}(); code != 0 {
		t.Errorf("--write in place: exit %d\n%s", code, out)
	}
	if a, _ := os.ReadFile(f); len(a) == 0 {
		t.Error("--write in place lost the file")
	} else if b, _ := os.ReadFile(fixed); !bytes.Equal(a, b) {
		t.Error("--write in place wrote another file")
	}
}

// A model file can come from anybody. What the script would read as its own accident is
// refused here with a line, and nothing in the file acts on the terminal.
func TestCheckHostileFile(t *testing.T) {
	dir := t.TempDir()
	f := filepath.Join(dir, "model.gguf")
	onlyJSON := false // the loops below: one command for each file is enough
	run := func(what string, b []byte, want string, args ...string) {
		t.Helper()
		if err := os.WriteFile(f, b, 0o644); err != nil {
			t.Fatal(err)
		}
		for _, a := range [][]string{{"check", f}, {"check", "--json", "--raw", f}, {"raw-memory", f, "arm64"}} {
			if onlyJSON && len(a) != 4 {
				continue
			}
			c := exec.Command(os.Args[0], append(a, args...)...)
			c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "GOMEMLIMIT=512MiB")
			out, _ := c.CombinedOutput()
			code := c.ProcessState.ExitCode()
			if code != 0 && code != 2 || strings.Contains(string(out), "goroutine") || a[0] == "check" && code != 2 && want != "" || a[1] == f && a[0] == "check" && !strings.Contains(string(out), want) {
				t.Errorf("%s: %q: exit %d, want %q\n%.600s", what, a, code, want, out)
			}
			for _, r := range string(out) {
				if r != '\n' && (r < ' ' || r >= 0x7f && r < 0xa0 || r == '\u202e') {
					t.Errorf("%s: %q on the terminal", what, r)
					break
				}
			}
		}
	}
	few, kinds := []string{"a", "\x1b[2J\u009b31m\u202e", "c"}, []int32{1, 3, 1}
	llama := smallModel("llama", "<|start_header_id|>", few, kinds)
	whole := llama.bytes()
	run("names that act on the terminal", llama.tensor("\x1b]52;c;x\x07\r\nok", 18, 256, 256).bytes(), `tensor \x1b]52;c;x\x07\r\nok has type IQ3_XXS`)
	run("a token that does", whole, "")
	run("a key twice", (&ggufFile{keys: append(slices.Clone(llama.keys), llama.keys[0]), tensors: llama.tensors}).bytes(), "general.architecture is in the file twice")
	run("a tensor twice", (&ggufFile{keys: llama.keys, tensors: append(slices.Clone(llama.tensors), llama.tensors[0])}).bytes(), "is in the file twice")
	run("a text for a number", llama.set("llama.block_count", 8, "\x1b2").bytes(), `llama.block_count is '\x1b2': not a whole number`)
	run("a fraction", llama.set("llama.block_count", 6, float32(2.5)).bytes(), "not a whole number")
	run("texts for numbers", llama.set("llama.block_count", 9, few).bytes(), "not a whole number")
	run("a huge number", llama.set("llama.embedding_length", 10, uint64(1)<<63).bytes(), "not a whole number")
	run("huge numbers", llama.set("llama.attention.head_count", 10, uint64(1)<<62).set("llama.attention.key_length", 10, uint64(1)<<62).bytes(), "query width 21267647932558653966460912964485513216")
	run("huge tensors", llama.tensor("blk.0.x.weight", 12, 1<<63, 1<<63, 1<<63, 1<<63).bytes(), "")
	run("numbers for tokens", llama.set("tokenizer.ggml.tokens", 9, kinds).bytes(), "no list of texts")
	run("texts for kinds", llama.set("tokenizer.ggml.token_type", 9, few).bytes(), "no list of whole numbers")
	run("a template that is a number", llama.set("tokenizer.chat_template", 4, uint32(1)).bytes(), "is no text")
	run("an alignment of 0", llama.set("general.alignment", 4, uint32(0)).bytes(), "general.alignment is 0")
	run("a huge alignment", llama.set("general.alignment", 10, uint64(1)<<62).bytes(), "general.alignment is 4611686018427387904: not a power of two below 2^32")
	run("an alignment past the end", llama.set("general.alignment", 4, uint32(1)<<31).bytes(), "ends inside its header")
	run("no matrix", llama.tensor("token_embd.weight", 0, 256).bytes(), "token_embd.weight is no matrix")
	run("empty", nil, "is not a GGUF file")
	run("version 2", append([]byte("GGUF\x02\x00\x00\x00"), whole[8:]...), "GGUF version 2")
	many := bytes.Clone(whole)
	binary.LittleEndian.PutUint64(many[8:], 1<<40)
	run("many tensors", many, "not a model file")
	long := bytes.Clone(whole)
	binary.LittleEndian.PutUint64(long[24:], 1<<60)
	run("a long name", long, "a string longer than the file")
	// arrays in arrays, as deep as they go
	var deep bytes.Buffer
	deep.WriteString("GGUF\x03\x00\x00\x00")
	binary.Write(&deep, binary.LittleEndian, []uint64{0, 1, 1})
	deep.WriteString("k\x09\x00\x00\x00")
	for range 500000 {
		binary.Write(&deep, binary.LittleEndian, uint32(9))
		binary.Write(&deep, binary.LittleEndian, uint64(1))
	}
	run("arrays in arrays", deep.Bytes(), "not a model file")
	onlyJSON = true
	for n := 0; n < len(whole)-9000; n += 1 + n/20 { // cut short anywhere
		run(fmt.Sprintf("cut at %d", n), whole[:n], "")
	}
	for i := 8; i < 900; i += 17 { // a byte changed anywhere in the header
		b := bytes.Clone(whole)
		b[i] ^= 0xff
		run(fmt.Sprintf("changed at %d", i), b, "")
	}
	onlyJSON = false
	if hasJinja() {
		q3 := qwen3Model(t)
		for _, x := range [][2]string{{"{% for %}", "the chat template cannot be read"}, {"\xff", "the chat template cannot be read"},
			{"{{ ''.__class__.__mro__[1].__subclasses__() }}", "renders differently"}, {"{{ \"\\u001b[2J\" }}", `'\x1b[2J'`},
			{"{{ cycler.__init__.__globals__.os.system('touch " + dir + "/made') }}", "renders differently"}} {
			run(x[0], q3.set("tokenizer.chat_template", 8, x[0]).bytes(), x[1])
		}
		if _, err := os.Stat(dir + "/made"); err == nil {
			t.Error("a chat template ran a command")
		}
	}
}

// Without jinja2 an unknown template is refused, and --template-as goes on without the comparison.
func TestCheckWithoutJinja(t *testing.T) {
	f := filepath.Join(t.TempDir(), "model.gguf")
	os.WriteFile(f, qwen3Model(t).set("tokenizer.chat_template", 8, "{{ 'mine' }}").bytes(), 0o644)
	for _, c := range []struct {
		args []string
		code int
		want string
	}{{nil, 2, "tie: testing a chat template needs jinja2 (pip install jinja2), or name its family with --template-as\n"},
		{[]string{"--template-as", "qwen3"}, 0, "on your word (--template-as qwen3); first difference: not compared (no jinja2)"},
		{[]string{"--template-as", "qwen35"}, 2, "does not fit"}} {
		x := exec.Command(os.Args[0], append([]string{"check", f}, c.args...)...)
		x.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "PATH="+t.TempDir())
		out, _ := x.CombinedOutput()
		if x.ProcessState.ExitCode() != c.code || !strings.Contains(string(out), c.want) {
			t.Errorf("%q: exit %d\n%s", c.args, x.ProcessState.ExitCode(), out)
		}
	}
}
