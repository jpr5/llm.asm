package imagebuild

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"testing"
	"unicode"

	"llm-asm/server/internal/cards"
	"llm-asm/server/internal/chatform"
)

const checkout = "../../../"

// source reads a file of the checkout.
func source(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(checkout + name)
	if err != nil {
		t.Fatal(err)
	}
	return string(b)
}

// What a file is that no engine runs is said by tie in the engines' words, for the same files.
func TestWhatAFileIs(t *testing.T) {
	types, archs, says := map[string]int{}, map[string]int{}, map[int]string{}
	table := source(t, "shared/gguf_what.inc")
	for _, m := range regexp.MustCompile(`(?m)^WH_(TYPE|ARCH) "([^"]+)", (\d+)$`).FindAllStringSubmatch(table, -1) {
		n, _ := strconv.Atoi(m[3])
		map[string]map[string]int{"TYPE": types, "ARCH": archs}[m[1]][m[2]] = n
	}
	for _, m := range regexp.MustCompile(`(?m)^WH_SAY (\d+), "error: ([^"]+)"$`).FindAllStringSubmatch(table, -1) {
		n, _ := strconv.Atoi(m[1])
		says[n] = m[2]
	}
	if rows := len(regexp.MustCompile(`(?m)^WH_(TYPE|ARCH|SAY) `).FindAllString(table, -1)); rows != len(types)+len(archs)+len(says) || rows == 0 {
		t.Fatalf("%d rows in the table, %d types, %d architectures and %d texts read", rows, len(types), len(archs), len(says))
	}
	for _, x := range [][2]any{{whatTypes, types}, {whatArchs, archs}, {whatSays, says}} {
		if !reflect.DeepEqual(x[0], x[1]) {
			t.Errorf("tie has\n%v\nthe engines\n%v", x[0], x[1])
		}
	}
}

// The tables in the program are the ones of the sources that the engines are assembled from.
func TestRulesAreTheEngines(t *testing.T) {
	same := func(what string, here, there any) {
		t.Helper()
		if !reflect.DeepEqual(here, there) {
			t.Errorf("%s: the program has\n%v\nthe checkout\n%v", what, here, there)
		}
	}
	number := func(s string) int { n, _ := strconv.Atoi(s); return n }

	// Qwen3's special tokens (aarch64/constants.inc)
	ids := map[string]int{}
	for _, m := range regexp.MustCompile(`(?m)^\.equ\s+(TOK_[A-Z0-9_]+),\s*(\d+)`).FindAllStringSubmatch(source(t, "aarch64/constants.inc"), -1) {
		ids[m[1]] = number(m[2])
	}
	var specials, want [][2]string
	for _, x := range qwen3Specials {
		specials = append(specials, [2]string{fmt.Sprint(x.id), x.text})
	}
	for _, x := range [][2]string{{"TOK_ENDOFTEXT", "<|endoftext|>"}, {"TOK_IM_START", "<|im_start|>"}, {"TOK_IM_END", "<|im_end|>"},
		{"TOK_THINK_START", "<think>"}, {"TOK_THINK_END", "</think>"}, {"TOK_USER", "user"}, {"TOK_ASSISTANT", "assistant"}, {"TOK_NL", "\u010a"}, {"TOK_NL2", "\u010a\u010a"}} {
		want = append(want, [2]string{fmt.Sprint(ids[x[0]]), x[1]})
	}
	same("Qwen3's tokens", specials, want)

	// the hashes of the chat templates that the loaders accept (shared/model_rules.inc)
	hashes, accepted := map[string][]string{}, map[string][]string{}
	for f, l := range engineTemplates {
		for _, h := range l {
			hashes[f] = append(hashes[f], fmt.Sprintf("%016x", h))
		}
	}
	for _, m := range regexp.MustCompile(`(?m)^MR_TPL\s+(\w+),\s*0x([0-9a-fA-F]+)`).FindAllStringSubmatch(source(t, "shared/model_rules.inc"), -1) {
		f := m[1]
		if f == "qwen35k" || f == "qwen35e" { // Qwen3.5's too: what they write more is there
			f = "qwen35"
		}
		accepted[f] = append(accepted[f], fmt.Sprintf("%016s", strings.ToLower(m[2])))
	}
	same("the template hashes", hashes, accepted)

	// how they tell a template of the other families, in the order tried (gg_tpl_rules in aarch64/gguf.s)
	table := regexp.MustCompile(`(?ms)^gg_tpl_rules:\n(.*?)^\s*\.byte\s+0\s*$`).FindStringSubmatch(source(t, "aarch64/gguf.s"))
	if table == nil {
		t.Fatal("no gg_tpl_rules in aarch64/gguf.s")
	}
	var rules, tried [][3]string
	for _, x := range chatform.Rules {
		rules = append(rules, [3]string{fmt.Sprint(x.Kind), x.A, x.B})
	}
	for _, m := range regexp.MustCompile(`\.byte\s+(\d+)[^\n]*\n\s*NEEDLE\s+"([^"]*)"[^\n]*\n\s*NEEDLE\s+"([^"]*)"`).FindAllStringSubmatch(table[1], -1) {
		tried = append(tried, [3]string{m[1], strings.ReplaceAll(m[2], `\\`, `\`), strings.ReplaceAll(m[3], `\\`, `\`)})
	}
	same("the template rules", rules, tried)
	if n := strings.Count(table[1], ".byte"); n != len(tried) {
		t.Errorf("%d of %d rules in gg_tpl_rules were read", len(tried), n)
	}

	// the templates that the no-OS images have a program for (shared/chat_rules.inc): all that the engines know
	programs, kinds := map[int]string{}, map[int]string{}
	for k, n := range templatePrograms {
		programs[int(k)] = n
	}
	for _, m := range regexp.MustCompile(`(?m)^CT_KIND\s+(\d+),\s*"([^"]+)"`).FindAllStringSubmatch(source(t, "shared/chat_rules.inc"), -1) {
		if m[2] != "end" {
			kinds[number(m[1])] = m[2]
		}
	}
	same("the template programs", programs, kinds)
	for _, x := range chatform.Rules {
		if kinds[x.Kind] == "" {
			t.Errorf("template kind %d has no program in the no-OS images", x.Kind)
		}
	}

}

// The estimate against what the images had in use on EC2.
// A recurrent state that the weights hardly show is in the machine's memory: three layers
// of 24,576 channels with 4,096 numbers each take 1.125 GiB.
func TestRawMemoryOfState(t *testing.T) {
	gib := func(n int64) int64 {
		var tensors []Tensor
		for l := range 3 {
			tensors = append(tensors, Tensor{fmt.Sprintf("blk.%d.ssm_a", l), []uint64{192, 1}, "F32"})
		}
		b := ggufFile([][3]any{{"general.architecture", 8, "granitehybrid"}, {"granitehybrid.embedding_length", 4, uint32(256)},
			{"granitehybrid.attention.head_count", 4, uint32(4)}, {"granitehybrid.ssm.inner_size", 4, uint32(24576)},
			{"granitehybrid.ssm.state_size", 4, uint32(n)}}, noTensors)
		p := filepath.Join(t.TempDir(), "m.gguf")
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Fatal(err)
		}
		g, err := ReadGGUF(p)
		if err != nil {
			t.Fatal(err)
		}
		g.Tensors = tensors
		x, err := g.RawGiB("amd64")
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	if small, large := gib(16), gib(4096); large < small+1 || large < 2 {
		t.Errorf("%d GiB with a small state, %d with one of 1.125 GiB", small, large)
	}
	if x := gib(1<<31 - 1); x < 1<<19 { // (the most that the gate lets through)
		t.Errorf("%d GiB for a state of a million", x)
	}
}

// What guess-ahead keeps beside a running state counts, as much as the engines say.
func TestRawStateOfGuesses(t *testing.T) {
	m := regexp.MustCompile(`(?m)^LM_NUM DN_ROOM,\s+(\d+)$`).FindStringSubmatch(source(t, "shared/limits.inc"))
	if m == nil || m[1] != strconv.Itoa(guessCopies) {
		t.Fatalf("shared/limits.inc: DN_ROOM is %q, not %d", m, guessCopies)
	}
	state := func(arch string) int64 {
		var tensors []Tensor
		for l := range 48 { // twice Qwen3.5-9B's
			tensors = append(tensors, Tensor{fmt.Sprintf("blk.%d.ssm_a", l), []uint64{32}, "F32"})
		}
		p := filepath.Join(t.TempDir(), "m.gguf")
		if err := os.WriteFile(p, ggufFile([][3]any{{arch + ".ssm.inner_size", 4, uint32(4096)}, {arch + ".ssm.state_size", 4, uint32(128)}}, noTensors), 0o600); err != nil {
			t.Fatal(err)
		}
		g, err := ReadGGUF(p)
		if err != nil {
			t.Fatal(err)
		}
		g.Tensors = tensors
		n, err := g.rawState(arch)
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	for _, arch := range []string{"qwen35", "qwen4exp"} {
		if one, with := state("nemotron_h")+64<<20, state(arch)+64<<20; one != 48*4096*128*4 || with != 3*one { // (the state itself, and DN_ROOM)
			t.Errorf("%s: %d bytes with the copies, %d without", arch, with, one)
		}
	}
}

// The room for a text is as much as the engines take for the largest request of a context of up to 65,536 tokens (REQ_LEAST), and is asked for with a SentencePiece vocabulary.
func TestRawMemoryOfText(t *testing.T) {
	m := regexp.MustCompile(`(?m)^LM_NUM REQ_LEAST, (\w+)`).FindStringSubmatch(source(t, "shared/limits.inc"))
	if m == nil {
		t.Fatal("shared/limits.inc: no REQ_LEAST")
	}
	if n, err := strconv.ParseInt(m[1], 0, 64); err != nil || 67*n != spmScratch {
		t.Errorf("67 x %s, not %d", m[1], int64(spmScratch))
	}
	var last int64
	for _, model := range []string{"gpt2", "llama"} { // (as many tensors as leave the sum just below a GiB)
		b := ggufFile([][3]any{{"general.architecture", 8, "llama"}, {"llama.embedding_length", 4, uint32(256)},
			{"llama.attention.head_count", 4, uint32(4)}, {"tokenizer.ggml.model", 8, model}}, noTensors)
		p := filepath.Join(t.TempDir(), "m.gguf")
		if err := os.WriteFile(p, b, 0o600); err != nil {
			t.Fatal(err)
		}
		g, err := ReadGGUF(p)
		if err != nil {
			t.Fatal(err)
		}
		g.Tensors = []Tensor{{"token_embd.weight", []uint64{32, (1<<30 - 384<<20 - 110_000_000 - 20<<20) / 34 * 100 / 104}, "Q8_0"}}
		n, err := g.RawGiB("amd64")
		if err != nil {
			t.Fatal(err)
		}
		if last != 0 && n != last+1 {
			t.Errorf("%d GiB with a SentencePiece vocabulary, %d without", n, last)
		}
		last = n
	}
}

func TestRawMemory(t *testing.T) {
	var files map[string]struct {
		Arch         string
		KV           map[string]any
		Tensors      [][4]json.RawMessage
		Arm64, Amd64 int64
	}
	if err := json.Unmarshal([]byte(source(t, "scripts/dist/raw-memory.json")), &files); err != nil {
		t.Fatal(err)
	}
	if len(files) == 0 {
		t.Fatal("no measured files")
	}
	for name, f := range files {
		var tensors []Tensor
		for _, x := range f.Tensors {
			var key, ty string
			var dims []uint64
			var layers []int
			for i, p := range []any{&key, &dims, &ty, &layers} {
				if err := json.Unmarshal(x[i], p); err != nil {
					t.Fatal(err)
				}
			}
			for _, l := range layers {
				n := key
				if l >= 0 {
					n = fmt.Sprintf("blk.%d.%s", l, key)
				}
				tensors = append(tensors, Tensor{n, dims, ty})
			}
		}
		kv := func(k string) int64 {
			most := 0.0
			if l, ok := f.KV[k].([]any); ok {
				for _, v := range l {
					most = max(most, v.(float64))
				}
			} else if f.KV[k] != nil {
				most = f.KV[k].(float64)
			}
			return int64(most)
		}
		for m, used := range map[string]int64{"arm64": f.Arm64, "amd64": f.Amd64} {
			got := rawMemory(f.Arch, kv("attention.head_count"), kv("attention.head_count_kv"), kv("attention.key_length"), kv("embedding_length"), nil, tensors, m)
			if got < used || got > used*7/6 {
				t.Errorf("%s, %s: %d, measured %d", name, m, got, used)
			}
		}
	}
}

// decode against Python's errors="replace", repr against its %r, dumpJSON against its json.dumps.
func TestTextAsPython(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("no python3")
	}
	texts := [][]byte{[]byte("plain"), []byte("a'b"), []byte(`a'b"c`), []byte("\x1b[31m\x00\x7f\n\r\t\\"), []byte("é 東京 🙂 \u00a0\u200b\u2028\u202e\ufeff\U000e0001"),
		{0xff}, {0xe2, 0x82}, {0xe2, 0x82, 'a'}, {0xf0, 0x9f, 0x99}, {0xf0, 0x80, 0x80, 0x80}, {0xed, 0xa0, 0x80}, {0xc0, 0xaf}, {0xf4, 0x90, 0x80, 0x80}, {0xe0, 0x80, 0xaf, 'x', 0xc3}}
	for i := range 256 {
		texts = append(texts, []byte{'x', byte(i), 0x9f, 0x98, 'y'}, []byte{0xf0, byte(i), 0xbf}, []byte{0xe0, byte(i), 0xbf})
	}
	in, _ := json.Marshal(texts)
	c := exec.Command("python3", "-c", `
import base64, json, sys, unicodedata
out = []
for b in json.load(sys.stdin):
    s = base64.b64decode(b).decode("utf-8", "replace")
    out.append((s, "%r" % s, json.dumps({"b": s, "a": [], "c": {}, "d": [1, None, True]}, indent=1, sort_keys=True, ensure_ascii=False),
                "new" if any(unicodedata.category(c) == "Cn" for c in s) else ""))
print(json.dumps(out))`)
	c.Stdin, c.Stderr = bytes.NewReader(in), os.Stderr
	out, err := c.Output()
	if err != nil {
		t.Fatal(err)
	}
	var there [][4]string
	if err := json.Unmarshal(out, &there); err != nil {
		t.Fatal(err)
	}
	for i, b := range texts {
		s := decode(b)
		j := dumpJSON((&Object{}).Set("b", s).Set("a", []any{}).Set("c", &Object{}).Set("d", []any{1, nil, true}), jsonStyle{sorted: true})
		// a character that one of the two is too old to know is shown by the other
		if there[i][3] != "" || strings.IndexFunc(s, func(r rune) bool {
			return !unicode.In(r, unicode.L, unicode.M, unicode.N, unicode.P, unicode.S, unicode.Z, unicode.C)
		}) >= 0 {
			continue
		}
		if s != there[i][0] || repr(s) != there[i][1] || j != there[i][2] {
			t.Errorf("% x: %q %s %s\nPython: %q %s %s", b, s, repr(s), j, there[i][0], there[i][1], there[i][2])
		}
	}
}

// known/gpu.json has the tensors that the graph programs declare (gpu/bm/runtime/ops/families): the
// name, with %d for the layer, and the types. Types after the word "test" are left out: no card has run them.
// So are those in metal_too(...): a Mac alone takes them.
func TestGPUPrograms(t *testing.T) {
	line := regexp.MustCompile(`^l?tensor\s+\w+\s+"([^"]+)"(?:\s+optional)?\s+types((?: (?:f32|f16|bf16|mxfp4|q\d\w*|iq\d\w*))+)`)
	macs := regexp.MustCompile(` metal_too\([^)]*\)`)
	for arch, e := range gpuEngines() {
		var declared [][2]string
		for _, f := range strings.Split(e.Programs, ", ") {
			for _, l := range strings.Split(source(t, "gpu/bm/runtime/ops/families/"+f), "\n") {
				m := line.FindStringSubmatch(macs.ReplaceAllString(l, ""))
				if m == nil {
					if strings.HasPrefix(l, "tensor ") || strings.HasPrefix(l, "ltensor ") {
						t.Errorf("%s: not read: %s", f, l)
					}
					continue
				}
				types := strings.Fields(strings.ToUpper(m[2]))
				slices.Sort(types)
				declared = append(declared, [2]string{m[1], strings.Join(slices.Compact(types), " ")})
			}
		}
		if !reflect.DeepEqual(e.Tensors, declared) {
			t.Errorf("%s: known/gpu.json has\n%v\nthe program declares\n%v", arch, e.Tensors, declared)
		}
	}
}

// What the GPU images refuse, and what they say of the cards.
func TestGPURules(t *testing.T) {
	moe := map[string]string{"token_embd.weight": "Q5_K", "output.weight": "Q6_K", "blk.0.ffn_gate_exps.weight": "Q4_K", "blk.0.ffn_up_exps.weight": "Q4_K", "blk.0.ffn_down_exps.weight": "Q6_K"}
	xs := []string{"blk.0.ffn_gate_exps.weight", "IQ4_XS", "blk.0.ffn_up_exps.weight", "IQ4_XS", "blk.0.ffn_down_exps.weight", "Q5_K"}
	oss := []string{"token_embd.weight", "Q8_0", "output.weight", "Q8_0", "blk.0.ffn_gate_exps.weight", "MXFP4", "blk.0.ffn_up_exps.weight", "MXFP4", "blk.0.ffn_down_exps.weight", "MXFP4"}
	with := func(l []string, more ...string) []string { return slices.Concat(l, more) }
	for _, c := range []struct {
		arch   string
		change []string
		want   string
	}{
		{"gpt-oss", oss, ""}, {"gpt-oss", with(oss, "output.weight", "Q6_K"), "output.weight has type Q6_K"},
		{"qwen4exp", nil, ""}, {"qwen4exp", xs, ""}, {"qwen3moe", nil, ""},
		{"qwen4exp", []string{"output.weight", "Q8_0"}, "output.weight has type Q8_0"},
		{"qwen4exp", []string{"token_embd.weight", "IQ4_NL"}, "token_embd.weight has type IQ4_NL"},
		{"qwen4exp", []string{"blk.0.ffn_up_exps.weight", "IQ4_XS"}, "layer 0's experts have types Q4_K, IQ4_XS, Q6_K"},
		{"qwen4exp", with(xs, "blk.0.ffn_down_exps.weight", "Q6_K"), "layer 0's experts"},
		{"qwen4exp", []string{"blk.0.ffn_gate_shexp.weight", "Q8_0", "blk.0.ffn_up_shexp.weight", "Q4_K"}, "layer 0's shared expert"},
		{"qwen3moe", xs, "blk.0.ffn_gate_exps.weight has type IQ4_XS"},
		{"qwen3moe", []string{"blk.1.ffn_gate_exps.weight", "Q8_0"}, ""}, // a next-token layer: not read
		{"phi3", []string{"token_embd.weight", "Q5_K"}, "token_embd.weight has type Q5_K"},
		{"gemma4", nil, ""}, {"gemma4", []string{"token_embd.weight", "Q5_K"}, "token_embd.weight has type Q5_K"},
		{"gemma4", []string{"per_layer_token_embd.weight", "Q8_0"}, "per-layer embeddings (E2B, E4B)"},
		{"gemma4", []string{"blk.0.ffn_gate_inp.weight", "F32", "blk.0.ffn_gate_up_exps.weight", "Q4_K", "blk.0.ffn_down_exps.weight", "Q5_1"}, ""},
		{"gemma4", []string{"blk.0.ffn_gate_up_exps.weight", "Q5_1"}, "blk.0.ffn_gate_up_exps.weight has type Q5_1"},
		{"muse-glimmer", nil, ""}, {"muse-glimmer", []string{"output.weight", "Q6_K"}, "output.weight has type Q6_K"},
		{"muse-glimmer", []string{"blk.0.ffn_down.weight", "Q5_K"}, "blk.0.ffn_down.weight has type Q5_K"},
	} {
		s := &shape{arch: c.arch, layers: 1, mtp: 1, tensor: map[string]string{}}
		if c.arch == "phi3" || c.arch == "gemma4" || c.arch == "muse-glimmer" {
			s.tensor["token_embd.weight"] = "Q4_K"
		} else {
			for k, v := range moe {
				s.tensor[k] = v
			}
		}
		for i := 0; i < len(c.change); i += 2 {
			s.tensor[c.change[i]] = c.change[i+1]
		}
		if why := s.tensors(gpuEngines()[c.arch]); (why == "") != (c.want == "") || !strings.Contains(why, c.want) {
			t.Errorf("%s with %v: %q, want %q", c.arch, c.change, why, c.want)
		}
	}

	q35 := func(change func(*shape)) *shape {
		s := &shape{"qwen35", 1, 0, 16, 4, 0, 0, []string{"Q4_K"}, map[string]string{"blk.0.ssm_alpha.weight": "Q4_K"}, 0, false}
		change(s)
		return s
	}
	dense := func(change func(*shape)) *shape {
		s := &shape{"qwen3", 1, 0, 16, 4, 128, 2048, []string{"F32", "Q4_K"}, map[string]string{"token_embd.weight": "Q4_K"}, 0, false}
		change(s)
		return s
	}
	gemma := func(dim int64, experts string) *shape {
		return &shape{"gemma4", 1, 0, 16, 2, 512, dim, []string{"Q4_K"}, map[string]string{"blk.0.ffn_gate_up_exps.weight": experts}, 0, false}
	}
	const untried = "a file of this kind has not run on a GPU for nvidia-linux images yet"
	for _, c := range []struct {
		what    string
		s       *shape
		says    string // of the engine
		refused string
	}{
		{"Gemma 4 26B-A4B", gemma(2816, "Q4_K"), "gemma4.asm", ""}, {"Gemma 4 31B", gemma(5376, ""), "gemma4.asm", ""}, {"Gemma 4 12B", gemma(3840, ""), "gemma4.asm", ""},
		{"Gemma 4 of a width that there is no model of", gemma(1664, ""), "", untried},
		{"Gemma 4 26B-A4B with experts in Q6_K", gemma(2816, "Q6_K"), "", "experts=Q6_K"},
		{"Qwen3.5", q35(func(*shape) {}), "or upstream's bare-metal Qwen3.5 engine", ""},
		{"Qwen3.5-27B", q35(func(s *shape) { s.heads = 24 }), "families/qwen35.asm)", ""},
		{"Qwen3.5-27B with an MTP block", q35(func(s *shape) { s.heads, s.mtp = 24, 1 }), "families/qwen35.asm)", ""},
		{"Qwen3.5, 3 heads a KV head", q35(func(s *shape) { s.heads = 12 }), "", "heads=3"},
		{"Qwen3.5 with an MTP block", q35(func(s *shape) { s.mtp = 1 }), "families/qwen35.asm)", ""},
		{"Qwen3.5 with two MTP blocks", q35(func(s *shape) { s.mtp = 2 }), "", "mtp=2"},
		{"a mixture of Qwen3.5's", q35(func(s *shape) { s.arch, s.kvHeads = "qwen35moe", 2 }), "qwen35moe.asm", ""},
		{"Muse Glimmer", &shape{"muse-glimmer", 1, 0, 32, 2, 128, 6656, []string{"F32", "Q4_K"}, map[string]string{"token_embd.weight": "Q4_K", "output.weight": "Q4_K"}, 0, false}, "muse.asm", ""},
		{"Qwen3", dense(func(*shape) {}), "qwen3.asm", ""},
		{"a type that no program reads", dense(func(s *shape) { s.types = []string{"F32", "Q3_K"} }), "", "does not read tensors of type Q3_K"},
		{"Qwen3 with heads of 96", dense(func(s *shape) { s.headDim = 96 }), "", "attention heads of 128 values, this model's have 96"},
		{"Llama with heads of 64", dense(func(s *shape) { s.arch, s.headDim = "llama", 64 }), "llama.asm", ""},
		{"Llama, 16 heads a KV head", dense(func(s *shape) { s.arch, s.headDim, s.heads, s.kvHeads = "llama", 64, 32, 2 }), "", "up to 8 query heads a KV head, this model has 32 to 2"},
		{"rows of 2080", dense(func(s *shape) { s.dim = 2080 }), "", "rows of a multiple of 128 values, this model's have 2080"},
		{"no GPU engine", dense(func(s *shape) { s.arch = "granitehybrid" }), "", "granitehybrid runs on the CPU images"},
	} {
		says, err := c.s.gpuCheck(cards.Start, GPULinux)
		if (err != nil) != (c.refused != "") || err != nil && !strings.Contains(err.Error(), c.refused) || !strings.Contains(says, c.says) {
			t.Errorf("%s: %q, %v", c.what, says, err)
		}
	}
}
