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
	for _, x := range templateRules {
		rules = append(rules, [3]string{fmt.Sprint(x.kind), x.a, x.b})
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
	for _, x := range templateRules {
		if kinds[int(x.kind)] == "" {
			t.Errorf("template kind %d has no program in the no-OS images", x.kind)
		}
	}

	// the texts of the known templates
	texts, err := filepath.Glob(checkout + "aarch64/tests/*chat_template*.jinja")
	if err != nil || len(texts) == 0 {
		t.Fatal(err, texts)
	}
	for _, f := range []string{"qwen3", "qwen35"} {
		known, there := map[string]string{}, map[string]string{}
		for _, k := range knownTemplates(f) {
			known[fmt.Sprintf("%016x", k.hash)] = k.file
		}
		for _, name := range texts {
			b, err := os.ReadFile(name)
			if err != nil {
				t.Fatal(err)
			}
			if h := fmt.Sprintf("%016x", fnv1a64(b)); slices.Contains(accepted[f], h) {
				there[h] = filepath.Base(name)
			}
		}
		same("the template texts of "+f+" (copy aarch64/tests/*chat_template*.jinja to known/templates)", known, there)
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
	if x := gib(1<<32 - 1); x < 1<<19 {
		t.Errorf("%d GiB for a state of a million", x)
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
		{"gemma4", []string{"blk.0.ffn_gate_up_exps.weight", "Q6_K"}, "layer 0's experts have type Q6_K"},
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
		s := &shape{"qwen35", 1, 0, 16, 4, 0, 0, []string{"Q4_K"}, map[string]string{"blk.0.ssm_alpha.weight": "Q4_K"}}
		change(s)
		return s
	}
	dense := func(change func(*shape)) *shape {
		s := &shape{"qwen3", 1, 0, 16, 4, 128, 2048, []string{"F32", "Q4_K"}, map[string]string{"token_embd.weight": "Q4_K"}}
		change(s)
		return s
	}
	gemma := func(dim int64) *shape { return &shape{"gemma4", 0, 0, 16, 2, 512, dim, nil, nil} }
	const l40s, untried = "in exact mode on an L40S only", "has not run on a GPU yet"
	for _, c := range []struct {
		what    string
		s       *shape
		says    string // of the engine
		refused string
	}{
		{"Gemma 4 26B-A4B", gemma(2816), "gemma4.asm", ""}, {"Gemma 4 31B", gemma(5376), "gemma4.asm", ""}, {"Gemma 4 12B", gemma(3840), "gemma4.asm", ""},
		{"Gemma 4 E2B", gemma(1536), "", "GPUs have run 26B-A4B, 12B and 31B only"},
		{"Qwen3.5", q35(func(*shape) {}), "or upstream's bare-metal Qwen3.5 engine", ""},
		{"Qwen3.5-27B", q35(func(s *shape) { s.heads = 24 }), l40s, ""},
		{"Qwen3.5-27B with an MTP block", q35(func(s *shape) { s.heads, s.mtp = 24, 1 }), l40s, ""},
		{"Qwen3.5-27B, ssm_alpha in F32", q35(func(s *shape) { s.heads, s.tensor["blk.0.ssm_alpha.weight"] = 24, "F32" }), "", "F32 ssm_alpha) " + untried},
		{"Qwen3.5, 3 heads a KV head", q35(func(s *shape) { s.heads = 12 }), "", "12 query heads to 4 KV heads) " + untried},
		{"Qwen3.5 with an MTP block", q35(func(s *shape) { s.mtp = 1 }), "", "an MTP block) " + untried},
		{"a mixture of Qwen3.5's", q35(func(s *shape) { s.arch, s.kvHeads = "qwen35moe", 2 }), "qwen35moe.asm", ""},
		{"Muse Glimmer", &shape{"muse-glimmer", 1, 0, 32, 2, 128, 6656, []string{"F32", "Q4_K"}, map[string]string{"token_embd.weight": "Q4_K", "output.weight": "Q4_K"}}, "muse.asm", ""},
		{"Qwen3", dense(func(*shape) {}), "qwen3.asm", ""},
		{"a type that no program reads", dense(func(s *shape) { s.types = []string{"F32", "Q3_K"} }), "", "does not read tensors of type Q3_K"},
		{"Qwen3 with heads of 96", dense(func(s *shape) { s.headDim = 96 }), "", "attention heads of 128 values, this model's have 96"},
		{"Llama with heads of 64", dense(func(s *shape) { s.arch, s.headDim = "llama", 64 }), "llama.asm", ""},
		{"Llama, 16 heads a KV head", dense(func(s *shape) { s.arch, s.headDim, s.heads, s.kvHeads = "llama", 64, 32, 2 }), "", "up to 8 query heads a KV head, this model has 32 to 2"},
		{"rows of 2080", dense(func(s *shape) { s.dim = 2080 }), "", "rows of a multiple of 128 values, this model's have 2080"},
		{"no GPU engine", dense(func(s *shape) { s.arch = "nemotron_h" }), "", "nemotron_h runs on the CPU images"},
	} {
		says, err := c.s.gpuCheck()
		if (err != nil) != (c.refused != "") || err != nil && !strings.Contains(err.Error(), c.refused) || !strings.Contains(says, c.says) {
			t.Errorf("%s: %q, %v", c.what, says, err)
		}
	}

	const both, fast = "fast and exact mode", "fast mode only"
	for _, c := range []struct{ arch, types, volta, blackwell, only string }{
		{"qwen3", "F32 Q4_K Q6_K", both, both, ""}, {"llama", "F32 Q4_K", fast, "not tried", ""}, {"qwen3", "F32 Q8_0", "does not start", "not tried", ""},
		{"qwen35", "F32 Q4_K", "does not start", both, ""}, {"qwen35", "F32 Q6_K Q4_K Q5_K Q8_0", "does not start", both, ""}, {"qwen35", "F32 Q5_K Q6_K Q8_0", "does not start", "not tried", ""},
		{"qwen35moe", "F32 Q4_K", "does not start", "fast mode, on an RTX PRO 4500 exact mode too", ""},
		{"qwen35moe", "F32 Q4_K Q5_K Q6_K Q8_0", "does not start", both + ", on an RTX PRO 4500 alone", ""}, {"qwen35moe", "F32 Q3_K", "does not start", "not tried", ""},
		{"muse-glimmer", "F32 Q4_K", "does not start", "not tried", "the cards that have run it"},
		{"qwen4exp", "F16 F32 BF16 IQ4_XS Q4_K Q5_K Q6_K Q8_0", "does not start", both + ", on an RTX PRO 4500 alone", ""}, {"qwen4exp", "F16 F32 BF16 Q4_K Q5_K Q6_K Q8_0", "does not start", "not tried", ""},
		{"gemma4", "F32 Q4_K Q5_1 Q8_0", "does not start", both + ", on an RTX PRO 4500 alone", ""}, {"gemma4", "F32 Q4_K Q6_K", "does not start", "not tried", ""},
	} {
		s := &shape{arch: c.arch, headDim: 128, dim: map[string]int64{"gemma4": 2816}[c.arch], types: strings.Fields(c.types)}
		if !strings.HasPrefix(s.volta(), c.volta) || !strings.HasPrefix(s.blackwell(), c.blackwell) || !strings.Contains(s.only(), c.only) || (s.only() == "") != (c.only == "") {
			t.Errorf("%s, %s: %q %q %q", c.arch, c.types, s.volta(), s.blackwell(), s.only())
		}
	}
}
