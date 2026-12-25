package imagebuild

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"reflect"
	"slices"
	"strings"
	"testing"
	"unicode"
)

const checkout = "../../../"

// script runs Python with scripts/tie loaded as the module tie, and reads the JSON it prints.
func script(t *testing.T, code string, into any) {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("no python3")
	}
	c := exec.Command("python3", "-c", `
import importlib.machinery, importlib.util, json, sys
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_loader("tie", importlib.machinery.SourceFileLoader("tie", "`+checkout+`scripts/tie"))
tie = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tie)
`+code)
	var stderr bytes.Buffer
	c.Stderr = &stderr
	out, err := c.Output()
	if err != nil {
		t.Fatalf("%v\n%s", err, stderr.String())
	}
	if err := json.Unmarshal(out, into); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
}

// The tables in the program are the ones of the sources the engines are assembled from,
// which scripts/tie reads, and its own.
func TestRulesAreTheEngines(t *testing.T) {
	var s struct {
		Arch              map[string]string
		Types, Files      map[string]string
		Matrix, K, Added  []string
		Specials          [][]any
		Hashes            map[string][]string
		Rules             [][]any
		Programs          map[string]string
		Known             map[string]map[string]string
		Fat32, Part, Ctx  int64
		Row               map[string]float64
		Group             map[string]string
		Moe, NV           string
		Control, User, Un int
	}
	script(t, `
print(json.dumps(dict(arch=tie.ARCH_BUILD, types=tie.TYPE_NAMES, files=tie.FILE_TYPES, matrix=sorted(tie.MATRIX_OK), k=sorted(tie.K_TYPES),
    added=sorted(tie.QWEN_ADDED), specials=tie.qwen3_specials(), hashes={k: ["%016x" % h for h in v] for k, v in tie.engine_templates().items()},
    rules=[(k, a.decode(), b.decode()) for k, a, b in tie.template_rules()], programs=tie.template_programs(),
    known={f: {"%016x" % h: n for h, (n, b) in v.items()} for f, v in tie.known_template_texts().items()},
    fat32=tie.FAT32_MAX, part=tie.GPU_SPLIT, ctx=tie.RAW_CTX, row=tie.RAW_ROW, group=tie.RAW_GROUP, moe=tie.MXFP4_OK.pattern, nv=tie.NVFP4_OK.pattern,
    control=tie.TOK_CONTROL, user=tie.TOK_USER, un=tie.TOK_UNUSED)))`, &s)
	same := func(what string, here, there any) {
		if !reflect.DeepEqual(here, there) {
			t.Errorf("%s: the program has\n%v\nthe checkout\n%v", what, here, there)
		}
	}
	sorted := func(l []string) []string { return slices.Sorted(slices.Values(l)) }
	names := func(l any) map[string]string {
		m := map[string]string{}
		for it := reflect.ValueOf(l).MapRange(); it.Next(); {
			m[fmt.Sprint(it.Key())] = it.Value().String()
		}
		return m
	}
	same("the architectures", archBuild, s.Arch)
	same("the types", names(typeNames), s.Types)
	same("the file types", names(fileTypes), s.Files)
	same("the matrix types", sorted(matrixTypes), s.Matrix)
	same("the K types", sorted(kTypes), s.K)
	same("Qwen's added tokens", sorted(qwenAdded), s.Added)
	same("the template programs", names(templatePrograms), s.Programs)
	same("the MXFP4 names", mxfp4Names.String(), "^"+s.Moe)
	same("the NVFP4 names", nvfp4Names.String(), "^"+s.NV)
	same("the limits", []int64{fat32Max, partSize, rawCtx, tokControl, tokUser, tokUnused}, []int64{s.Fat32, s.Part, s.Ctx, int64(s.Control), int64(s.User), int64(s.Un)})
	same("the rows", rawRow, s.Row)
	same("the groups", rawGroup, s.Group)
	var specials, rules [][]any
	for _, x := range qwen3Specials {
		specials = append(specials, []any{float64(x.id), x.text})
	}
	same("Qwen3's tokens", specials, s.Specials)
	for _, x := range templateRules {
		rules = append(rules, []any{float64(x.kind), x.a, x.b})
	}
	same("the template rules", rules, s.Rules)
	hashes, known := map[string][]string{}, map[string]map[string]string{}
	for f, l := range engineTemplates {
		for _, h := range l {
			hashes[f] = append(hashes[f], fmt.Sprintf("%016x", h))
		}
	}
	same("the template hashes", hashes, s.Hashes)
	for _, f := range []string{"qwen3", "qwen35"} {
		known[f] = map[string]string{}
		for _, k := range knownTemplates(f) {
			known[f][fmt.Sprintf("%016x", k.hash)] = k.file
		}
	}
	delete(s.Known, "qwen4") // known by its hash; no other text is made into it
	same("the template texts (copy aarch64/tests/*chat_template*.jinja to known/templates)", known, s.Known)
}

// The estimate against what the images had in use on EC2, and against the script's.
func TestRawMemory(t *testing.T) {
	b, err := os.ReadFile(checkout + "scripts/dist/raw-memory.json")
	if err != nil {
		t.Fatal(err)
	}
	var files map[string]struct {
		Arch         string
		KV           map[string]any
		Tensors      [][4]json.RawMessage
		Arm64, Amd64 int64
	}
	if err := json.Unmarshal(b, &files); err != nil {
		t.Fatal(err)
	}
	var there map[string]int64
	script(t, `
out = {}
for name, m in json.load(open(tie.REPO + "/scripts/dist/raw-memory.json")).items():
    tens = {(k if l < 0 else "blk.%d.%s" % (l, k)): (dims, tn) for k, dims, tn, ls in m["tensors"] for l in ls}
    kv = {"%s.%s" % (m["arch"], k): v for k, v in m["kv"].items()}
    for mach in ("arm64", "amd64"):
        out[name + " " + mach] = tie.raw_memory(m["arch"], kv, tens, mach)
print(json.dumps(out))`, &there)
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
			if got != there[name+" "+m] {
				t.Errorf("%s, %s: %d, scripts/tie says %d", name, m, got, there[name+" "+m])
			}
			if got < used || got > used*7/6 {
				t.Errorf("%s, %s: %d, measured %d", name, m, got, used)
			}
		}
	}
}

// decode against Python's errors="replace", repr against its %r.
func TestTextAsPython(t *testing.T) {
	texts := [][]byte{[]byte("plain"), []byte("a'b"), []byte(`a'b"c`), []byte("\x1b[31m\x00\x7f\n\r\t\\"), []byte("é 東京 🙂 \u00a0\u200b\u2028\u202e\ufeff\U000e0001"),
		{0xff}, {0xe2, 0x82}, {0xe2, 0x82, 'a'}, {0xf0, 0x9f, 0x99}, {0xf0, 0x80, 0x80, 0x80}, {0xed, 0xa0, 0x80}, {0xc0, 0xaf}, {0xf4, 0x90, 0x80, 0x80}, {0xe0, 0x80, 0xaf, 'x', 0xc3}}
	for i := range 256 {
		texts = append(texts, []byte{'x', byte(i), 0x9f, 0x98, 'y'}, []byte{0xf0, byte(i), 0xbf}, []byte{0xe0, byte(i), 0xbf})
	}
	in, _ := json.Marshal(texts)
	f := t.TempDir() + "/texts"
	os.WriteFile(f, in, 0o644)
	var there [][4]string
	script(t, fmt.Sprintf(`
import base64, unicodedata
out = []
for b in json.load(open(%q)):
    s = base64.b64decode(b).decode("utf-8", "replace")
    out.append((s, "%%r" %% s, json.dumps({"b": s, "a": [], "c": {}, "d": [1, None, True]}, indent=1, sort_keys=True, ensure_ascii=False),
                "new" if any(unicodedata.category(c) == "Cn" for c in s) else ""))
print(json.dumps(out))`, f), &there)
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

// The GPU checks against scripts/tie's, on made-up files of every family.
func TestGPURules(t *testing.T) {
	type file struct {
		Arch                                      string
		Layers, MTP, Heads, KVHeads, HeadDim, Dim int64
		Tensor                                    map[string]string
	}
	var files []file
	for arch := range archBuild {
		base := map[string]string{"token_embd.weight": "Q4_K", "output.weight": "Q6_K", "output_norm.weight": "F32"}
		for _, k := range []string{"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_shexp", "ffn_up_shexp"} {
			base["blk.0."+k+".weight"], base["blk.1."+k+".weight"] = "Q4_K", "Q4_K"
		}
		add := func(change func(*file)) {
			f := file{arch, 2, 0, 16, 4, 128, 2048, map[string]string{}}
			for k, v := range base {
				f.Tensor[k] = v
			}
			change(&f)
			files = append(files, f)
		}
		add(func(*file) {})
		add(func(f *file) { f.Tensor["output.weight"] = "Q4_K" })
		add(func(f *file) { f.MTP = 1 })
		add(func(f *file) { f.Heads, f.KVHeads = 24, 4 })
		add(func(f *file) { f.Heads, f.KVHeads, f.MTP = 24, 4, 1 })
		add(func(f *file) { f.Heads, f.KVHeads, f.Tensor["blk.0.ssm_alpha.weight"] = 24, 4, "F32" })
		add(func(f *file) { f.Heads, f.KVHeads, f.Tensor["blk.0.ffn_up.weight"] = 24, 4, "IQ4_XS" })
		add(func(f *file) { f.Heads, f.KVHeads = 12, 4 })
		add(func(f *file) { f.HeadDim, f.Heads, f.KVHeads = 64, 32, 2 })
		add(func(f *file) { f.HeadDim, f.KVHeads = 64, 0 })
		add(func(f *file) { f.HeadDim = 96 })
		add(func(f *file) { f.Dim = 2080 })
		add(func(f *file) { // gpt-oss-20b's
			f.HeadDim, f.Heads, f.KVHeads, f.Dim = 64, 64, 8, 2880
			for k := range f.Tensor {
				if f.Tensor[k] = "Q8_0"; strings.Contains(k, "exps") {
					f.Tensor[k] = "MXFP4"
				} else if k == "output_norm.weight" {
					f.Tensor[k] = "F32"
				}
			}
		})
		for _, dim := range []int64{2816, 5376, 3840, 3072} { // Gemma 4's: 26B-A4B, 31B, 12B, and one that no GPU has run
			for _, ty := range []string{"Q4_K", "Q6_K"} {
				add(func(f *file) {
					f.HeadDim, f.KVHeads, f.Dim = 512, 2, dim
					f.Tensor["blk.1.ffn_gate_up_exps.weight"] = ty
				})
			}
		}
		add(func(f *file) { delete(f.Tensor, "output.weight") })
		add(func(f *file) { delete(f.Tensor, "blk.1.ffn_up_exps.weight") })
		for name := range base {
			for _, ty := range []string{"F16", "Q8_0", "Q5_K", "Q6_K", "IQ4_XS", "IQ4_NL", "Q2_K", "MXFP4"} {
				add(func(f *file) { f.Tensor[name] = ty })
			}
		}
		add(func(f *file) {
			for _, k := range []string{"gate", "up"} {
				f.Tensor["blk.0.ffn_"+k+"_exps.weight"], f.Tensor["blk.1.ffn_"+k+"_shexp.weight"] = "IQ4_XS", "Q8_0"
			}
		})
	}
	name := t.TempDir() + "/files"
	b, _ := json.Marshal(files)
	os.WriteFile(name, b, 0o644)
	var there struct {
		Engines map[string][]any
		Heads   map[string][]int64
		Files   [][4]string
	}
	script(t, fmt.Sprintf(`
out = []
for f in json.load(open(%q)):
    types = {}
    for x in f["Tensor"].values():
        types[x] = types.get(x, 0) + 1
    r = dict(architecture=f["Arch"], layers=f["Layers"], next_layers=f["MTP"], heads=f["Heads"], kv_heads=f["KVHeads"], head_dim=f["HeadDim"], dim=f["Dim"],
             bytes=1, tensor_type=f["Tensor"], tensor_types=dict(sorted(types.items())))
    try:
        said = tie.gpu_check(r, disk=False)
    except tie.Refused as e:
        said = "refused: %%s" %% e
    out.append((said, tie.gpu_volta(r), tie.gpu_blackwell(r), tie.gpu_only(r)))
print(json.dumps(dict(files=out, heads=tie.GPU_HEADS, engines={a: [p, sorted(t), [[n, " ".join(sorted(x))] for n, o, x in tie.program_types(p)]] for a, (p, t) in tie.GPU_ENGINES.items()})))`, name), &there)
	for i, f := range files {
		s := &shape{f.Arch, f.Layers, f.MTP, f.Heads, f.KVHeads, f.HeadDim, f.Dim, nil, f.Tensor}
		for _, ty := range f.Tensor {
			s.types = append(s.types, ty)
		}
		slices.Sort(s.types)
		s.types = slices.Compact(s.types)
		said, err := s.gpuCheck()
		if err != nil {
			said = "refused: " + err.Error()
		}
		if got := [4]string{said, s.volta(), s.blackwell(), s.only()}; got != there.Files[i] {
			t.Errorf("%+v\nthis program: %q\nscripts/tie:  %q", f, got, there.Files[i])
		}
	}
	if !reflect.DeepEqual(gpuHeads, there.Heads) {
		t.Errorf("the heads: %v, scripts/tie has %v", gpuHeads, there.Heads)
	}
	have, _ := json.Marshal(gpuEngines())
	engines := map[string]map[string]any{}
	for a, e := range there.Engines {
		engines[a] = map[string]any{"Arch": a, "Programs": e[0], "Types": e[1], "Tensors": e[2]}
	}
	var here map[string]map[string]any
	json.Unmarshal(have, &here)
	if !reflect.DeepEqual(here, engines) {
		t.Error("known/gpu.json is not what gpu/bm/runtime/ops/families/*.asm declare now (GPU_ENGINES and program_types in scripts/tie)")
	}
}
