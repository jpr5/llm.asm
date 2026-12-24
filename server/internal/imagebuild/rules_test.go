package imagebuild

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"reflect"
	"slices"
	"testing"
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
		Moe               string
		Control, User, Un int
	}
	script(t, `
print(json.dumps(dict(arch=tie.ARCH_BUILD, types=tie.TYPE_NAMES, files=tie.FILE_TYPES, matrix=sorted(tie.MATRIX_OK), k=sorted(tie.K_TYPES),
    added=sorted(tie.QWEN_ADDED), specials=tie.qwen3_specials(), hashes={k: ["%016x" % h for h in v] for k, v in tie.engine_templates().items()},
    rules=[(k, a.decode(), b.decode()) for k, a, b in tie.template_rules()], programs=tie.template_programs(),
    known={f: {"%016x" % h: n for h, (n, b) in v.items()} for f, v in tie.known_template_texts().items()},
    fat32=tie.FAT32_MAX, part=tie.GPU_SPLIT, ctx=tie.RAW_CTX, row=tie.RAW_ROW, group=tie.RAW_GROUP, moe=tie.MXFP4_OK.pattern,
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
			got := rawMemory(f.Arch, kv("attention.head_count"), kv("attention.head_count_kv"), kv("attention.key_length"), kv("embedding_length"), tensors, m)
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
	var there [][3]string
	script(t, fmt.Sprintf(`
import base64
out = []
for b in json.load(open(%q)):
    s = base64.b64decode(b).decode("utf-8", "replace")
    out.append((s, "%%r" %% s, json.dumps({"b": s, "a": [], "c": {}, "d": [1, None, True]}, indent=1, sort_keys=True, ensure_ascii=False)))
print(json.dumps(out))`, f), &there)
	for i, b := range texts {
		s := decode(b)
		j := dumpJSON((&Object{}).Set("b", s).Set("a", []any{}).Set("c", &Object{}).Set("d", []any{1, nil, true}), jsonStyle{sorted: true})
		if s != there[i][0] || repr(s) != there[i][1] || j != there[i][2] {
			t.Errorf("% x: %q %s %s\nPython: %q %s %s", b, s, repr(s), j, there[i][0], there[i][1], there[i][2])
		}
	}
}
