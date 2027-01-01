package steer

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

// kv and tensor are parts of a file as somebody might write them.
type kv struct {
	key string
	typ uint32
	v   any // string, uint32, float32, bool or []byte
}

type tensor struct {
	name  string
	dims  []uint64
	typ   uint32
	at    uint64
	value []float32
}

func file(version uint32, keys []kv, tensors []tensor) []byte {
	le := binary.LittleEndian
	b := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), version), uint64(len(tensors))), uint64(len(keys)))
	str := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	for _, k := range keys {
		str(k.key)
		b = le.AppendUint32(b, k.typ)
		switch v := k.v.(type) {
		case string:
			str(v)
		case uint32:
			b = le.AppendUint32(b, v)
		case float32:
			b = le.AppendUint32(b, math.Float32bits(v))
		case bool:
			b = append(b, map[bool]byte{true: 1}[v])
		case []byte:
			b = append(b, v...)
		}
	}
	for _, t := range tensors {
		str(t.name)
		b = le.AppendUint32(b, uint32(len(t.dims)))
		for _, d := range t.dims {
			b = le.AppendUint64(b, d)
		}
		b = le.AppendUint64(le.AppendUint32(b, t.typ), t.at)
	}
	b = append(b, make([]byte, -len(b)&31)...)
	for _, t := range tensors {
		for _, v := range t.value {
			b = le.AppendUint32(b, math.Float32bits(v))
		}
	}
	return b
}

func unit(n, at int) []float32 {
	v := make([]float32, n)
	v[at], v[at+1] = 0.6, -0.8
	return v
}

func good() ([]kv, []tensor) {
	a, b := unit(64, 3), unit(64, 9)
	h := sha256.New()
	binary.Write(h, binary.LittleEndian, a)
	binary.Write(h, binary.LittleEndian, b)
	return []kv{{"general.architecture", tString, "controlvector"}, {"controlvector.model_hint", tString, "qwen3"}, {"controlvector.layer_count", tU32, uint32(2)},
			{"general.name", tString, "a test"}, {"glp.spec_version", tU32, uint32(1)}, {"glp.mode", tString, "project"}, {"glp.alpha_default", tF32, float32(1.5)}, {"glp.rank", tU32, uint32(1)},
			{"glp.orthonormal", tBool, true}, {"glp.hook_point", tString, "residual_stream_post_layer"}, {"glp.layer_ids_zero_based", tString, "2,11"},
			{"glp.content_sha256", tString, hex.EncodeToString(h.Sum(nil))}, {"glp.base_model", tString, "some/model"}},
		[]tensor{{"direction.2", []uint64{64}, 0, 0, a}, {"direction.11", []uint64{64}, 0, 256, b}}
}

// words of a plan, from byte at on
func words(b []byte, at, n int) (w []uint32) {
	for ; n > 0; at, n = at+4, n-1 {
		w = append(w, binary.LittleEndian.Uint32(b[at:]))
	}
	return w
}

func f32(v float32) uint32 { return math.Float32bits(v) }

func TestGood(t *testing.T) {
	keys, tensors := good()
	b := file(3, keys, tensors)
	f, err := Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(b)
	i := f.Info(f.Alpha)
	if f.SHA256 != hex.EncodeToString(sum[:]) || i.Content != keys[11].v || i.Alpha != "1.5" || i.Layers != "2,11" || f.Width != 64 || f.Base != "some/model" || f.Warnings != nil {
		t.Errorf("read as %+v, %v", f, i)
	}
	p := f.Plan(0.25, 1)
	if len(p) != 128+2*256 || string(p[:8]) != "TIESTEER" || !slices.Equal(words(p, 8, 14), []uint32{1, 64, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}) ||
		!slices.Equal(words(p, 64, 16), []uint32{2, 1, f32(0.25), 0, 0, 0, 0, 0, 11, 1, f32(0.25), 0, 0, 0, 0, 0}) || !bytes.Equal(p[128:], b[len(b)-512:]) {
		t.Errorf("the plan is not the file's: % x", p[:128])
	}
	if p := f.Plan(0, 1); len(p) != 64 || p[16] != 0 {
		t.Errorf("alpha 0 is not an empty plan: % x", p)
	}
	// the order of the directions in the file is its own affair
	tensors[0], tensors[1] = tensors[1], tensors[0]
	tensors[0].at, tensors[1].at = 0, 256
	if f, err = Parse(file(3, keys, tensors)); err != nil || !bytes.Equal(f.Plan(0.25, 1), p) {
		t.Errorf("the same directions in another order: %v", err)
	}
	// numbers as texts, as the format's own test files have them
	keys, tensors = good()
	for i := range keys {
		switch keys[i].key {
		case "glp.spec_version", "glp.rank":
			keys[i].typ, keys[i].v = tString, "1.0"
		case "glp.alpha_default":
			keys[i].typ, keys[i].v = tString, "0.25"
		case "glp.orthonormal":
			keys[i].typ, keys[i].v = tString, "True"
		}
	}
	if f, err = Parse(file(3, keys, tensors)); err != nil || !bytes.Equal(f.Plan(f.Alpha, 1), p) {
		t.Errorf("numbers as texts: %v", err)
	}
}

// whole is a file with everything that version 4 has: two directions for each of two layers, probes, biases, scales, a clamp.
func whole() ([]kv, []tensor) {
	e := func(at int, more ...float32) []float32 { // more: at 40 and on
		v := make([]float32, 64)
		v[at] = 1
		copy(v[40:], more)
		return v
	}
	ts := []tensor{{"direction.0", nil, 0, 0, e(0)}, {"direction.0.1", nil, 0, 0, e(1)}, {"direction.5", nil, 0, 0, e(2)}, {"direction.5.1", nil, 0, 0, e(3)},
		{"probe.0", nil, 0, 0, e(0, 1)}, {"probe.0.1", nil, 0, 0, e(1, 0, 2)}, {"probe.5", nil, 0, 0, e(2)}, {"probe.5.1", nil, 0, 0, e(3, 0, 0, 3)}}
	all, probes := sha256.New(), sha256.New()
	for i := range ts {
		ts[i].dims, ts[i].at = []uint64{64}, uint64(256*i)
		binary.Write(all, binary.LittleEndian, ts[i].value)
		if i >= 4 {
			binary.Write(probes, binary.LittleEndian, ts[i].value)
		}
	}
	return []kv{{"general.architecture", tString, "controlvector"}, {"controlvector.model_hint", tString, "qwen3"}, {"controlvector.layer_count", tU32, uint32(2)},
		{"glp.spec_version", tU32, uint32(4)}, {"glp.mode", tString, "project"}, {"glp.hook_point", tString, "residual_stream_post_layer"}, {"glp.alpha_default", tF32, float32(2)},
		{"glp.rank", tU32, uint32(2)}, {"glp.orthonormal", tBool, true}, {"glp.dir_scales", tString, "1.0,0.5"}, {"glp.layer_scales", tString, "5:0.25"},
		{"glp.clamp", tString, "relu"}, {"glp.stream_convention", tString, "single"}, {"glp.orientation_margin", tString, "0.0:3,0.1:0.5,5.0:1,5.1:2e-3"},
		{"glp.layer_biases", tString, "5.0:-1.5,5.1:0.75"}, {"glp.content_sha256", tString, hex.EncodeToString(all.Sum(nil))}, {"glp.probe_sha256", tString, hex.EncodeToString(probes.Sum(nil))},
		{"general.tags", tArray, append([]byte{8, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0}, "ab"...)}}, ts
}

func TestVersion4(t *testing.T) {
	keys, tensors := whole()
	b := file(3, keys, tensors)
	f, err := Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	p := f.Plan(f.Alpha, 1)
	n := func(v float32) uint32 { return f32(v) }
	if len(p) != 192+8*256 || !slices.Equal(words(p, 8, 4), []uint32{1, 64, 4, 3}) || !bytes.Equal(p[192:], b[len(b)-8*256:]) || !slices.Equal(words(p, 64, 32), []uint32{
		0, 2, n(2), 0, 0, 0, 0, 0, 0, 1, n(1), 0, 0, 0, 0, 0,
		5, 2, n(0.5), n(-1.5), 0, 0, 0, 0, 5, 1, n(0.25), n(0.75), 0, 0, 0, 0}) {
		t.Errorf("the plan: % x", p[:192])
	}
	if i := f.Info(f.Alpha); i.Layers != "0,5" || f.Rank != 2 || f.Warnings != nil {
		t.Errorf("read as %+v", f)
	}
	// a direction whose scale is 0 is left out, and the count of its layer goes with it
	keys[9].v = "0,1"
	if f, err = Parse(file(3, keys, tensors)); err != nil {
		t.Fatal(err)
	}
	if p = f.Plan(1, 1); len(p) != 128+4*256 || !slices.Equal(words(p, 64, 2), []uint32{0, 1}) || !slices.Equal(words(p, 96, 2), []uint32{5, 1}) || !bytes.Equal(p[128:384], b[len(b)-7*256:][:256]) {
		t.Errorf("without the first directions: % x", p[:128])
	}
}

// A threshold goes into the bias: the file's, or a layer's own.
func TestThreshold(t *testing.T) {
	for _, c := range []struct {
		key  kv
		want []float32
	}{
		{kv{"glp.clamp_tau", tF32, float32(0.5)}, []float32{0.5, 0.5, -1.5 + 0.5, 0.75 + 0.5}},
		{kv{"glp.layer_taus", tString, "5:2"}, []float32{0, 0, -1.5 + 2, 0.75 + 2}},
	} {
		keys, tensors := whole()
		f, err := Parse(file(3, append(keys, c.key), tensors))
		if err != nil {
			t.Fatal(err)
		}
		p := f.Plan(1, 1)
		for i, want := range c.want {
			if got := words(p, 64+32*i+12, 1)[0]; got != f32(want) {
				t.Errorf("%s: record %d has the bias %v, want %v", c.key.key, i, math.Float32frombits(got), want)
			}
		}
		if !strings.Contains(f.String(), "above a threshold") {
			t.Errorf("it says %q", f)
		}
	}
}

// An engine that keeps the stream divided by a scale gets the bias, and a vector to add, divided too; a strength is a factor.
func TestResidual(t *testing.T) {
	keys, tensors := whole()
	f, err := Parse(file(3, keys, tensors))
	if err != nil {
		t.Fatal(err)
	}
	p := f.Plan(2, 0.25)
	if got := words(p, 64+64+8, 2); !slices.Equal(got, []uint32{f32(0.5), f32(-1.5 * 4)}) {
		t.Errorf("the record of direction.5: % x", got)
	}
	keys, tensors = good()
	keys[5].v = "add"
	if f, err = Parse(file(3, keys, tensors)); err != nil {
		t.Fatal(err)
	}
	if got := words(f.Plan(1.5, 0.25), 72, 1); got[0] != f32(6) {
		t.Errorf("a vector to add at strength 1.5: %v", math.Float32frombits(got[0]))
	}
}

// general.alignment as GGUF has it: zeros between the tensors, and after the last one or not.
func TestAlignment(t *testing.T) {
	keys, tensors := good()
	b := file(3, append(keys, kv{"general.alignment", tU32, uint32(1024)}), tensors)
	i := bytes.Index(b, []byte("direction.2")) - 8
	info, vectors := b[i:len(b)-512], b[len(b)-512:]
	info = bytes.TrimRight(info, "\x00")
	info = append(info, make([]byte, 6)...) // the end of the second offset, 256 -> 1024
	le := binary.LittleEndian
	le.PutUint64(info[len(info)-8:], 1024)
	b = append(bytes.Clone(b[:i]), info...)
	b = append(b, make([]byte, -len(b)&1023)...)
	b = append(append(append(b, vectors[:256]...), make([]byte, 768)...), vectors[256:]...)
	want, _ := Parse(file(3, keys, tensors))
	for what, b := range map[string][]byte{"to the last value": b, "to the alignment": append(bytes.Clone(b), make([]byte, 768)...)} {
		f, err := Parse(b)
		if err != nil || !bytes.Equal(f.Plan(1, 1), want.Plan(1, 1)) {
			t.Errorf("%s: %v", what, err)
		}
	}
	for what, b := range map[string][]byte{"half the zeros": append(bytes.Clone(b), make([]byte, 300)...), "no zeros": append(bytes.Clone(b), bytes.Repeat([]byte{1}, 768)...)} {
		if _, err := Parse(b); err == nil || !strings.Contains(err.Error(), "after the last tensor") {
			t.Errorf("%s: %v", what, err)
		}
	}
}

// A file for a model with several copies of the residual stream is read whole, and no model with one takes it.
func TestFold(t *testing.T) {
	keys, tensors := good()
	keys[4].v, keys[9].v, keys[1].v = uint32(3), "hc_fold_pre_engram", "deepseek_v41"
	f, err := Parse(file(3, keys, tensors))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.For(&Model{Arch: "qwen3", Width: 64, Layers: 36}, CPU); err == nil || !strings.Contains(err.Error(), "several copies of the residual stream") {
		t.Errorf("a Qwen3 model: %v", err)
	}
	copies := &Model{Arch: "deepseek41", Width: 64, Layers: 36}
	if err := f.For(copies, CPU); err != nil {
		t.Errorf("a model of that kind: %v", err)
	}
	if err := f.For(copies, Some("qwen3")); err == nil || !strings.Contains(err.Error(), "this engine doesn't steer that kind yet") {
		t.Errorf("a model of that kind on a GPU: %v", err)
	}
	for place, says := range map[string]string{places[0]: "its files are for hc_fold_pre_engram", places[1]: "", places[2]: ""} {
		one := *f
		if one.Place = place; says == "" {
			if err := one.For(copies, CPU); err != nil {
				t.Errorf("%s: %v", place, err)
			}
		} else if err := one.For(copies, CPU); err == nil || !strings.Contains(err.Error(), says) {
			t.Errorf("%s: %v", place, err)
		}
	}
	for says, more := range map[string][]kv{
		"what \"project\" does there": {{"glp.mode", tString, "add"}}, "a clamp or biases at": {{"glp.clamp", tString, "relu"}}, "read from the mean": {{"glp.stream_convention", tString, "concat"}},
		"a clamp or biases at hc": {{"glp.layer_biases", tString, "2:0.5"}}, "": {{"glp.stream_convention", tString, "mean"}},
	} {
		keys, tensors := good()
		keys[4].v, keys[9].v, keys[1].v = uint32(4), fold, "deepseek_v41"
		for _, m := range more {
			if i := slices.IndexFunc(keys, func(k kv) bool { return k.key == m.key }); i >= 0 {
				keys[i] = m
			} else {
				keys = append(keys, m)
			}
		}
		if _, err := Parse(file(3, keys, tensors)); says == "" && err != nil || says != "" && (err == nil || !strings.Contains(err.Error(), says)) {
			t.Errorf("%v: %v, want %q", more, err, says)
		}
	}
	if at := words(f.Plan(1, 1), 20, 1)[0] & 0x300; at != 0x300 {
		t.Errorf("the plan's place is %#x: an engine with one stream has to refuse it", at)
	}
}

// A model whose layers add to four copies of the stream: the file says how it takes them, and the plan has it for the stream after a layer alone.
func TestCopies(t *testing.T) {
	m, one := &Model{Arch: "qwen4exp", Width: 64, Layers: 36}, &Model{Arch: "qwen3", Width: 64, Layers: 36}
	for _, c := range []struct {
		version        uint32
		streams, place string
		want           uint32
		says           string
	}{
		{1, "", places[0], 0x800, ""}, {3, "", places[0], 0x800, ""}, {4, "mean", places[0], 0x800, ""}, {4, "per_stream", places[0], 0x400, ""}, {4, "single", places[0], 0xC00, ""},
		{4, "concat", places[0], 0, "a direction over all of them"}, {4, "", places[0], 0, "doesn't say how it takes them"},
		{4, "", places[1], 0x100, ""}, {1, "", places[2], 0x200, ""}, {4, "per_stream", places[2], 0x200, ""}, {3, "", fold, 0, "several copies of the residual stream later"},
	} {
		keys, tensors := good()
		keys[4].v, keys[9].v, keys[1].v = c.version, c.place, "qwen4exp"
		if c.streams != "" {
			keys = append(keys, kv{"glp.stream_convention", tString, c.streams})
		}
		f, err := Parse(file(3, keys, tensors))
		if err != nil {
			t.Fatal(err)
		}
		if err := f.For(m, CPU); c.says != "" {
			if err == nil || !strings.Contains(err.Error(), c.says) {
				t.Errorf("%+v: %v", c, err)
			}
			continue
		} else if err != nil {
			t.Errorf("%+v: %v", c, err)
		}
		if got := words(f.Plan(1, 1), 20, 1)[0] & 0xF00; got != c.want {
			t.Errorf("%+v: the plan has %#x", c, got)
		}
		f.Hint = "qwen3"
		if err := f.For(one, CPU); err != nil {
			t.Errorf("%+v: a model with one stream: %v", c, err)
		} else if got := words(f.Plan(1, 1), 20, 1)[0] & 0xC00; got != 0 {
			t.Errorf("%+v: the plan for one stream has %#x", c, got)
		}
	}
}

func TestFor(t *testing.T) {
	is := func(hint, base string) *File {
		keys, tensors := good()
		keys[1].v, keys[12].v = hint, base
		f, err := Parse(file(3, keys, tensors))
		if err != nil {
			t.Fatal(err)
		}
		return f
	}
	m := Model{Arch: "qwen3", Name: "Qwen3 1.7B Instruct", Width: 64, Layers: 12}
	for _, hint := range []string{"qwen3", "Qwen3", "qwen-3"} {
		if err := is(hint, "").For(&m, CPU); err != nil {
			t.Errorf("hint %q: %v", hint, err)
		}
	}
	for base, warns := range map[string]int{"Qwen/Qwen3-1.7B-Instruct": 0, "Qwen/Qwen3-1.7B-Instruct-GGUF": 0, "Qwen/Qwen3-1.7B": 0, "Qwen/Qwen3-4B": 1, "someone/else": 1, "": 0} {
		f := is("qwen3", base)
		if err := f.For(&m, CPU); err != nil || len(f.Warnings) != warns {
			t.Errorf("made for %q: %v, warnings %q, want %d", base, err, f.Warnings, warns)
		}
	}
	for what, c := range map[string]struct {
		hint, says string
		m          Model
	}{
		"another kind":     {"llama", `the file is for "llama" models`, m},
		"a model we don't": {"qwen3", "this engine doesn't steer that kind yet", Model{Arch: "mamba", Width: 64, Layers: 12}},
		"another width":    {"qwen3", "width 64, and this model's is 96", Model{Arch: "qwen3", Width: 96, Layers: 12}},
		"too few layers":   {"qwen3", "direction for layer 11, and this model has the layers 0 to 10", Model{Arch: "qwen3", Width: 64, Layers: 11}},
	} {
		if err := is(c.hint, "").For(&c.m, CPU); err == nil || !strings.Contains(err.Error(), c.says) {
			t.Errorf("%s: %v, want %q", what, err, c.says)
		}
	}
}

// head is a model file's beginning, with a list of tokens between the two numbers.
func head() []byte {
	le := binary.LittleEndian
	tokens := le.AppendUint64(le.AppendUint32(nil, tString), 3)
	for range 3 {
		tokens = append(le.AppendUint64(tokens, 2), "ab"...)
	}
	b := file(3, []kv{{"general.architecture", tString, "qwen3"}, {"general.name", tString, "A model"}, {"general.tags", tArray, le.AppendUint64(le.AppendUint32(nil, tU32), 0)},
		{"qwen3.block_count", tU32, uint32(28)}, {"tokenizer.ggml.tokens", tArray, tokens}, {"qwen3.embedding_length", tU32, uint32(1024)}}, nil)
	return b
}

func TestReadModel(t *testing.T) {
	m, err := readModel(bytes.NewReader(head()), int64(len(head())))
	if err != nil || *m != (Model{"qwen3", "A model", 1024, 28, 1}) {
		t.Errorf("read as %+v, %v", m, err)
	}
	for n := range len(bytes.TrimRight(head(), "\x00")) {
		if m, err := readModel(bytes.NewReader(head()[:n]), int64(len(head()[:n]))); err == nil {
			t.Fatalf("read as %+v from its first %d bytes", m, n)
		}
	}
	mtp := file(3, []kv{{"general.architecture", tString, "qwen35"}, {"qwen35.block_count", tU32, uint32(5)}, {"qwen35.embedding_length", tU32, uint32(64)},
		{"qwen35.nextn_predict_layers", tU32, uint32(1)}, {"tokenizer.ggml.model", tString, "gpt2"}}, nil)
	if m, err := readModel(bytes.NewReader(mtp), int64(len(mtp))); err != nil || m.Layers != 4 {
		t.Errorf("a model with a layer that only guesses ahead: %+v, %v", m, err)
	}
	last := file(3, []kv{{"tokenizer.ggml.model", tString, "gpt2"}, {"granite.block_count", tU32, uint32(5)}, {"granite.embedding_length", tU32, uint32(64)},
		{"tokenizer.ggml.pre", tString, "x"}, {"granite.residual_scale", tF32, float32(0.5)}, {"granite.nextn_predict_layers", tU32, uint32(1)}, {"general.architecture", tString, "granite"}}, nil)
	if m, err := readModel(bytes.NewReader(last), int64(len(last))); err != nil || *m != (Model{"granite", "", 64, 4, 0.5}) {
		t.Errorf("a file with its keys in another order: %+v, %v", m, err)
	}
	granite := func(scale float32) []byte {
		return file(3, []kv{{"general.architecture", tString, "granite"}, {"granite.block_count", tU32, uint32(4)}, {"granite.embedding_length", tU32, uint32(64)},
			{"granite.residual_scale", tF32, scale}, {"tokenizer.ggml.model", tString, "gpt2"}}, nil)
	}
	if m, err := readModel(bytes.NewReader(granite(0.25)), int64(len(granite(0.25)))); err != nil || m.Residual != 0.25 {
		t.Errorf("Granite's residual scale: %+v, %v", m, err)
	}
	for _, v := range []float32{0, -1, float32(math.NaN()), float32(math.Inf(1))} {
		if m, err := readModel(bytes.NewReader(granite(v)), int64(len(granite(v)))); err == nil {
			t.Errorf("residual scale %v: read as %+v", v, m)
		}
	}
}

func FuzzReadModel(f *testing.F) {
	f.Add(head())
	f.Fuzz(func(t *testing.T, b []byte) {
		if m, err := readModel(bytes.NewReader(b), int64(len(b))); err == nil && (m.Width <= 0 || m.Layers <= 0 || m.Arch == "") {
			t.Errorf("read as %+v", m)
		}
	})
}

// A control vector with its mode and nothing else of the format in it: it is added after the layer, at strength 1.
func TestAdd(t *testing.T) {
	v := make([]float32, 32)
	v[7] = 12
	f, err := Parse(file(3, []kv{{"general.architecture", tString, "controlvector"}, {"controlvector.model_hint", tString, "qwen3"}, {"controlvector.layer_count", tI32, uint32(1)}, {"glp.mode", tString, "add"}},
		[]tensor{{"direction.3", []uint64{32}, 0, 0, v}}))
	if err != nil {
		t.Fatal(err)
	}
	if p := f.Plan(f.Alpha, 1); !f.Add || !slices.Equal(words(p, 8, 4), []uint32{1, 32, 1, 4}) || !slices.Equal(words(p, 64, 4), []uint32{3, 1, f32(1), 0}) || len(p) != 128+128 {
		t.Errorf("the plan: % x", p)
	}
}

func TestPlaces(t *testing.T) {
	for i, place := range []string{"residual_stream_post_layer", "ffn_out_pre_residual", "attn_out_pre_residual"} {
		keys, tensors := good()
		keys[9].v = place
		f, err := Parse(file(3, append(keys, kv{"glp.derived_at", tString, "ffn_out_pre_residual"}), tensors))
		if err != nil {
			t.Fatal(err)
		}
		if at := words(f.Plan(1, 1), 20, 1)[0]; at != uint32(i)<<8 || (len(f.Warnings) == 0) != (i == 1) {
			t.Errorf("%s: flags %#x, warnings %q", place, at, f.Warnings)
		}
	}
}

func TestWarnings(t *testing.T) {
	keys, tensors := whole()
	tensors[4].value[41] = 4
	keys = slices.DeleteFunc(keys, func(k kv) bool {
		return k.key == "glp.orientation_margin" || k.key == "controlvector.model_hint" || strings.HasSuffix(k.key, "sha256")
	})
	f, err := Parse(file(3, keys, tensors))
	if err != nil || len(f.Warnings) != 3 {
		t.Errorf("%v, %q: want one for the model, the probe and the margins", err, f)
	}
}

// Each part of what is measured changes the measurement, and nothing else is in it.
func TestDigest(t *testing.T) {
	a, c := strings.Repeat("a", 64), strings.Repeat("c", 64)
	i := Info{a, c, "1", "3,4"}
	want := sha256.Sum256([]byte("TIE steering v1\nfile \"" + a + "\"\ncontent \"" + c + "\"\nalpha \"1\"\nlayers \"3,4\"\n"))
	if !bytes.Equal(i.Digest(), want[:]) {
		t.Error("the statement has changed: every measurement made so far says something else now")
	}
	for _, o := range []Info{{c, c, "1", "3,4"}, {a, a, "1", "3,4"}, {a, c, "2", "3,4"}, {a, c, "1", "3"}, {a, c, "1\"\nlayers \"3", "4"}} {
		if bytes.Equal(o.Digest(), i.Digest()) {
			t.Errorf("%v has the same digest", o)
		}
	}
	if s := AlphaText(float32(math.Copysign(0, -1))); s != "0" {
		t.Errorf("alpha -0 is written %s", s)
	}
}

func TestRefused(t *testing.T) {
	set := func(key string, typ uint32, v any) func([]kv, []tensor) ([]kv, []tensor) {
		return func(k []kv, ts []tensor) ([]kv, []tensor) {
			for i := range k {
				if k[i].key == key {
					k[i].typ, k[i].v = typ, v
					return k, ts
				}
			}
			return append(k, kv{key, typ, v}), ts
		}
	}
	without := func(key string) func([]kv, []tensor) ([]kv, []tensor) {
		return func(k []kv, ts []tensor) ([]kv, []tensor) {
			for i := range k {
				if k[i].key == key {
					return append(k[:i], k[i+1:]...), ts
				}
			}
			panic(key)
		}
	}
	vec := func(change func(ts []tensor) []tensor) func([]kv, []tensor) ([]kv, []tensor) {
		return func(k []kv, ts []tensor) ([]kv, []tensor) {
			k, _ = without("glp.content_sha256")(k, ts)
			k, _ = without("glp.layer_ids_zero_based")(k, ts)
			ts = change(ts)
			return set("controlvector.layer_count", tU32, uint32(len(ts)))(k, ts)
		}
	}
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	try := func(what, says string, base func() ([]kv, []tensor), change func([]kv, []tensor) ([]kv, []tensor)) {
		keys, tensors := change(base())
		_, err := Parse(file(3, keys, tensors))
		if err == nil || !strings.Contains(err.Error(), says) || strings.Contains(err.Error(), "\n") {
			t.Errorf("%s: %v, want a line with %q", what, err, says)
		}
	}
	type change = func([]kv, []tensor) ([]kv, []tensor)
	both := func(cs ...change) change {
		return func(k []kv, ts []tensor) ([]kv, []tensor) {
			for _, c := range cs {
				k, ts = c(k, ts)
			}
			return k, ts
		}
	}
	for _, c := range []struct {
		what, says string
		change     change
	}{
		{"a model's file", "general.architecture", set("general.architecture", tString, "qwen3")},
		{"a hint that is no text", "controlvector.model_hint is no text", set("controlvector.model_hint", tU32, uint32(3))},
		{"another number of layers", "layer_count is 28", set("controlvector.layer_count", tU32, uint32(28))},
		{"a mode nobody knows", `glp.mode is "multiply"`, set("glp.mode", tString, "multiply")},
		{"an empty mode", `glp.mode is ""`, set("glp.mode", tString, "")},
		{"no mode", "glp.mode is missing, so this is no valid GLP file", without("glp.mode")},
		{"a threshold in version 3", "glp.layer_taus needs glp.spec_version 4", both(set("glp.spec_version", tU32, uint32(3)), set("glp.layer_taus", tString, "2:1"))},
		{"mode as a number", "glp.mode is no text", set("glp.mode", tU32, uint32(1))},
		{"version 5", "glp.spec_version is 5", set("glp.spec_version", tU32, uint32(5))},
		{"version 0", "glp.spec_version is 0", set("glp.spec_version", tU32, uint32(0))},
		{"version 1.5", "no whole number", set("glp.spec_version", tF32, float32(1.5))},
		{"version one", "glp.spec_version is no number", set("glp.spec_version", tString, "one")},
		{"no place", "glp.hook_point is missing", without("glp.hook_point")},
		{"a place nobody knows", `glp.hook_point is "resid_mid"`, set("glp.hook_point", tString, "resid_mid")},
		{"several streams in version 1", "needs glp.spec_version 3", set("glp.hook_point", tString, "hc_fold_pre_engram")},
		{"two directions a layer declared", "glp.rank 2 every layer has the directions 0 to 1", set("glp.rank", tU32, uint32(2))},
		{"rank 0", "glp.rank is 0", set("glp.rank", tU32, uint32(0))},
		{"rank 33", "glp.rank is 33", set("glp.rank", tU32, uint32(33))},
		{"scales in version 1", "glp.layer_scales needs glp.spec_version 2", set("glp.layer_scales", tString, "2:0.5")},
		{"a clamp in version 1", "glp.clamp needs glp.spec_version 4", set("glp.clamp", tString, "relu")},
		{"a convention in version 1", "glp.stream_convention needs glp.spec_version 4", set("glp.stream_convention", tString, "mean")},
		{"a threshold in version 1", "glp.clamp_tau needs glp.spec_version 4", set("glp.clamp_tau", tF32, float32(0))},
		{"a threshold without a clamp", "go with glp.clamp", both(set("glp.spec_version", tU32, uint32(4)), set("glp.clamp_tau", tF32, float32(0)))},
		{"layers' thresholds without a clamp", "go with glp.clamp", both(set("glp.spec_version", tU32, uint32(4)), set("glp.clamp", tString, "none"), set("glp.layer_taus", tString, "2:1"))},
		{"a key nobody knows", `"glp.anything" is unknown`, set("glp.anything", tU32, uint32(1))},
		{"a key of nobody", `"tokenizer.ggml.model" is unknown`, set("tokenizer.ggml.model", tString, "gpt2")},
		{"a list", "plain numbers and texts", set("glp.layer_scales", tArray, []byte{4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})},
		{"a list that is longer than the file", "ends in the middle of its header", set("general.tags", tArray, []byte{4, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 127})},
		{"a list of lists", "a list of lists", set("general.tags", tArray, []byte{9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})},
		{"alpha NaN", "alpha NaN", set("glp.alpha_default", tF32, nan)},
		{"alpha infinite", "alpha +Inf", set("glp.alpha_default", tF32, inf)},
		{"alpha 101", "alpha 101", set("glp.alpha_default", tF32, float32(101))},
		{"alignment 0", "general.alignment is not a power of two", set("general.alignment", tU32, uint32(0))},
		{"alignment 12", "general.alignment is not a power of two", set("general.alignment", tU32, uint32(12))},
		{"alignment 1 GB", "its data lies outside the file", set("general.alignment", tU32, uint32(1<<30))},
		{"alignment as a text", "general.alignment is not a power of two", set("general.alignment", tString, "32")},
		{"another list of layers", "glp.layer_ids_zero_based", set("glp.layer_ids_zero_based", tString, "2,12")},
		{"another content hash", "has been changed", set("glp.content_sha256", tString, strings.Repeat("0", 64))},
		{"a hash of probes without one", "no probe is", both(set("glp.spec_version", tU32, uint32(4)), set("glp.probe_sha256", tString, strings.Repeat("0", 64)))},
		{"a key twice", "is there twice", func(k []kv, ts []tensor) ([]kv, []tensor) { return append(k, k[4]), ts }},
		{"no directions", "0 directions", func(k []kv, ts []tensor) ([]kv, []tensor) { return k, nil }},
		{"layer 0 of an FFN", "direction.0 is there only", both(set("glp.hook_point", tString, "ffn_out_pre_residual"), vec(func(ts []tensor) []tensor { ts[0].name = "direction.0"; return ts }))},
		{"layer 255", "layers 0 to", vec(func(ts []tensor) []tensor { ts[0].name = "direction.255"; return ts })},
		{"layer 02", "a steering file has direction.N", vec(func(ts []tensor) []tensor { ts[0].name = "direction.02"; return ts })},
		{"layer -1", "layers 0 to", vec(func(ts []tensor) []tensor { ts[0].name = "direction.-1"; return ts })},
		{"direction 2.0", "a steering file has direction.N", vec(func(ts []tensor) []tensor { ts[0].name = "direction.2.0"; return ts })},
		{"a layer's 33rd direction", "at most 32", vec(func(ts []tensor) []tensor { ts[0].name = "direction.2.32"; return ts })},
		{"another tensor", "a steering file has direction.N", vec(func(ts []tensor) []tensor { ts[0].name = "token_embd.weight"; return ts })},
		{"a second direction of a layer", "glp.rank 1 every layer", vec(func(ts []tensor) []tensor { ts[1].name = "direction.2.1"; return ts })},
		{"a probe in version 1", "probes need glp.spec_version 4", both(vec(func(ts []tensor) []tensor { ts[1].name = "probe.2"; return ts }), without("controlvector.layer_count"))},
		{"a layer twice", "is there twice", vec(func(ts []tensor) []tensor { ts[1].name = "direction.2"; return ts })},
		{"two widths", "the tensor before it", vec(func(ts []tensor) []tensor { ts[1].dims[0], ts[1].value = 96, unit(96, 1); return ts })},
		{"an odd width", "multiple of 32", vec(func(ts []tensor) []tensor { ts[0].dims[0] = 63; return ts })},
		{"a width past all", "larger than any file", vec(func(ts []tensor) []tensor { ts[0].dims[0] = 1 << 62; return ts })},
		{"width 0", "a dimension of 0", vec(func(ts []tensor) []tensor { ts[0].dims[0] = 0; return ts })},
		{"a matrix", "2 dimensions", vec(func(ts []tensor) []tensor { ts[0].dims = []uint64{64, 1}; return ts })},
		{"half precision", "type 1", vec(func(ts []tensor) []tensor { ts[0].typ = 1; return ts })},
		{"two in one place", "lies over that of another tensor", vec(func(ts []tensor) []tensor { ts[1].at = 0; return ts })},
		{"one past the end", "lies outside the file", vec(func(ts []tensor) []tensor { ts[1].at = 1 << 63; return ts })},
		{"too long a direction", "has length 1.0", vec(func(ts []tensor) []tensor { ts[1].value[9] = 0.61; return ts })},
		{"a direction of zeros", "has length 0", vec(func(ts []tensor) []tensor { ts[1].value = make([]float32, 64); return ts })},
		{"a NaN", "no finite number", vec(func(ts []tensor) []tensor { ts[1].value[5] = nan; return ts })},
		{"an infinity", "no finite number", vec(func(ts []tensor) []tensor { ts[1].value[5] = inf; return ts })},
		{"zeros to add", "has length 0", both(set("glp.mode", tString, "add"), vec(func(ts []tensor) []tensor { ts[1].value = make([]float32, 64); return ts }))},
	} {
		try(c.what, c.says, good, c.change)
	}
	// version 4: the hashes away, so that each case is refused for itself
	bare := both(without("glp.content_sha256"), without("glp.probe_sha256"))
	for _, c := range []struct {
		what, says string
		change     change
	}{
		{"another hash of the probes", "glp.probe_sha256 is", set("glp.probe_sha256", tString, strings.Repeat("0", 64))},
		{"a changed probe", "glp.content_sha256 is", both(without("glp.probe_sha256"), func(k []kv, ts []tensor) ([]kv, []tensor) { ts[4].value[41] = 1.5; return k, ts })},
		{"probes in version 3", "needs glp.spec_version 4", set("glp.spec_version", tU32, uint32(3))},
		{"rank 2 in version 1", "needs glp.spec_version", set("glp.spec_version", tU32, uint32(1))},
		{"not orthonormal by its own word", "glp.orthonormal is not true", set("glp.orthonormal", tBool, false)},
		{"nothing said of orthonormal", "glp.orthonormal is not true", without("glp.orthonormal")},
		{"two directions that aren't at right angles", "not at right angles", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[1].value = ts[0].value; return k, ts })},
		{"a gap", "every layer has the directions 0 to 1", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) {
			ts[1].name, ts[5].name = "direction.0.2", "probe.0.2"
			return k, ts
		})},
		{"a layer with one of two", "every layer has the directions 0 to 1", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) {
			ts[3].name, ts[7].name = "direction.7", "probe.7"
			return k, ts
		})},
		{"a probe too few", "one for each, or none", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { return k, ts[:7] })},
		{"a probe for another layer", "one for each, or none", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[7].name = "probe.6"; return k, ts })},
		{"a probe with another gain", "probe.5 times direction.5 is 1.01", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[6].value[2] = 1.01; return k, ts })},
		{"a probe that reads another direction", "probe.5 times direction.5.1 is", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[6].value[3] = 0.01; return k, ts })},
		{"a probe of zeros", "probe.5 has length 0", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[6].value = make([]float32, 64); return k, ts })},
		{"a huge probe", "probe.5 has length 2e+06", both(bare, func(k []kv, ts []tensor) ([]kv, []tensor) { ts[6].value[60] = 2e6; return k, ts })},
		{"a clamp nobody knows", `glp.clamp is "gelu"`, set("glp.clamp", tString, "gelu")},
		{"a convention nobody knows", `glp.stream_convention is "first"`, set("glp.stream_convention", tString, "first")},
		{"a margin of 0", "points the wrong way", set("glp.orientation_margin", tString, "0.0:3,0.1:0")},
		{"half a layer's margins", "not all 2", set("glp.orientation_margin", tString, "0.0:3")},
		{"half a layer's biases", "not all 2", set("glp.layer_biases", tString, "5.1:1")},
		{"a bias for a layer", "it is L.j:number", set("glp.layer_biases", tString, "5:1")},
		{"a bias for another layer", "names nothing", set("glp.layer_biases", tString, "6.0:1,6.1:1")},
		{"a bias of three numbers", "names nothing", set("glp.layer_biases", tString, "5.1.0:1")},
		{"a bias twice", "twice", set("glp.layer_biases", tString, "5.0:1,5.1:1,5.0:2")},
		{"a bias without a number", "no number", set("glp.layer_biases", tString, "5.0:1,5.1")},
		{"a bias NaN", "not between", set("glp.layer_biases", tString, "5.0:1,5.1:nan")},
		{"a bias in hex", "no number", set("glp.layer_biases", tString, "5.0:1,5.1:0x1p2")},
		{"no biases", "names nothing", set("glp.layer_biases", tString, "")},
		{"a threshold under 0", "under 0", set("glp.clamp_tau", tF32, float32(-1))},
		{"a threshold NaN", "glp.clamp_tau is NaN", set("glp.clamp_tau", tF32, nan)},
		{"a threshold infinite", "glp.clamp_tau is +Inf", set("glp.clamp_tau", tF32, inf)},
		{"a layer's threshold under 0", "under 0", set("glp.layer_taus", tString, "5:-0.5")},
		{"a direction's threshold", "names nothing", set("glp.layer_taus", tString, "5.1:0.5")},
		{"a threshold of another layer", "names nothing", set("glp.layer_taus", tString, "4:0.5")},
		{"both kinds of threshold", "are both there", both(set("glp.clamp_tau", tF32, float32(0.5)), set("glp.layer_taus", tString, "5:0.5"))},
		{"a threshold twice", "twice", set("glp.layer_taus", tString, "5:0.5,5:0.5")},
		{"a scale too few", "1 numbers for 2 directions", set("glp.dir_scales", tString, "1")},
		{"a scale infinite", "not between", set("glp.dir_scales", tString, "1,inf")},
		{"a scale of another layer", "names nothing", set("glp.layer_scales", tString, "4:1")},
		{"a scale of a direction", "names nothing", set("glp.layer_scales", tString, "5.1:1")},
		{"scales that make too much", "scales make 200 for direction.5", set("glp.layer_scales", tString, "5:100")},
		{"several to add", `glp.mode "project" alone`, set("glp.mode", tString, "add")},
		{"probes to add", `glp.mode "project" alone`, both(bare, set("glp.mode", tString, "add"), set("glp.rank", tU32, uint32(1)), without("glp.dir_scales"), without("glp.layer_scales"),
			without("glp.layer_biases"), without("glp.orientation_margin"), without("glp.clamp"), without("controlvector.layer_count"),
			func(k []kv, ts []tensor) ([]kv, []tensor) {
				ts[1], ts[1].name, ts[1].at = ts[4], "probe.0", 256
				return k, ts[:2]
			})},
	} {
		try(c.what, c.says, whole, c.change)
	}
	add := both(set("glp.mode", tString, "add"), set("glp.spec_version", tU32, uint32(4)))
	try("biases to add", `glp.mode "project" alone`, good, both(add, set("glp.layer_biases", tString, "2:1")))
	try("a clamp to add", `glp.mode "project" alone`, good, both(add, set("glp.clamp", tString, "relu")))
}

// Cut off anywhere, longer, of another version, or with any byte of its directions changed: refused.
func TestWhole(t *testing.T) {
	keys, tensors := good()
	b := file(3, keys, tensors)
	for n := range b {
		if _, err := Parse(b[:n]); err == nil {
			t.Fatalf("taken with its first %d bytes of %d", n, len(b))
		}
	}
	for what, c := range map[string][]byte{"one byte more": append(bytes.Clone(b), 0), "version 2": file(2, keys, tensors), "no GGUF": append([]byte("GGUX"), b[4:]...)} {
		if _, err := Parse(c); err == nil {
			t.Errorf("taken: %s", what)
		}
	}
	for n := len(b) - 512; n < len(b); n++ {
		c := bytes.Clone(b)
		c[n] ^= 1
		if _, err := Parse(c); err == nil {
			t.Fatalf("taken with byte %d changed", n)
		}
	}
}

// What a file says is quoted in an error, and no more than a line of it.
func TestShort(t *testing.T) {
	long := strings.Repeat("\x1b9", maxString/2)
	for _, key := range []string{"glp.mode", "glp.clamp", "glp.layer_scales", "glp.rank", "glp.content_sha256", "glp.dir_scales", long} {
		keys, tensors := whole()
		keys = append(slices.DeleteFunc(keys, func(k kv) bool { return k.key == key }), kv{key, tString, long})
		if _, err := Parse(file(3, keys, tensors)); err == nil || len(err.Error()) > 1000 || strings.ContainsAny(err.Error(), "\x1b\n") {
			t.Errorf("%.20q: %.200v", key, err)
		}
	}
}

func FuzzParse(f *testing.F) {
	keys, tensors := good()
	b := file(3, keys, tensors)
	f.Add(b)
	f.Add(b[:200])
	keys, tensors = whole()
	f.Add(file(3, keys, tensors))
	for _, name := range []string{"v1", "v2-rank2-scales", "v3-fold"} {
		b, err := os.ReadFile("../../../tests/steer/weightless/" + name + ".gguf")
		if err != nil {
			f.Fatal(err)
		}
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		s, err := Parse(b)
		if err != nil {
			if len(err.Error()) > 2000 || strings.ContainsAny(err.Error(), "\x1b\n\r") {
				t.Errorf("not one plain line: %.300q", err)
			}
			return
		}
		p := s.Plan(s.Alpha, 1)
		rows := int(words(p, 16, 1)[0])
		vectors := rows * (1 + int(p[20]>>1&1))
		if len(s.Layers) == 0 || rows > len(s.Layers)*s.Rank || len(p) != (64+32*rows+63)&^63+vectors*s.Width*4 {
			t.Errorf("a plan of %d bytes for %d directions of %d", len(p), rows, s.Width)
		}
	})
}
