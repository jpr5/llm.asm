package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// steerFile writes a small steering file: one direction, for layer 1.
func steerFile(t *testing.T, alpha bool) string {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), 1), 0)
	str := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	keys := [][2]string{{"controlvector.model_hint", "qwen3"}, {"glp.spec_version", "1"}, {"glp.mode", "project"}, {"glp.hook_point", "residual_stream_post_layer"}}
	if alpha {
		keys = append(keys, [2]string{"glp.alpha_default", "1.5"})
	}
	le.PutUint64(b[16:], uint64(len(keys)))
	for _, k := range keys {
		str(k[0])
		b = le.AppendUint32(b, 8)
		str(k[1])
	}
	str("direction.1")
	b = le.AppendUint64(le.AppendUint32(le.AppendUint64(le.AppendUint32(b, 1), 32), 0), 0)
	b = append(b, make([]byte, -len(b)&31)...)
	b = append(le.AppendUint32(b, math.Float32bits(1)), make([]byte, 31*4)...)
	f := filepath.Join(t.TempDir(), "s.gguf")
	if err := os.WriteFile(f, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return f
}

// modelHead is the head of a model's GGUF file.
func modelHead(arch string, width, layers uint32) []byte {
	le := binary.LittleEndian
	b := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), 0), 3)
	str := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	str("general.architecture")
	b = le.AppendUint32(b, 8)
	str(arch)
	str(arch + ".block_count")
	b = le.AppendUint32(le.AppendUint32(b, 4), layers)
	str(arch + ".embedding_length")
	return le.AppendUint32(le.AppendUint32(b, 4), width)
}

// A server that can't apply its steering, or couldn't say that it does, doesn't start.
func TestSteerRefused(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	good := steerFile(t, true)
	changed := filepath.Join(t.TempDir(), "changed.gguf")
	b, _ := os.ReadFile(good)
	b[len(b)-1] = 0x7f
	os.WriteFile(changed, b[:len(b)-1], 0o644)
	llama := filepath.Join(t.TempDir(), "llama.gguf")
	os.WriteFile(llama, modelHead("llama", 32, 4), 0o644)
	fits := filepath.Join(t.TempDir(), "fits.gguf")
	os.WriteFile(fits, modelHead("qwen3", 32, 2), 0o644)
	small := filepath.Join(t.TempDir(), "small.gguf")
	os.WriteFile(small, modelHead("qwen3", 32, 1), 0o644)
	wide := filepath.Join(t.TempDir(), "wide.gguf")
	os.WriteFile(wide, modelHead("qwen3", 64, 4), 0o644)
	cut := filepath.Join(t.TempDir(), "cut.gguf")
	os.WriteFile(cut, modelHead("qwen3", 32, 4)[:60], 0o644)
	for _, c := range []struct {
		what, says string
		cfg        Config
	}{
		{"alpha alone", "without TIE_STEER", Config{SteerAlpha: "1"}},
		{"behind the server's back", "ENGINE_ARGS", Config{EngineArgs: "--exact --steer /x"}},
		{"behind the server's back, in one word", "ENGINE_ARGS", Config{SteerPath: good, EngineArgs: "--steer=/x"}},
		{"with a draft model", "DRAFT_MODEL_PATH", Config{SteerPath: good, DraftModel: "d"}},
		{"with a Kev head", "KEV_HEAD", Config{SteerPath: good, KevHead: "k"}},
		{"another kind of model", `this model is "llama"`, Config{SteerPath: good, ModelPath: llama}},
		{"a model of another width", "models of width 32, and this model's is 64", Config{SteerPath: good, ModelPath: wide}},
		{"a model without that layer", "a direction for layer 1, and this model has the layers 0 to 0", Config{SteerPath: good, ModelPath: small}},
		{"a model file that is cut off", "header can't be read", Config{SteerPath: good, ModelPath: cut}},
		{"no model file", "no such file", Config{SteerPath: good, ModelPath: small + "x"}},
		{"no such file", "no such file", Config{SteerPath: good + "x"}},
		{"a folder", "no regular file", Config{SteerPath: filepath.Dir(good)}},
		{"a file cut off", "cut off", Config{SteerPath: changed}},
		{"a strength that is no number", "is no number", Config{SteerPath: good, SteerAlpha: "strong", ModelPath: fits}},
		{"too strong", "not between", Config{SteerPath: good, SteerAlpha: "1000", ModelPath: fits}},
		{"NaN", "not between", Config{SteerPath: good, SteerAlpha: "NaN", ModelPath: fits}},
	} {
		if !steerBuilt && c.cfg.SteerPath != "" && c.cfg.EngineArgs == "" {
			c.says = "GPU engines have no steering"
		}
		err := checkSteer(&c.cfg, quiet)
		if err == nil || !strings.Contains(err.Error(), c.says) || c.cfg.steering != nil {
			t.Errorf("%s: %v, want %q", c.what, err, c.says)
		}
	}
	var none Config
	if err := checkSteer(&none, quiet); err != nil || none.steerPlan() != nil || none.steerInfo() != nil {
		t.Errorf("without steering: %v", err)
	}
}

// A steered server says so to whoever asks for its models, and in every receipt; the engine is told where its plan is.
func TestSteerSaid(t *testing.T) {
	if !steerBuilt {
		t.Skip("a GPU container's server steers nothing")
	}
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	ask := func(file, alpha string) (models, receipt map[string]any, argv []string) {
		model := filepath.Join(t.TempDir(), "m.gguf")
		os.WriteFile(model, []byte("a model"), 0o644)
		cfg, _, err := parseConfig([]string{"-model", model, "-model-name", "m", "-engine-args", "--kv f16", "-steer", file, "-steer-alpha", alpha}, io.Discard)
		if err != nil {
			t.Fatal(err)
		}
		if err := checkSteer(&cfg, quiet); err != nil {
			t.Fatal(err)
		}
		cfg.PromptMode = "exact"
		eng := newFake("a", "b")
		eng.prompt = []uint32{7}
		s := NewServer(cfg, eng, quiet)
		s.build = []byte(`{"engine":{"version":"1.2.3","revision":"abc"}}`)
		ts := httptest.NewServer(s.Handler())
		defer ts.Close()
		r, err := http.Get(ts.URL + "/v1/models")
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		var m struct{ Data []map[string]any }
		if err := json.NewDecoder(r.Body).Decode(&m); err != nil {
			t.Fatal(err)
		}
		_, body := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"x"}],"max_tokens":2,"receipt":true}`)
		var a struct{ Receipt map[string]any }
		if err := json.Unmarshal([]byte(body), &a); err != nil || a.Receipt == nil {
			t.Fatalf("no receipt: %v: %s", err, body)
		}
		return m.Data[0], a.Receipt, engineArgvThreads(cfg, 1)
	}
	file := steerFile(t, true)
	silent := steerFile(t, false) // it names no strength: 1
	for _, c := range [][3]string{{file, "", "1.5"}, {file, "2.50", "2.5"}, {file, "-0", "0"}, {silent, "", "1"}} {
		alpha, want := c[1], c[2]
		models, receipt, argv := ask(c[0], alpha)
		b, _ := os.ReadFile(c[0])
		for where, in := range map[string]map[string]any{"/v1/models": models, "the receipt": receipt} {
			i, _ := in["steering"].(map[string]any)
			n, _ := json.Marshal(i["alpha"])
			if i["sha256"] != sha(b) || i["content_sha256"] != sha(b[len(b)-128:]) || string(n) != want || i["layers"] != "1" {
				t.Errorf("alpha %q: %s has steering %v", alpha, where, i)
			}
		}
		if s := strings.Join(argv, " "); !strings.Contains(s, "--steer "+planPath) {
			t.Errorf("the engine is started as %s", s)
		}
	}
	models, receipt, argv := ask("", "")
	if models["steering"] != nil || receipt["steering"] != nil || strings.Contains(strings.Join(argv, " "), "--steer") {
		t.Errorf("without steering: %v, %v, %v", models, receipt, argv)
	}
}
