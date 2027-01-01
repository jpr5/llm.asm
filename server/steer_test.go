//go:build !nosteer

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

	"llm-asm/server/internal/steer"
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
		{"no file", "TIE_STEER (-steer) names one, or TIE_STEER_DIR (-steer-dir) a folder", Config{}},
		{"alpha alone", "without TIE_STEER", Config{SteerAlpha: "1"}},
		{"behind the server's back", "TIE_ENGINE_ARGS", Config{EngineArgs: "--exact --steer /x"}},
		{"behind the server's back, in one word", "TIE_ENGINE_ARGS", Config{SteerPath: good, EngineArgs: "--steer=/x"}},
		{"with a Kev head", "TIE_KEV_HEAD", Config{SteerPath: good, KevHead: "k"}},
		{"another kind of model", `this model is "llama"`, Config{SteerPath: good, ModelPath: llama}},
		{"a model of another width", "models of width 32, and this model's is 64", Config{SteerPath: good, ModelPath: wide}},
		{"a model without that layer", "a direction for layer 1, and this model has the layers 0 to 0", Config{SteerPath: good, ModelPath: small}},
		{"a model file that is cut off", "the file ends in the middle of its header", Config{SteerPath: good, ModelPath: cut}},
		{"no model file", "no such file", Config{SteerPath: good, ModelPath: small + "x"}},
		{"no such file", "no such file", Config{SteerPath: good + "x"}},
		{"a folder", "no regular file", Config{SteerPath: filepath.Dir(good)}},
		{"a file cut off", "its data lies outside the file", Config{SteerPath: changed}},
		{"a strength that is no number", "is no number", Config{SteerPath: good, SteerAlpha: "strong", ModelPath: fits}},
		{"too strong", "not between", Config{SteerPath: good, SteerAlpha: "1000", ModelPath: fits}},
		{"NaN", "not between", Config{SteerPath: good, SteerAlpha: "NaN", ModelPath: fits}},
	} {
		c.cfg.Steering = "1"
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

// Steering is off until TIE_STEERING=1: with a setting of it and without the switch the server doesn't start, and says what is missing.
func TestSteerSwitch(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	file := steerFile(t, true)
	model := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(model, modelHead("qwen3", 32, 2), 0o644)
	set := map[string]string{"TIE_STEER": file, "TIE_STEER_DIR": filepath.Dir(file), "TIE_STEER_ALPHA": "1", "TIE_STEER_DEFAULT": "s", "TIE_STEER_MAX": "2"}
	for name, value := range set {
		for _, off := range []string{"", "0"} {
			t.Run(name+"="+off, func(t *testing.T) {
				t.Setenv(name, value)
				t.Setenv("TIE_STEERING", off)
				cfg, _, err := parseConfig([]string{"-model", model}, io.Discard)
				if err == nil {
					err = checkSteer(&cfg, quiet)
				}
				if cfg.steering != nil || cfg.steerOff != (off == "0") {
					t.Error("steered, or not said to be off")
				}
				if off == "0" { // somebody's word: it starts, and its receipts say so
					by, e := (&Server{cfg: cfg}).pickSteering(nil)
					if b, _ := json.Marshal(by.said); err != nil || e != nil || string(b) != `{"steering":"none"}` || by.block != nil {
						t.Errorf("%v %v %s", err, e, b)
					}
				} else if err == nil || !strings.HasPrefix(err.Error(), name+" (") || !strings.Contains(err.Error(), "TIE_STEERING=1 (-steering 1) is missing") {
					t.Errorf("%v", err)
				}
			})
		}
	}
	for on, says := range map[string]string{"1": "", "true": "is neither 1", "2": "is neither 1", " 1": "is neither 1", "on": "is neither 1", "": "is missing"} {
		t.Run("with a file and "+on, func(t *testing.T) {
			t.Setenv("TIE_STEER", file)
			t.Setenv("TIE_STEERING", on)
			cfg, _, err := parseConfig([]string{"-model", model}, io.Discard)
			if err == nil {
				err = checkSteer(&cfg, quiet)
			}
			if (err == nil) != (says == "") || err != nil && !strings.Contains(err.Error(), says) || (cfg.steering != nil) != (says == "") {
				t.Errorf("%v, want %q", err, says)
			}
		})
	}
}

// A steered server says so to whoever asks for its models, and in every receipt; the engine is told where its plan is.
func TestSteerSaid(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	ask := func(steering ...string) (models, receipt map[string]any, argv []string) {
		model := filepath.Join(t.TempDir(), "m.gguf")
		os.WriteFile(model, []byte("a model"), 0o644)
		cfg, _, err := parseConfig(append([]string{"-model", model, "-model-name", "m", "-engine-args", "--kv f16"}, steering...), io.Discard)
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
		models, receipt, argv := ask("-steering", "1", "-steer", c[0], "-steer-alpha", alpha)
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
	models, receipt, argv := ask()
	if models["steering"] != nil || receipt["steering"] != nil || strings.Contains(strings.Join(argv, " "), "--steer") {
		t.Errorf("without steering: %v, %v, %v", models, receipt, argv)
	}
}

func postTo(t *testing.T, url, body string) (int, string) {
	t.Helper()
	r, err := http.Post(url, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	return r.StatusCode, string(b)
}

// A server with files to choose from: what a request picks reaches the engine and the receipt, nobody else's prompt goes on from it, and
// everything else is refused.
func TestSteerChoice(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	dir := t.TempDir()
	b, _ := os.ReadFile(steerFile(t, true)) // 1.5
	os.WriteFile(filepath.Join(dir, "strong.gguf"), b, 0o644)
	c, _ := os.ReadFile(steerFile(t, false)) // 1
	os.WriteFile(filepath.Join(dir, "mild.gguf"), c, 0o644)
	model := filepath.Join(t.TempDir(), "m.gguf")
	os.WriteFile(model, []byte("a model"), 0o644)
	serve := func(more ...string) (*fakeEngine, *httptest.Server, Config) {
		cfg, _, err := parseConfig(append([]string{"-model", model, "-model-name", "m", "-engine-args", "--kv f16"}, more...), io.Discard)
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
		t.Cleanup(ts.Close)
		return eng, ts, cfg
	}
	eng, ts, cfg := serve("-steering", "1", "-steer-dir", dir)
	list := cfg.steering.digest
	chat := func(ts *httptest.Server, steering string) (int, string, map[string]any) {
		body := `{"messages":[{"role":"user","content":"x"}],"max_tokens":2,"receipt":true` + steering + `}`
		code, got := postRaw(t, ts.URL, body)
		var a struct{ Receipt map[string]any }
		json.Unmarshal([]byte(got), &a)
		return code, got, a.Receipt
	}
	owners := map[[32]byte]string{}
	for _, c := range []struct {
		steering  string
		file      uint32
		strengths string
		says      string // the receipt's steering
	}{
		{"", 0, "", `"none"`}, {`,"steering":null`, 0, "", `"none"`}, {`,"steering":"none"`, 0, "", `"none"`}, {`,"steering":{"name":"none"}`, 0, "", `"none"`},
		{`,"steering":"mild"`, 1, "[1]", `"alpha":1,`}, {`,"steering":"strong"`, 2, "[1.5]", `"alpha":1.5,`}, {`,"steering":{"name":"strong"}`, 2, "[1.5]", `"alpha":1.5,`},
		{`,"steering":{"name":"strong","strength":0.8}`, 2, "[0.8]", `"alpha":0.8,`}, {`,"steering":{"strength":1.5,"name":"strong"}`, 2, "[1.5]", `"alpha":1.5,`},
		{`,"steering":{"name":"strong","strength":0}`, 2, "[0]", `"alpha":0,`}, {`,"steering":{"name":"strong","strength":1e-99}`, 2, "[0]", `"alpha":0,`},
	} {
		code, got, receipt := chat(ts, c.steering)
		if code != 200 {
			t.Fatalf("%s: %d %s", c.steering, code, got)
		}
		file, strengths := uint32(0), ""
		if s := eng.last.Steer; s != nil {
			b, _ := json.Marshal(s.Strengths)
			file, strengths = s.File, string(b)
		}
		said, _ := json.Marshal(receipt["steering"])
		if file != c.file || strengths != c.strengths || !strings.Contains(string(said), c.says) || receipt["steering_list"] != list {
			t.Errorf("%s: file %d %s, the receipt %s of %v", c.steering, file, strengths, said, receipt["steering_list"])
		}
		if eng.last.Owner == nil {
			t.Fatal("no owner")
		}
		if was, ok := owners[*eng.last.Owner]; ok && was != string(said) {
			t.Errorf("%s goes on from a prompt that was read with %s", said, was)
		}
		owners[*eng.last.Owner] = string(said)
	}
	if len(owners) != 5 {
		t.Errorf("%d owners for 5 ways of steering", len(owners))
	}
	calls := eng.calls
	for _, c := range [][2]string{
		{`"weak"`, "there are mild, strong, and none"}, {`"Strong"`, "there are"}, {`""`, "there are"}, {`"../strong"`, "there are"}, {`"strong.gguf"`, "there are"}, {`1`, "must be a name"}, {`[]`, "must be a name"},
		{`{}`, "must be a name"}, {`{"strength":1}`, "must be a name"}, {`{"name":1}`, "must be a name"}, {`{"name":"strong","file":"/x"}`, "must be a name"}, {`{"name":"strong","sha256":"00"}`, "must be a name"},
		{`{"name":"strong","strength":1.6}`, "between 0 and 1.5 for strong"}, {`{"name":"strong","strength":-1}`, "between 0 and 1.5"}, {`{"name":"mild","strength":1.5}`, "between 0 and 1 for mild"},
		{`{"name":"strong","strength":1e99}`, "between 0"}, {`{"name":"strong","strength":"NaN"}`, "must be a number"}, {`{"name":"strong","strength":true}`, "must be a number"}, {`{"name":"none","strength":1}`, "has no strength"},
		{`{"name":"strong"}{}`, "invalid JSON"},
	} {
		if code, got, _ := chat(ts, `,"steering":`+c[0]); code != 400 || !strings.Contains(got, c[1]) {
			t.Errorf("%s: %d %s, want %q", c[0], code, got, c[1])
		}
	}
	for path, body := range map[string]string{"/v1/embeddings": `{"input":"x","steering":"mild"}`, "/v1/rerank": `{"query":"q","documents":["d"],"steering":"mild"}`} {
		if code, got := postTo(t, ts.URL+path, body); code != 400 || !strings.Contains(got, "/v1/chat/completions and /v1/decide alone") {
			t.Errorf("%s: %d %s", path, code, got)
		}
	}
	if eng.calls != calls {
		t.Error("the engine was asked all the same")
	}

	// decisions: the same choice, and the same words in their receipt
	for steering, want := range map[string]string{"": `"none"`, `,"steering":"strong"`: `"alpha":1.5,`} {
		code, got := postTo(t, ts.URL+"/v1/decide", `{"input":"x","questions":[{"type":"bool"}],"receipt":true`+steering+`}`)
		var a struct{ Receipt map[string]any }
		json.Unmarshal([]byte(got), &a)
		said, _ := json.Marshal(a.Receipt["steering"])
		if code != 200 || !strings.Contains(string(said), want) || a.Receipt["steering_list"] != list || (eng.lastScore.Steer != nil) != (steering != "") {
			t.Errorf("decide%s: %d %s", steering, code, got)
		}
	}
	if code, got := postTo(t, ts.URL+"/v1/decide", `{"input":"x","questions":[{"type":"bool"}],"steering":"weak"}`); code != 400 {
		t.Errorf("decide: %d %s", code, got)
	}

	// what the server says of itself, and how the engine is started
	r, err := http.Get(ts.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	m, _ := io.ReadAll(r.Body)
	r.Body.Close()
	if !strings.Contains(string(m), `"steering":{"default":"none","files":[{"name":"mild","sha256":"`+sha(c)+`"`) {
		t.Errorf("/v1/models: %s", m)
	}
	if a := strings.Join(engineArgvThreads(cfg, 1), " "); !strings.Contains(a, "--steer "+planPath) || !strings.Contains(a, "--slots ") || cfg.steerNeeds() != readySteers || cfg.steerInfo() != nil {
		t.Errorf("the engine is started as %s", a)
	}

	// a default steers whoever doesn't choose, on every route
	eng, ts, cfg = serve("-steering", "1", "-steer-dir", dir, "-steer-default", "mild", "-steer-max", "3")
	for steering, want := range map[string]string{"": `"alpha":1,`, `,"steering":"none"`: `"none"`, `,"steering":{"name":"mild","strength":3}`: `"alpha":3,`} {
		_, got, receipt := chat(ts, steering)
		if said, _ := json.Marshal(receipt["steering"]); !strings.Contains(string(said), want) {
			t.Errorf("with a default, %q: %s", steering, got)
		}
	}
	postTo(t, ts.URL+"/v1/embeddings", `{"input":"x"}`)
	if eng.lastPoint == nil || eng.lastPoint.Steer == nil || eng.lastPoint.Steer.File != 1 {
		t.Error("embeddings aren't steered by the default")
	}
	if cfg.steering.digest == list {
		t.Error("another default and limit, and the same digest")
	}

	// one file for all: a request can't choose, and decisions name it too; no file: receipts know no steering
	_, ts, _ = serve("-steering", "1", "-steer", filepath.Join(dir, "strong.gguf"))
	if code, got, _ := chat(ts, `,"steering":"none"`); code != 400 || !strings.Contains(got, "steers every request") {
		t.Errorf("one file for all: %d %s", code, got)
	}
	if _, got := postTo(t, ts.URL+"/v1/decide", `{"input":"x","questions":[{"type":"bool"}],"receipt":true}`); !strings.Contains(got, `"steering":{"sha256":"`+sha(b)+`"`) || strings.Contains(got, "steering_list") {
		t.Errorf("a steered server's decisions: %s", got)
	}
	_, ts, _ = serve()
	if code, got, _ := chat(ts, `,"steering":"none"`); code != 400 || !strings.Contains(got, "no steering files") {
		t.Errorf("no file: %d %s", code, got)
	}
	if _, got, _ := chat(ts, ""); strings.Contains(got, "steering") {
		t.Errorf("no file, and the answer speaks of it: %s", got)
	}
	if _, got := postTo(t, ts.URL+"/v1/decide", `{"input":"x","questions":[{"type":"bool"}],"receipt":true}`); strings.Contains(got, "steering") {
		t.Errorf("no file, and the decisions speak of it: %s", got)
	}
}

func TestSteerDirRefused(t *testing.T) {
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	good := steerFile(t, true)
	dir := filepath.Dir(good) // s.gguf, 1.5
	fits := filepath.Join(t.TempDir(), "fits.gguf")
	os.WriteFile(fits, modelHead("qwen3", 32, 2), 0o644)
	for _, c := range []struct {
		what, says string
		cfg        Config
	}{
		{"both", "one of them", Config{SteerPath: good, SteerDir: dir}}, {"a default alone", "go with TIE_STEER_DIR", Config{SteerDefault: "s"}}, {"a limit alone", "go with TIE_STEER_DIR", Config{SteerMax: "1"}},
		{"a default with one file for all", "go with TIE_STEER_DIR", Config{SteerPath: good, SteerDefault: "s"}}, {"a strength for the folder", "without TIE_STEER", Config{SteerDir: dir, SteerAlpha: "1"}},
		{"a Kev head", "TIE_KEV_HEAD", Config{SteerDir: dir, KevHead: "k"}}, {"a default that isn't there", `"x": no file has this name, there are s`, Config{SteerDir: dir, SteerDefault: "x"}},
		{"a limit under 0", "0 or more", Config{SteerDir: dir, SteerMax: "-1"}}, {"no number", "0 or more", Config{SteerDir: dir, SteerMax: "much"}}, {"a limit under the file's own", "at most", Config{SteerDir: dir, SteerMax: "1"}},
		{"no folder", "no such file", Config{SteerDir: dir + "x"}}, {"a file", "not a directory", Config{SteerDir: good}},
	} {
		c.cfg.ModelPath, c.cfg.Steering = fits, "1"
		if err := checkSteer(&c.cfg, quiet); err == nil || !strings.Contains(err.Error(), c.says) || c.cfg.steering != nil {
			t.Errorf("%s: %v, want %q", c.what, err, c.says)
		}
	}
}

func TestSteerFrames(t *testing.T) {
	seg := []Segment{{Kind: segTokens, Tokens: []uint32{5}}}
	owner := [32]byte{1, 2, 3}
	heldToBlock(t, "GENERATE", func(s *SteerBlock) ([]byte, error) {
		return (&GenRequest{Segments: seg, MaxTokens: 1, TopP: 1, Steer: s}).Encode(leastRequest)
	})
	heldToBlock(t, "GENERATE with an owner", func(s *SteerBlock) ([]byte, error) {
		b, err := (&GenRequest{Segments: seg, MaxTokens: 1, TopP: 1, Steer: s, Owner: &owner}).Encode(leastRequest)
		if err != nil || string(b[len(b)-32:]) != string(owner[:]) {
			t.Errorf("the owner isn't last: % x, %v", b, err)
			return b, err
		}
		b = b[:len(b)-32]
		binary.LittleEndian.PutUint32(b, binary.LittleEndian.Uint32(b)-32)
		binary.LittleEndian.PutUint32(b[8:], binary.LittleEndian.Uint32(b[8:])&^flagOwner)
		return b, nil
	})
	heldToBlock(t, "SCORE", func(s *SteerBlock) ([]byte, error) {
		return (&ScoreRequest{Prefix: seg, Groups: []ScoreGroup{{Cands: [][]Segment{seg}}}, Steer: s}).Encode(leastRequest)
	})
	heldToBlock(t, "POINT", func(s *SteerBlock) ([]byte, error) {
		return (&PointRequest{Groups: [][][]Segment{{seg}}, Steer: s}).Encode(leastRequest)
	})
}

// chooseNone: requests may choose their steering, and there is only "none".
func chooseNone(cfg *Config) { cfg.steering = &steering{list: &steer.List{Default: steer.None}} }

// steersNone is a request's "steering" that says so.
const steersNone = `{"name":"none"}`
