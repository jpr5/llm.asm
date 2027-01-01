//go:build !nosteer

package main

// Steering in the no-OS images (platform/steer, api, decide, vec, receipt, of either architecture) against this server: the
// same requests picked and refused, the same strengths for the engine to the bit, the same receipts. The images
// get their file from steer.Image, as a build writes it. The driver is answer_asm_test.go's.

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"math/rand"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/steer"
)

// scaledFile is a steering file with two directions a layer, and scales that aren't round.
func scaledFile(t *testing.T, alpha string, add bool) string {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint64(le.AppendUint64(le.AppendUint32([]byte("GGUF"), 3), 4), 0)
	str := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	keys := [][2]string{{"controlvector.model_hint", "granite"}, {"glp.spec_version", "2"}, {"glp.mode", "project"}, {"glp.hook_point", "residual_stream_post_layer"},
		{"glp.rank", "2"}, {"glp.orthonormal", "true"}, {"glp.alpha_default", alpha}, {"glp.dir_scales", "0.7,1.1"}, {"glp.layer_scales", "1:0.3,3:1.37"}}
	names := []string{"direction.1", "direction.1.1", "direction.3", "direction.3.1"}
	if add { // one a layer
		keys = [][2]string{keys[0], keys[1], {"glp.mode", "add"}, keys[3], keys[6], {"glp.layer_scales", "1:0.3,3:1.37"}}
		names = []string{names[0], names[2]}
		le.PutUint64(b[8:], 2)
	}
	le.PutUint64(b[16:], uint64(len(keys)))
	for _, k := range keys {
		str(k[0])
		b = le.AppendUint32(b, 8)
		str(k[1])
	}
	var data []byte
	for i, n := range names {
		str(n)
		b = le.AppendUint64(le.AppendUint32(le.AppendUint64(le.AppendUint32(b, 1), 32), 0), uint64(len(data)))
		v := make([]byte, 32*4)
		le.PutUint32(v[4*i:], math.Float32bits(1))
		data = append(data, v...)
	}
	b = append(append(b, make([]byte, -len(b)&31)...), data...)
	f := filepath.Join(t.TempDir(), "s.gguf")
	if err := os.WriteFile(f, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return f
}

// An image's steering is off until LLM.CFG has steering=1: with a file of it and without the switch, or the other way round, it stops.
func TestAnswerAsmSteerSwitch(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	const off, no, unclear = "and steering=1 is missing", "nothing says with which file: steer= names one", "steering= in LLM.CFG: 0 or 1"
	for _, cmd := range strings.Split(cmds, ";") {
		for _, c := range []struct {
			says string // "": it starts, without steering
			cfg  []string
		}{{"", nil}, {"", []string{"ANSWER_STEERING=0"}}, {off, []string{"ANSWER_STEER=x"}}, {off, []string{"ANSWER_STEER_SHA=ab"}}, {"", []string{"ANSWER_STEERING=0", "ANSWER_STEER=x", "ANSWER_STEER_SHA=ab"}},
			{no, []string{"ANSWER_STEERING=1"}}, {no, []string{"ANSWER_STEERING=1", "ANSWER_STEER_SHA=ab"}}, {unclear, []string{"ANSWER_STEERING=", "ANSWER_STEER=x"}}, {unclear, []string{"ANSWER_STEERING=yes"}},
			{unclear, []string{"ANSWER_STEERING=10", "ANSWER_STEER=x"}}, {"the file isn't there", []string{"ANSWER_STEERING=1", "ANSWER_STEER=/x", "ANSWER_STEER_SHA=ab"}}} {
			f := strings.Fields(cmd)
			run := exec.Command(f[0], append(f[1:], "m", strings.Repeat("0", 64), "1.2.3", "abc", "f16")...)
			run.Env = append(os.Environ(), c.cfg...)
			out, err := run.CombinedOutput()
			if stopped := run.ProcessState.ExitCode() == 17; stopped != (c.says != "") || !strings.Contains(string(out), c.says) {
				t.Errorf("%s %q: %v, %q; want %q", f[0], c.cfg, err, out, c.says)
			}
		}
	}
}

func TestAnswerAsmSteer(t *testing.T) {
	cmds := os.Getenv("ANSWER_DRV")
	if cmds == "" {
		t.Skip("ANSWER_DRV is not set")
	}
	quiet := slog.New(slog.NewTextHandler(io.Discard, nil))
	dir, tmp := t.TempDir(), t.TempDir()
	for name, f := range map[string]string{"a": scaledFile(t, "0.9", false), "B-2.x": scaledFile(t, "-1.25", false), "add": scaledFile(t, "3", true)} {
		b, _ := os.ReadFile(f)
		os.WriteFile(filepath.Join(dir, name+".gguf"), b, 0o644)
	}
	// Granite's stream is kept divided by its residual scale: a vector that is added has to be, too
	head := modelHead("granite", 32, 12)
	binary.LittleEndian.PutUint64(head[16:], 4)
	key := "granite.residual_scale"
	head = append(binary.LittleEndian.AppendUint64(head, uint64(len(key))), key...)
	head = binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(head, 6), math.Float32bits(0.22))
	model := filepath.Join(tmp, "m.gguf")
	os.WriteFile(model, head, 0o644)

	r := rand.New(rand.NewSource(8))
	str := func(s string) string { b, _ := json.Marshal(s); return string(b) }
	var fields []string
	for _, s := range []string{``, `null`, `"none"`, `"a"`, `"B-2.x"`, `"add"`, `"c"`, `""`, `"None"`, `"\u0061"`, `"a "`, `"aa"`, `5`, `true`, `[]`, `["a"]`, `{}`, ` { } `, `{"name":"a"}`, `{"name":"a","strength":null}`, `{"name":null}`,
		`{"name":null,"strength":1}`, `{"strength":0.5}`, `{"name":5}`, `{"name":["a"]}`, `{"name":"a","strength":"0.5"}`, `{"name":"a","strength":""}`, `{"name":"a","strength":true}`, `{"name":"a","strength":[1]}`, `{"name":"a","strength":{"x":1}}`,
		`{"name":"a","layer":3}`, `{"layer":3,"name":"a"}`, `{"name":"none"}`, `{"name":"none","strength":0}`, `{"name":"none","strength":null}`, `{"name":"c","strength":0.5}`, `{"name":"a","strength":0}`, `{"name":"a","strength":-0}`,
		`{"name":"a","strength":-0.0}`, `{"name":"a","strength":0.9}`, `{"name":"a","strength":0.90000001}`, `{"name":"a","strength":0.9000001}`, `{"name":"a","strength":-0.1}`, `{"name":"a","strength":1e999}`, `{"name":"a","strength":-1e999}`,
		`{"name":"a","strength":1e-60}`, `{"name":"a","strength":1e-42}`, `{"name":"a","strength":99999999999999999999}`, `{"name":"B-2.x","strength":-1.25}`, `{"name":"B-2.x","strength":-1.3}`, `{"name":"B-2.x","strength":0.1}`,
		`{"name":"B-2.x","strength":0}`, `{"name":"add","strength":2.5}`, `{"name":"a","name":"add"}`, `{"name":"a","strength":5,"strength":0.5}`, `{"name":"a","strength":"x","strength":0.5}`, `{"name":"a","strength":0.5,"strength":"x"}`,
		` { "name" : "a" , "strength" : 0.25 } `, `{"name":"a",}`, `{"name":"a"`, `{"name" "a"}`, `{name:"a"}`, `"a`, `{"name":"a","strength":.5}`, `{"name":"a","strength":-}`, `{"name":"a","strength":0.5e}`, `{"strength":[1,}`, `x`} {
		fields = append(fields, s)
	}
	for range 400 {
		name := []string{"a", "B-2.x", "add"}[r.Intn(3)]
		limit := map[string]float64{"a": 0.9, "B-2.x": -1.25, "add": 3}[name]
		fields = append(fields, fmt.Sprintf(`{"name":%s,"strength":%.*g}`, str(name), 1+r.Intn(9), limit*r.Float64()*1.1))
	}
	for _, cmd := range strings.Split(cmds, ";") {
		for _, how := range []struct {
			name string
			args []string
		}{{"a file, switched off", []string{"-steer", filepath.Join(dir, "a.gguf")}}, {"files", []string{"-steer-dir", dir}}, {"files with a default", []string{"-steer-dir", dir, "-steer-default", "add"}}, {"files and a limit", []string{"-steer-dir", dir, "-steer-max", "7.5"}},
			{"one file", []string{"-steer", filepath.Join(dir, "a.gguf")}}, {"one file, stronger", []string{"-steer", filepath.Join(dir, "add.gguf"), "-steer-alpha", "4.4"}}} {
			cfg, _, err := parseConfig(append([]string{"-model", model, "-model-name", "m", "-engine-args", "--kv f16", "-steering", "1"}, how.args...), io.Discard)
			if err == nil {
				err = checkSteer(&cfg, quiet)
			}
			if err != nil {
				t.Fatal(err)
			}
			cfg.PromptMode = "exact"
			files := cfg.steering.files
			if !cfg.steering.chosen() {
				f, err := steer.Read(cfg.SteerPath)
				if err != nil {
					t.Fatal(err)
				}
				m, _ := steer.ReadModel(model)
				alpha, _ := f.At(cfg.SteerAlpha)
				files = steer.One(f, alpha, m)
			}
			pack, err := steer.Image(files, cfg.steering.list)
			if err != nil {
				t.Fatal(err)
			}
			image := filepath.Join(tmp, "STEER.BIN")
			os.WriteFile(image, pack, 0o644)
			on := "1"
			if strings.HasSuffix(how.name, "switched off") {
				on, cfg.Steering, cfg.steering = "0", "0", nil
				if err := checkSteer(&cfg, quiet); err != nil {
					t.Fatal(err)
				}
			}
			eng := newFake("a", "b")
			eng.prompt = []uint32{7, 1 << 17, 9}
			s := NewServer(cfg, eng, quiet)
			s.build = []byte(`{"engine":{"version":"1.2.3","revision":"abc"}}`)
			ts := httptest.NewServer(s.Handler())
			f := strings.Fields(cmd)
			c := exec.Command(f[0], append(f[1:], "m", sha(head), "1.2.3", "abc", "f16")...)
			c.Env = append(os.Environ(), "ANSWER_STEERING="+on, "ANSWER_STEER="+image, "ANSWER_STEER_SHA="+sha(pack))
			in, _ := c.StdinPipe()
			out, _ := c.StdoutPipe()
			c.Stderr = os.Stderr
			if err := c.Start(); err != nil {
				t.Fatal(err)
			}
			d := &answerDriver{in: in, out: bufio.NewReader(out), steers: on == "1"}
			// what the engine gets of a file that steers every request is in its plan here, and in each frame there
			fixed := func(b *SteerBlock) *SteerBlock {
				if cfg.steering.chosen() || cfg.steerOff {
					return b
				}
				return &SteerBlock{File: 1, Strengths: files[0].Strengths(files[0].Limit)}
			}
			n, wrong, refused, steered := 0, 0, 0, 0
			compare := func(body, got, want string, status, code int, started bool, block *SteerBlock) {
				t.Helper()
				n++
				var b []byte
				if started {
					if x := fixed(block); x != nil {
						b = x.append(nil)
						steered++
					}
				}
				bad := status != code || got != want && !strings.Contains(want, "invalid_json") || string(d.block) != string(b)
				if code != 200 {
					refused++
				}
				if bad {
					if wrong++; wrong < 6 {
						t.Errorf("%s, %s\n%s\nimage  %d %.700s\nserver %d %.700s\nblock %x, %x", cmd, how.name, body, status, got, code, want, d.block, b)
					}
				}
			}
			for _, x := range fields {
				if x != "" {
					x = `,"steering":` + x
				}
				for _, more := range []string{``, `,"receipt":true`, `,"stream":true,"receipt":true`} {
					body := `{"messages":[{"role":"user","content":"hi"}],"seed":3` + x + more + `}`
					eng.calls = 0
					code, want := postRaw(t, ts.URL, body)
					status, got, started, _, _, _ := d.ask(t, body, eng.prompt, eng.tokens, []*TokenLogprob{{}, {}}, stopEOS)
					if started != (eng.calls == 1) {
						t.Errorf("%s: started %v", body, started)
					}
					compare(body, itsOwn.ReplaceAllString(got, ""), itsOwn.ReplaceAllString(want, ""), status, code, started, eng.last.Steer)
				}
				body := `{"input":"a","questions":[{"type":"bool"},{"options":["a","bc"]}],"receipt":true` + x + `}`
				eng.lastScore = nil
				var scores []Scored
				eng.scores = func(g, c int) float64 {
					scores = append(scores, Scored{Group: uint32(g), Cand: uint32(c), NTokens: 1, First: 7, LogProb: -1.5})
					return -1.5
				}
				eng.optTokens = func(int, int) uint32 { return 1 }
				code, want := postTo(t, ts.URL+"/v1/decide", body)
				prefix, reply := openPrompt(eng.Info(), []Message{{Role: "user", Content: `"a`}})
				status, got, _, _, _ := d.decide(t, body, 0, prefix, reply, "", scores, stopScored)
				var block *SteerBlock
				if eng.lastScore != nil {
					block = eng.lastScore.Steer
				}
				compare(body, decideOwn.ReplaceAllString(got, ""), decideOwn.ReplaceAllString(want, ""), status, code, eng.lastScore != nil, block)
			}
			in.Close()
			if err := c.Wait(); err != nil {
				t.Error(cmd, how.name, err)
			}
			ts.Close()
			t.Logf("%s, %s: %d requests, %d refused, %d steered, %d wrong", cmd, how.name, n, refused, steered, wrong)
			if least := map[bool]int{true: 200, false: 8}[cfg.steering.chosen()]; refused < 100 || cfg.steerOff && steered != 0 || !cfg.steerOff && steered < least {
				t.Error("the requests aren't what they were meant to be")
			}
		}
		// a file that isn't the one that is named, isn't whole, or isn't one
		good, _ := os.ReadFile(filepath.Join(tmp, "STEER.BIN"))
		cut := good[:len(good)-1]
		for what, x := range map[string]struct {
			file []byte
			sum  string
			says string
		}{"another": {append([]byte{}, append(good[:len(good):len(good)], 0)...), sha(good), "isn't the one"}, "cut off": {cut[:len(cut)-3], sha(cut[:len(cut)-3]), "not a file that tie build"}, "empty": {nil, sha(nil), "not a file that tie build"},
			"a short sum": {good, sha(good)[:63], "isn't the one"}, "a long sum": {good, sha(good) + "0", "isn't the one"}, "no sum": {good, "", "isn't the one"}, "a text": {make([]byte, 200), sha(make([]byte, 200)), "not a file that tie build"}} {
			image := filepath.Join(tmp, "x")
			os.WriteFile(image, x.file, 0o644)
			f := strings.Fields(cmd)
			c := exec.Command(f[0], append(f[1:], "m", "s", "1", "a", "f16")...)
			c.Env = append(os.Environ(), "ANSWER_STEERING=1", "ANSWER_STEER="+image, "ANSWER_STEER_SHA="+x.sum)
			b, err := c.CombinedOutput()
			if err == nil || !strings.Contains(string(b), x.says) {
				t.Errorf("%s, %s: %v %s", cmd, what, err, b)
			}
		}
	}
}
