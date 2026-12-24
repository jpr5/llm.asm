package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func sha(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }

func idsSHA(ids ...uint32) string {
	var b []byte
	for _, id := range ids {
		b = binary.LittleEndian.AppendUint32(b, id)
	}
	return sha(b)
}

func receiptServer(t *testing.T, mode string) (*httptest.Server, *fakeEngine) {
	ts, eng, _ := receiptServerFile(t, mode)
	return ts, eng
}

func receiptServerFile(t *testing.T, mode string) (*httptest.Server, *fakeEngine, string) {
	t.Helper()
	model := filepath.Join(t.TempDir(), "m.gguf")
	if err := os.WriteFile(model, []byte("a model"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, _, err := parseConfig([]string{"-model", model, "-model-name", "m", "-engine-args", "--kv f16"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	cfg.PromptMode = mode
	eng := newFake("a", "b")
	eng.prompt = []uint32{7, 1 << 17, 9}
	s := NewServer(cfg, eng, slog.New(slog.NewTextHandler(io.Discard, nil)))
	s.build = []byte(`{"engine":{"version":"1.2.3","revision":"abc"}}`)
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(ts.Close)
	return ts, eng, model
}

func postRaw(t *testing.T, url, body string) (int, string) {
	t.Helper()
	r, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	return r.StatusCode, string(b)
}

// The receipt's bytes, whole: key order, number formats and fingerprints are
// the format (docs/RECEIPTS.md), which the bare-metal images write too.
func TestReceiptBytes(t *testing.T) {
	ts, _ := receiptServer(t, "exact")
	body := `{"messages":[{"role":"user","content":"hi"}],"temperature":0.7,"seed":-5,"max_tokens":9,"receipt":true}`
	want := func(created string) string {
		return `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + sha([]byte("a model")) + `"},` +
			`"engine":{"name":"tie","version":"1.2.3","commit":"abc"},"arithmetic":"` + arithmeticVersion() + `","mode":"exact",` +
			`"input":{"sha256":"` + sha([]byte(body)) + `"},"prompt":{"sha256":"` + idsSHA(7, 1<<17, 9) + `","tokens":3},` +
			`"settings":{"temperature":0.7,"top_p":0.95,"seed":-5,"max_tokens":9,"thinking":false,"context":2048,"kv":"f16"},` +
			`"output":{"sha256":"` + idsSHA(0, 1) + `","tokens":2,"finish_reason":"stop","text_sha256":"` + sha([]byte("ab")) + `"},"created":` + created + `}`
	}
	code, got := postRaw(t, ts.URL, body)
	var a struct {
		Created json.Number
		Receipt json.RawMessage
	}
	if err := json.Unmarshal([]byte(got), &a); err != nil || code != 200 {
		t.Fatal(code, got, err)
	}
	if string(a.Receipt) != want(a.Created.String()) {
		t.Errorf("receipt\n got %s\nwant %s", a.Receipt, want(a.Created.String()))
	}

	body = strings.Replace(body, `"receipt"`, `"stream":true,"receipt"`, 1)
	code, got = postRaw(t, ts.URL, body)
	var data []string
	for sc := bufio.NewScanner(strings.NewReader(got)); sc.Scan(); {
		if d, ok := strings.CutPrefix(sc.Text(), "data: "); ok {
			data = append(data, d)
		}
	}
	if code != 200 || len(data) < 3 || data[len(data)-1] != "[DONE]" {
		t.Fatal(code, got)
	}
	if err := json.Unmarshal([]byte(data[len(data)-2]), &a); err != nil {
		t.Fatal(err)
	}
	if string(a.Receipt) != want(a.Created.String()) {
		t.Errorf("streamed receipt\n got %s\nwant %s", a.Receipt, want(a.Created.String()))
	}
}

// What text_sha256 covers: message.content as a client reads it out of the
// JSON, whatever bytes the tokens have, streamed or not. The cases are shared
// with the bare-metal images (aarch64/baremetal/tests/text_test.py).
func TestReceiptText(t *testing.T) {
	raw, err := os.ReadFile("../tests/receipt/text.json")
	if err != nil {
		t.Skip("not in the repository")
	}
	var cases []struct {
		Name   string
		Tokens []string
		Text   string
		SHA256 string `json:"text_sha256"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil || len(cases) < 20 {
		t.Fatal(len(cases), err)
	}
	type message struct{ Content string }
	type answer struct {
		Choices []struct {
			Message, Delta message
		}
		Receipt *struct {
			Output struct {
				Text string `json:"text_sha256"`
			}
		}
	}
	for _, c := range cases {
		ts, eng := receiptServer(t, "exact")
		eng.tokens = nil
		for _, h := range c.Tokens {
			b, err := hex.DecodeString(h)
			if err != nil {
				t.Fatal(err)
			}
			eng.tokens = append(eng.tokens, b)
		}
		for _, stream := range []bool{false, true} {
			body := `{"messages":[{"role":"user","content":"hi"}],"receipt":true}`
			if stream {
				body = strings.Replace(body, `"receipt"`, `"stream":true,"receipt"`, 1)
			}
			_, got := postRaw(t, ts.URL, body)
			lines, text, sum := []string{got}, "", ""
			if stream {
				lines = strings.Split(strings.ReplaceAll(strings.TrimSuffix(got, "data: [DONE]\n\n"), "data: ", ""), "\n\n")
			}
			for _, l := range lines {
				if strings.TrimSpace(l) == "" {
					continue
				}
				var a answer
				if err := json.Unmarshal([]byte(l), &a); err != nil {
					t.Fatal(c.Name, err, l)
				}
				for _, x := range a.Choices {
					text += x.Message.Content + x.Delta.Content
				}
				if a.Receipt != nil {
					sum = a.Receipt.Output.Text
				}
			}
			if text != c.Text || sum != c.SHA256 || sum != sha([]byte(text)) {
				t.Errorf("%s, stream %v: text %q, sha256 %s; want %q, %s", c.Name, stream, text, sum, c.Text, c.SHA256)
			}
		}
	}
}

// An answer that ends in a result that is not finite: the error, no finish
// reason, no receipt, streamed (after the tokens that came before) or not.
func TestNotFinite(t *testing.T) {
	ts, eng := receiptServer(t, "exact")
	eng.errAfter = &EngineError{Code: errNotFinite, Msg: "the model's output is not finite"}
	for _, stream := range []string{"", `,"stream":true`} {
		code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}],"receipt":true`+stream+`}`)
		want := 500
		if stream != "" {
			want = 200
		}
		if code != want || !strings.Contains(got, `"code":"output_not_finite"`) || !strings.Contains(got, "the model's output is not finite") ||
			strings.Contains(got, `"finish_reason":"`) || strings.Contains(got, "replay-receipt") {
			t.Errorf("stream %q: %d %s", stream, code, got)
		}
	}
}

func TestReceiptOffAndRefused(t *testing.T) {
	ts, eng := receiptServer(t, "exact")
	for _, extra := range []string{"", `,"receipt":false`, `,"receipt":null`} {
		code, got := postRaw(t, ts.URL, `{"messages":[{"role":"user","content":"hi"}]`+extra+`}`)
		if code != 200 || strings.Contains(got, "receipt") || eng.last.OnPrompt != nil {
			t.Errorf("%q: %d %s", extra, code, got)
		}
		if s := eng.last.Seed; s == 0 || s > maxReceiptSeed {
			t.Errorf("seed %d", s)
		}
	}
	ask := `{"messages":[{"role":"user","content":"hi"}],"stream":true,"receipt":true}`
	eng.prompt = nil                                                         // an engine that does not know the flag
	for _, msg := range []string{"invalid request field", "unknown flags"} { // the CPU engines' and the Metal engine's words
		eng.err = &EngineError{Code: errField, Msg: msg}
		if code, got := postRaw(t, ts.URL, ask); code != 400 || !strings.Contains(got, "receipt_unavailable") {
			t.Errorf("%s: %d %s", msg, code, got)
		}
	}
	eng.err = &EngineError{Code: errField, Msg: "logprobs are not supported by the GPU engine"} // the other field's refusal
	other := strings.Replace(ask, `"stream":true`, `"logprobs":true`, 1)
	if code, got := postRaw(t, ts.URL, other); code != 400 || !strings.Contains(got, "logprobs are not") || strings.Contains(got, "receipt") {
		t.Errorf("another field refused: %d %s", code, got)
	}
	fast, eng := receiptServer(t, "fast-prompt")
	if code, got := postRaw(t, fast.URL, ask); code != 400 || !strings.Contains(got, "TIE_EXACT=1") || eng.calls != 0 {
		t.Errorf("fast mode: %d %s", code, got)
	}
}

// A model file that is not the one the server started with gives no receipt:
// before the first one (which hashes it) and after.
func TestReceiptModelChanged(t *testing.T) {
	ask := `{"messages":[{"role":"user","content":"hi"}],"receipt":true}`
	for _, first := range []bool{false, true} {
		ts, _, model := receiptServerFile(t, "exact")
		if first {
			if code, got := postRaw(t, ts.URL, ask); code != 200 {
				t.Fatal(code, got)
			}
		}
		st, _ := os.Stat(model)
		if err := os.WriteFile(model+".new", []byte("b model"), 0o644); err != nil { // same size, same time, another file
			t.Fatal(err)
		}
		_ = os.Chtimes(model+".new", st.ModTime(), st.ModTime())
		if err := os.Rename(model+".new", model); err != nil {
			t.Fatal(err)
		}
		if code, got := postRaw(t, ts.URL, ask); code != 500 || !strings.Contains(got, "has changed since the server started") {
			t.Errorf("after a receipt %v: %d %s", first, code, got)
		}
	}
}

// gpt-oss's prompt carries the date: the receipt names it, and a request can
// set it, so the prompt can be made again on another day.
func TestReceiptPromptDate(t *testing.T) {
	ts, eng := receiptServer(t, "exact")
	msg := `{"messages":[{"role":"user","content":"hi"}],"receipt":true`
	if code, got := postRaw(t, ts.URL, msg+`,"prompt_date":"2026-01-02"}`); code != 400 || !strings.Contains(got, "carries no date") {
		t.Errorf("a model without one: %d %s", code, got)
	}
	eng.arch = &ArchTemplate{Kind: tplGptOss}
	t.Setenv("TIE_DATE", "2026-03-04")
	for extra, date := range map[string]string{``: "2026-03-04", `,"prompt_date":"2026-01-02"`: "2026-01-02"} {
		code, got := postRaw(t, ts.URL, msg+extra+`}`)
		var text []byte
		for _, s := range eng.last.Segments {
			text = append(text, s.Text...)
		}
		if code != 200 || !strings.Contains(got, `"reasoning_effort":"medium","prompt_date":"`+date+`"`) ||
			!strings.Contains(string(text), "Current date: "+date) {
			t.Errorf("%s: %d %s\n%s", date, code, got, text)
		}
	}
	eng.arch = &ArchTemplate{Kind: tplMuse}
	for extra, want := range map[string]string{``: "xhigh 512", `,"reasoning_effort":"low"`: "low 8"} {
		code, got := postRaw(t, ts.URL, msg+extra+`}`)
		var text []byte
		for _, s := range eng.last.Segments {
			text = append(text, s.Text...)
		}
		effort, n, _ := strings.Cut(want, " ")
		if code != 200 || !strings.Contains(got, `"reasoning_effort":"`+effort+`","prompt_date":"2026-03-04"`) ||
			!strings.Contains(string(text), "Reasoning strength: "+n+".") {
			t.Errorf("Muse Glimmer %s: %d %s\n%s", extra, code, got, text)
		}
	}
	eng.arch = &ArchTemplate{Kind: tplInkling}
	for extra, want := range map[string]string{``: "high 0.9", `,"reasoning_effort":"none"`: "none 0", `,"reasoning_effort":"max"`: "max 0.99"} {
		code, got := postRaw(t, ts.URL, msg+extra+`}`)
		var text []byte
		for _, s := range eng.last.Segments {
			text = append(append(text, s.Text...), '|')
		}
		effort, n, _ := strings.Cut(want, " ")
		if code != 200 || !strings.Contains(got, `"reasoning_effort":"`+effort+`"`) || !strings.Contains(string(text), "Thinking effort level: "+n+"|") {
			t.Errorf("Inkling 2 %s: %d %s\n%s", extra, code, got, text)
		}
	}
	eng.arch = &ArchTemplate{Kind: tplMuse}
	if code, _ := postRaw(t, ts.URL, msg+`,"reasoning_effort":"none"}`); code != 400 {
		t.Errorf("Muse Glimmer, an effort it does not have: %d", code)
	}
	if code, _ := postRaw(t, ts.URL, msg+`,"prompt_date":"soon"}`); code != 400 {
		t.Errorf("a bad date: %d", code)
	}
}

// The arithmetic version belongs to the golden suite: goldens that change
// take a new version (docs/EXACT.md, "Version").
func TestExactVersionMatchesGoldens(t *testing.T) {
	golden, err := os.ReadFile("../tests/exact/golden.sha256")
	if err != nil {
		t.Skip("not in the repository")
	}
	table, err := os.ReadFile("../tests/exact/versions")
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(table)), "\n")
	if want := strings.TrimSpace(exactVersion) + " " + sha(golden); lines[len(lines)-1] != want {
		t.Errorf("tests/exact/versions ends with %q, want %q: goldens that change need a new version", lines[len(lines)-1], want)
	}
}
