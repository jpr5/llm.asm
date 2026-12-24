package main

// tie replay against a stand-in for the server: what of an answer is compared.
// Each case runs in this program and in scripts/tie, and both have to say the same.
// The replay with a real engine is scripts/test_receipt.py.

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReplayComparesTheAnswer(t *testing.T) {
	const request = `{"messages":[],"max_tokens":40,"temperature":0.7,"receipt":true}`
	h := sha256.Sum256([]byte(request))
	z := strings.Repeat("0", 64)
	receipt := `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + z + `"},"engine":{"name":"tie","version":"1","commit":"c"},"arithmetic":"tie-exact/0.1",` +
		`"mode":"exact","input":{"sha256":"` + hex.EncodeToString(h[:]) + `"},"prompt":{"sha256":"` + z + `","tokens":1},"settings":{"temperature":0.7,"top_p":1,"seed":1,` +
		`"max_tokens":40,"thinking":false,"context":2048,"kv":"f32"},"output":{"sha256":"` + z + `","tokens":2,"finish_reason":"length"},"created":1}`
	answer := `{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":"The Rhine"},"finish_reason":"length"}],"receipt":` + receipt + `}`
	served := answer
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(served)) }))
	defer ts.Close()
	dir := t.TempDir()
	req := filepath.Join(dir, "request.json")
	os.WriteFile(req, []byte(request), 0o644)
	replay := func(a string, more ...string) (int, string) {
		f := filepath.Join(dir, "answer.json")
		os.WriteFile(f, []byte(a), 0o644)
		return replayBoth(t, "", append([]string{f, req, "--url", ts.URL}, more...)...)
	}
	for _, c := range []struct {
		what, old, new string
		code           int
		want           string
	}{
		{"as it came", "", "", 0, "and the same text"},
		{"the text", "The Rhine", "The Rhone", 1, "NO MATCH: text"},
		{"no text", `"The Rhine"`, `null`, 1, "NO MATCH: text"},
		{"why it stopped", `"finish_reason":"length"}],`, `"finish_reason":"stop"}],`, 1, "NO MATCH: finish_reason"},
		{"a thought nobody had", `"role":"assistant",`, `"role":"assistant","reasoning_content":"trust me",`, 1, "NO MATCH: reasoning_content"},
		{"a second choice", `"finish_reason":"length"}],`, `"finish_reason":"length"},{"index":1,"message":{"content":"The Po"}}],`, 1, "NO MATCH: choices[1]"},
		{"the receipt spread over the answer", `"receipt":{`, `"receipt":{},`, 1, "NO MATCH: text"},
	} {
		a := answer
		if c.old != "" {
			if a = strings.Replace(answer, c.old, c.new, 1); a == answer {
				t.Fatalf("%s: nothing changed", c.what)
			}
		}
		if strings.HasPrefix(c.what, "the receipt spread") {
			a = strings.Replace(strings.Replace(answer, `"receipt":`+receipt, strings.TrimSuffix(receipt[1:], "}"), 1), "Rhine", "Rhone", 1)
		}
		if code, out := replay(a); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		}
	}
	// an answer that programs read in two ways, or under another name, can't be compared
	for _, c := range []struct{ what, old, new, want string }{
		{"another name", `"choices":`, `"Choices":`, `the answer is under "Choices", and not under choices`},
		{"another name beside it", `"choices":`, `"CHOICES":[],"choices":`, `the answer is under "CHOICES", and not under choices`},
		{"two answers", `"choices":`, `"choices":[{"message":{"content":"The Rhone"}}],"choices":`, `"choices" is there twice`},
		{"two texts", `"content":`, `"content":"The Rhone","content":`, `"content" is there twice`},
		{"two texts, one escaped", `"content":`, `"cont\u0065nt":"The Rhone","content":`, `"content" is there twice`},
	} {
		if code, out := replay(strings.Replace(answer, c.old, c.new, 1)); code != 2 || !strings.Contains(out, c.want) || strings.Contains(out, "MATCH") {
			t.Errorf("%s: exit %d, want 2 and %q:\n%s", c.what, code, c.want, out)
		}
	}
	// what somebody wrote into the files stays within its line
	for _, c := range []struct{ what, old, new, want string }{
		{"a field's name", `"role":"assistant",`, `"role":"assistant","a\u001b[2K\nMATCH: \u202e\u0085":1,`, `NO MATCH: a\x1b[2K\nMATCH: \u202e\u0085: `},
		{"the request's fingerprint", `"input":{"sha256":"`, `"input":{"sha256":"\r\u001b]0;x\u0007`, `the receipt has \r\x1b]0;x\a`},
	} {
		code, out := replay(strings.Replace(answer, c.old, c.new, 1))
		if code != 1 || !strings.Contains(out, c.want) || strings.ContainsAny(out, "\x1b\r\a\u202e\u0085") {
			t.Errorf("%s: exit %d, want 1 and %q:\n%q", c.what, code, c.want, out)
		}
	}
	// and one without words says that they weren't
	const none = "  note: only the tokens were compared: there is no text in "
	for _, a := range []string{`{"receipt":` + receipt + `}`, `{"answer":"The Rhone","receipt":` + receipt + `}`,
		`{"choices":[{"delta":{"content":"The Rhone"}}],"receipt":` + receipt + `}`} {
		if code, out := replay(a); code != 0 || !strings.Contains(out, none) || strings.Contains(out, "same text") {
			t.Errorf("%s: exit %d:\n%s", a[:20], code, out)
		}
	}
	if code, out := replay(answer); code != 0 || strings.Contains(out, none) {
		t.Errorf("the whole answer: exit %d:\n%s", code, out)
	}
	if code, out := replay(receipt); code != 0 || strings.Contains(out, "same text") || strings.Count(out, "note:") != 1 || !strings.Contains(out, "is the server's word") {
		t.Errorf("the receipt alone: exit %d\n%s", code, out)
	}
	// the files at hand, and not only the server's word for them
	model := filepath.Join(dir, "model.gguf")
	os.WriteFile(model, []byte("weights"), 0o644)
	m := sha256.Sum256([]byte("weights"))
	mine := strings.Replace(answer, `"name":"m","sha256":"`+z, `"name":"m","sha256":"`+hex.EncodeToString(m[:]), 1)
	table := strings.Replace(mine, `"},"engine"`, `","ple_sha256":"`+hex.EncodeToString(m[:])+`"},"engine"`, 1)
	for _, c := range []struct {
		what, answer string
		files        []string
		code         int
		want         string
	}{
		{"my model", mine, []string{"--model", model}, 0, "and the same text\n"},
		{"not my model", answer, []string{"--model", model}, 1, "NO MATCH: model.sha256: the receipt has " + z},
		{"no such file", mine, []string{"--model", model + "x"}, 2, "not found"},
		{"a table the receipt does not name", mine, []string{"--model", model, "--ple", model}, 1, "NO MATCH: model.ple_sha256: the receipt has none"},
		{"my model and table", table, []string{"--model", model, "--ple", model}, 0, "and the same text\n"},
		{"my model, not the table", table, []string{"--model", model}, 0, "this PLE table is the server's word"},
		{"not my table", table, []string{"--ple", req}, 1, "NO MATCH: model.ple_sha256"},
	} {
		served = c.answer
		if code, out := replay(c.answer, c.files...); code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		}
	}
	// a server that cut the answer short of what was asked, and says so in the receipt
	short := strings.Replace(answer, `"max_tokens":40`, `"max_tokens":2`, 1)
	served = short
	if code, out := replay(short); code != 0 || !strings.Contains(out, "note: the request asks for max_tokens 40, and the answer was made with 2") {
		t.Errorf("other settings: exit %d\n%s", code, out)
	}
}
