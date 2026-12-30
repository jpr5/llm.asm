//go:build !nocvm

package main

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"llm-asm/server/internal/attest/verify"
)

func postDecideRaw(t *testing.T, url, body string) (int, string) {
	t.Helper()
	r, err := http.Post(url+"/v1/decide", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	b, _ := io.ReadAll(r.Body)
	return r.StatusCode, string(b)
}

// The receipt's bytes, whole, as TestReceiptBytes has them for chat.
func TestDecideReceiptBytes(t *testing.T) {
	ts, eng := receiptServer(t, "exact")
	ask := func(more string) (body, receipt, created string, d *verify.Decisions) {
		body = `{"input":"x","questions":[{"id":"<é>","type":"bool"},{"options":["b\u2028","a \"b\"","<&>"]}]` + more + `}`
		code, got := postDecideRaw(t, ts.URL, body)
		var a struct {
			Created json.Number
			Receipt json.RawMessage
		}
		if err := json.Unmarshal([]byte(got), &a); err != nil || code != 200 {
			t.Fatalf("%d %s", code, got)
		}
		d, err := verify.ReadDecisions([]byte(got))
		if err != nil || d == nil || d.N != 2 {
			t.Fatalf("%+v %v in %s", d, err, got)
		}
		return body, string(a.Receipt), string(a.Created), d
	}
	want := func(body, date, created string, d *verify.Decisions) string {
		return `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + sha([]byte("a model")) + `"},` +
			`"engine":{"name":"tie","version":"1.2.3","commit":"abc"},"arithmetic":"` + arithmeticVersion() + `","mode":"exact","route":"/v1/decide",` +
			`"input":{"sha256":"` + sha([]byte(body)) + `"},"prompt":{"tokens":21},"settings":{` + date + `"context":2048,"kv":"f16"},` +
			`"output":{"decisions":2,"decisions_sha256":"` + d.SHA256 + `"},"created":` + created + `}`
	}
	body, receipt, created, d := ask(`,"receipt":true`)
	if w := want(body, "", created, d); receipt != w {
		t.Errorf("receipt\n%s\nwant\n%s", receipt, w)
	}
	// the fingerprint is of what the answer says: the same decisions the same, another score another
	if _, _, _, same := ask(`,"receipt":true `); same.SHA256 != d.SHA256 {
		t.Error("the same decisions have another fingerprint")
	}
	eng.scores = func(g, c int) float64 { return -float64(c+1) - 1e-15 }
	if _, _, _, other := ask(`,"receipt":true`); other.SHA256 == d.SHA256 {
		t.Error("another log-probability has the same fingerprint")
	}
	eng.scores = nil

	for _, off := range []string{"", `,"receipt":false`, `,"receipt":null`} {
		if _, receipt, _, _ := ask(off); receipt != "" {
			t.Errorf("%q: %s", off, receipt)
		}
	}

	// a template that names the day
	eng.arch = &ArchTemplate{Kind: tplGptOss, IDs: [6]uint32{1, 2, 3, 4, 5, 6}}
	body, receipt, created, d = ask(`,"receipt":true,"prompt_date":"2026-02-03"`)
	if w := want(body, `"prompt_date":"2026-02-03",`, created, d); receipt != w {
		t.Errorf("receipt\n%s\nwant\n%s", receipt, w)
	}
	if p := segString(eng.lastScore.Prefix); !strings.Contains(p, "2026-02-03") {
		t.Errorf("the prompt has another date: %q", p)
	}
}

func TestDecideReceiptRefused(t *testing.T) {
	const q = `{"input":"x","questions":[{"type":"bool"}],"receipt":true`
	ts, _ := receiptServer(t, "exact")
	for _, c := range [][2]string{{`,"prompt_date":"2026-02-03"}`, `"unsupported_parameter"`}, {`5}`, `"invalid_json"`}} {
		if code, got := postDecideRaw(t, ts.URL, q+c[0]); code != 400 || !strings.Contains(got, c[1]) {
			t.Errorf("%s: %d %s", c[0], code, got)
		}
	}
	fast, eng := receiptServer(t, "fast")
	if code, got := postDecideRaw(t, fast.URL, q+"}"); code != 400 || !strings.Contains(got, `"receipt_unavailable"`) || eng.calls != 0 {
		t.Errorf("fast mode: %d %s, %d calls", code, got, eng.calls)
	}
}
