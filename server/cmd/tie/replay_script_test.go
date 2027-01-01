package main

import (
	"context"
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// replayed runs tie replay, and gives the exit status and what it printed.
func replayed(t *testing.T, stdin string, args ...string) (int, string) {
	t.Helper()
	const most = time.Minute // of a second or two: whoever waits longer waits for something that never comes
	ctx, cancel := context.WithTimeout(context.Background(), most)
	defer cancel()
	c := exec.CommandContext(ctx, os.Args[0], append([]string{"replay"}, args...)...)
	c.WaitDelay = time.Second // a server that it left behind has the pipe, too
	c.Env = append(os.Environ(), "TIE_TEST_MAIN=1", "TIE_API_KEY=")
	c.Stdin = strings.NewReader(stdin)
	out, _ := c.CombinedOutput()
	if ctx.Err() != nil {
		t.Fatalf("tie replay %q did not end within %s: it waits for a server that isn't the one it started.  It said:\n%s", args, most, out)
	}
	return c.ProcessState.ExitCode(), string(out)
}

// replayServer answers with *answer, and keeps what it was asked.
type replayServer struct {
	*httptest.Server
	answer string
	status int
	asked  []string
}

func newReplayServer(t *testing.T) *replayServer {
	s := &replayServer{status: 200}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		s.asked = append(s.asked, r.Method+" "+r.URL.Path+" "+r.Header.Get("Authorization")+" "+r.Header.Get("Cache-Control")+" "+string(b))
		w.WriteHeader(s.status)
		io.WriteString(w, s.answer)
	}))
	t.Cleanup(s.Close)
	return s
}

func receiptFor(request string) string {
	h := sha256.Sum256([]byte(request))
	z := strings.Repeat("0", 64)
	return `{"spec":"replay-receipt/0","model":{"name":"m","sha256":"` + z + `"},"engine":{"name":"tie","version":"0.8.6","commit":"c"},"arithmetic":"tie-exact/0.1",` +
		`"mode":"exact","input":{"sha256":"` + hex.EncodeToString(h[:]) + `"},"prompt":{"sha256":"` + z + `","tokens":1},"settings":{"temperature":0.7,"top_p":1,"seed":1,` +
		`"max_tokens":40,"thinking":false,"context":2048,"kv":"f32"},"output":{"sha256":"` + z + `","tokens":2,"finish_reason":"length"},"created":1}`
}

func write(t *testing.T, dir, name, text string) string {
	t.Helper()
	f := filepath.Join(dir, name)
	if err := os.WriteFile(f, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return f
}

// The lines a difference gives, numbers and letters as a receipt has them.
func TestReplaySays(t *testing.T) {
	s, dir := newReplayServer(t), t.TempDir()
	const request = `{"messages":[{"role":"user","content":"Grüße 🙂 \"\\ \u007f"}],"max_tokens":40,"temperature":0.7,"stream":true,"model":"x","n":1,"receipt":true,"n":2}`
	req := write(t, dir, "request.json", request)
	receipt := receiptFor(request)
	for _, c := range []struct {
		what, old, new, now string // old, new: in the receipt at hand; now: in place of old in the server's
		code                int
		want                string
	}{
		{"the same", "", "", "", 0, "MATCH: 2 output tokens"},
		{"arithmetic", "tie-exact/0.1", "tie-exact/0.2", "tie-exact/0.1", 1, "  a version 0.N is from"},
		{"arithmetic of a final release", "tie-exact/0.1", "tie-exact/2", "tie-exact/1", 1, "NO MATCH: arithmetic"},
		{"mode", `"mode":"exact"`, `"mode":"exact"`, `"mode":"fast"`, 1, `NO MATCH: mode: the receipt has "exact", the replay "fast"`},
		{"engine", `"commit":"c"`, `"commit":"c"`, `"commit":"d"`, 1, "replay on the release that made the receipt"},
		{"an engine of one's own", `"version":"0.8.6"`, `"version":"0.8.6+own"`, `"version":"0.8.6"`, 1, "the receipt is from an image whose engine or server somebody compiled, not release 0.8.6's: replay with that image"},
		{"a server with an engine of one's own", `"version":"0.8.6"`, `"version":"0.8.6"`, `"version":"0.8.6+own"`, 1, "The server is an image whose engine or server somebody compiled, not release 0.8.6's"},
		{"model", `"name":"m","sha256":"00`, `"name":"m","sha256":"11`, `"name":"m","sha256":"00`, 1, "not the model file"},
		{"the model's name", `"name":"m"`, `"name":"m"`, `"name":"other"`, 0, "MATCH"},
		{"a cache", `"f32"`, `"f32"`, `"q8"`, 1, "TIE_ENGINE_ARGS=--kv"},
		{"temperature", `"temperature":0.7`, `"temperature":0.7`, `"temperature":0.70000005`, 1, "the receipt has 0.7, the replay 0.70000005"},
		{"whole numbers", `"top_p":1`, `"top_p":1`, `"top_p":1.0`, 0, "MATCH"},
		{"a true for a one", `"top_p":1`, `"top_p":1`, `"top_p":true`, 0, "MATCH"},
		{"small", `"top_p":1`, `"top_p":0.00001`, `"top_p":1.50e-7`, 1, "the receipt has 1e-05, the replay 1.5e-07"},
		{"large", `"top_p":1`, `"top_p":1e16`, `"top_p":123456789012345678.0`, 1, "the receipt has 1e+16, the replay 1.2345678901234568e+17"},
		{"fifteen digits", `"top_p":1`, `"top_p":1e15`, `"top_p":0.0001`, 1, "the receipt has 1000000000000000.0, the replay 0.0001"},
		{"zeros", `"top_p":1`, `"top_p":-0.0`, `"top_p":-0`, 0, "MATCH"},
		{"zeros shown", `"top_p":1`, `"top_p":-0.0`, `"top_p":2`, 1, "the receipt has -0.0, the replay 2"},
		{"too large", `"top_p":1`, `"top_p":1e999`, `"top_p":-1e999`, 1, "the receipt has Infinity, the replay -Infinity"},
		{"too large, both", `"top_p":1`, `"top_p":1e999`, `"top_p":2e999`, 0, "MATCH"},
		{"a seed of 64 bits", `"seed":1`, `"seed":18446744073709551615`, `"seed":18446744073709551614`, 1, "the receipt has 18446744073709551615, the replay 18446744073709551614"},
		{"a seed as a float", `"seed":1`, `"seed":9007199254740993`, `"seed":9007199254740992.0`, 1, "the replay 9007199254740992.0"},
		{"a date only here", `"kv":"f32"`, `"kv":"f32","prompt_date":"2026-12-23"`, `"kv":"f32"`, 1, `settings.prompt_date: the receipt has "2026-12-23", the replay null`},
		{"letters", `"finish_reason":"length"`, `"finish_reason":"\u00fc\ud83d\ude42\"\\\/\n\t\b\f\r\u007f\u0001"`, `"finish_reason":"é"`, 1, `"\u00fc\ud83d\ude42\"\\/\n\t\b\f\r\u007f\u0001", the replay "\u00e9"`},
		{"an object", `"finish_reason":"length"`, `"finish_reason":{"b":[1,{"a":null}],"a":[]}`, `"finish_reason":[true]`, 1, `{"b": [1, {"a": null}], "a": []}, the replay [true]`},
		{"an object in another order", `"finish_reason":"length"`, `"finish_reason":{"b":1,"a":[2]}`, `"finish_reason":{"a":[2.0],"b":1}`, 0, "MATCH"},
		{"no output there", `"output":{`, `"output":{`, `"outputs":{`, 1, "NO MATCH: output.tokens: the receipt has 2, the replay null"},
		{"no engine there", `"engine":{`, `"engine":{`, `"engines":{`, 1, "NO MATCH: engine.name"},
		{"a text only here", `"tokens":2,`, `"tokens":2,"text_sha256":"aa",`, `"tokens":2,`, 0, "MATCH"},
		{"another text", `"tokens":2,`, `"tokens":2,"text_sha256":"aa",`, `"tokens":2,"text_sha256":"bb",`, 1, "NO MATCH: output.text_sha256"},
		{"other calls", `"tokens":2,`, `"tokens":2,"calls_sha256":"aa",`, `"tokens":2,"calls_sha256":"bb",`, 1, "NO MATCH: output.calls_sha256"},
		{"calls only here", `"tokens":2,`, `"tokens":2,"calls_sha256":"aa",`, `"tokens":2,`, 1, "NO MATCH: output.calls_sha256"},
		{"reasoning only there", `"tokens":2,`, `"tokens":2,`, `"tokens":2,"reasoning_sha256":"aa",`, 1, "NO MATCH: output.reasoning_sha256"},
		{"signed", `"created":1`, `"created":1,"signature":{}`, `"created":1`, 0, "does not check the receipt's signature"},
		{"an engine that doesn't know", `"commit":"c"`, `"commit":"unknown"`, `"commit":"unknown"`, 0, "were not compared in full"},
		{"from before a correction", `"version":"0.8.6"`, `"version":"0.8.5"`, `"version":"0.8.6"`, 1, "the output tokens are the same"},
	} {
		at, now := receipt, receipt
		if c.old != "" {
			if !strings.Contains(receipt, c.old) {
				t.Fatalf("%s: nothing to change", c.what)
			}
			at, now = strings.Replace(receipt, c.old, c.new, 1), strings.Replace(receipt, c.old, c.now, 1)
		}
		s.answer, s.asked = `{"receipt":`+now+`}`, nil
		save := filepath.Join(dir, "new.json")
		code, out := replayed(t, "", "--save", save, write(t, dir, "receipt.json", at), "--url", s.URL+"/", req, "--token", "secret")
		if code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q:\n%s", c.what, code, c.code, c.want, out)
		}
		if !strings.HasPrefix(s.asked[0], "POST /v1/chat/completions Bearer secret no-cache {") {
			t.Errorf("%s: asked for %s", c.what, s.asked[0])
		}
		// the receipt saved is the server's
		if b, err := os.ReadFile(save); err != nil || !strings.Contains(string(b), `"replay-receipt/0"`) {
			t.Errorf("%s: saved %v\n%s", c.what, err, b)
		}
	}
	// tokens that differ, before and after the correction
	other := strings.Replace(receipt, `"output":{"sha256":"0`, `"output":{"sha256":"1`, 1)
	for _, c := range [][3]string{{"v0.8.5", "0.8.6", "Replay it on the release that made it, v0.8.5 to be sure"}, {"0.8.6", "0.8.5-3-gabc", "Replay it on that release or a later one to be sure"},
		{"0.8.6", "1.0.0", ""}, {"dev", "0.8.6", ""}} {
		s.answer = `{"receipt":` + strings.Replace(receipt, "0.8.6", c[1], 1) + `}`
		code, out := replayed(t, "", write(t, dir, "receipt.json", strings.Replace(other, "0.8.6", c[0], 1)), req, "--url", s.URL)
		if code != 1 || !strings.Contains(out, "the output tokens are different") || strings.Contains(out, "corrected errors") != (c[2] != "") || !strings.Contains(out, c[2]) {
			t.Errorf("%s: exit %d\n%s", c[0], code, out)
		}
	}
	// a server whose context was full before the answer's end
	answered := func(ctx, prompt, out int, finish string) string {
		return strings.NewReplacer(`"context":2048`, fmt.Sprintf(`"context":%d`, ctx), `"tokens":1}`, fmt.Sprintf(`"tokens":%d}`, prompt), `"tokens":2,`, fmt.Sprintf(`"tokens":%d,`, out),
			`"length"`, `"`+finish+`"`, `"output":{"sha256":"00`, fmt.Sprintf(`"output":{"sha256":"%02d`, out%100)).Replace(receipt)
	}
	for _, c := range []struct {
		what, rec, now string
		says           bool
	}{
		{"full", answered(8192, 2025, 53, "length"), answered(2048, 2025, 24, "length"), true},
		{"full, one token less", answered(8192, 2025, 53, "stop"), answered(2048, 2025, 23, "length"), true},
		{"not full", answered(8192, 2025, 53, "length"), answered(2048, 2025, 22, "length"), false},
		{"as long a context", answered(2048, 2025, 53, "length"), answered(2048, 2025, 24, "length"), false},
		{"it ended by itself", answered(8192, 2025, 53, "length"), answered(2048, 2025, 24, "stop"), false},
		{"more tokens there", answered(8192, 2025, 53, "length"), answered(2048, 2025, 54, "length"), false},
	} {
		s.answer = `{"receipt":` + c.now + `}`
		code, out := replayed(t, "", write(t, dir, "receipt.json", c.rec), req, "--url", s.URL)
		if code != 1 || !strings.Contains(out, "NO MATCH: output.tokens") || strings.Contains(out, "TIE_CTX_LEN=8192") != c.says {
			t.Errorf("%s: exit %d\n%s", c.what, code, out)
		}
	}
	s.answer = `{"receipt":` + answered(2048, 2020, 20, "stop") + `}` // within both contexts: the same answer, and the context isn't compared
	if code, out := replayed(t, "", write(t, dir, "receipt.json", answered(8192, 2020, 20, "stop")), req, "--url", s.URL); code != 0 {
		t.Errorf("a longer context: exit %d\n%s", code, out)
	}
	// a whole answer with calls: their ids are new each time, their names and arguments are not
	withCall := func(id, args string) string {
		return `{"choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[{"id":"` + id +
			`","type":"function","function":{"name":"f","arguments":"` + args + `"}}]}}],"receipt":` + receipt + `}`
	}
	for args, want := range map[string]string{"{}": "MATCH", "{ }": "NO MATCH: tool_calls"} {
		s.answer = withCall("call_2", "{}")
		if code, out := replayed(t, "", write(t, dir, "receipt.json", withCall("call_1", args)), req, "--url", s.URL); (code == 0) != (want == "MATCH") || !strings.HasPrefix(out, want) {
			t.Errorf("calls %s: exit %d\n%s", args, code, out)
		}
	}
	// the receipt from stdin
	s.answer = `{"receipt":` + receipt + `}`
	if code, out := replayed(t, receipt, "-", req, "--url", s.URL); code != 0 {
		t.Errorf("stdin: exit %d\n%s", code, out)
	}
	// another request, byte for byte
	if code, out := replayed(t, "", write(t, dir, "receipt.json", receipt), write(t, dir, "r2.json", request+" "), "--url", s.URL); code != 1 || !strings.HasPrefix(out, "NO MATCH: input.sha256") {
		t.Errorf("another request: exit %d\n%s", code, out)
	}
	if code, out := replayed(t, "", write(t, dir, "receipt.json", strings.Replace(receipt, `"input"`, `"inputs"`, 1)), req, "--url", s.URL); code != 1 || !strings.Contains(out, "the receipt has None") {
		t.Errorf("no request named: exit %d\n%s", code, out)
	}
}

// What the request asked for and the receipt's settings.
func TestReplayNotes(t *testing.T) {
	s, dir := newReplayServer(t), t.TempDir()
	for request, want := range map[string]string{
		`{"temperature":0.69999999}`:       "",
		`{"temperature":0.69}`:             "temperature 0.69, and the answer was made with 0.7",
		`{"temperature":1}`:                "temperature 1, and",
		`{"top_p":1.0000001}`:              "",
		`{"seed":2.0}`:                     "seed 2.0, and the answer was made with 1",
		`{"max_completion_tokens":41}`:     "max_completion_tokens 41, and the answer was made with 40",
		`{"think":true}`:                   "think true, and the answer was made with false",
		`{"think":0}`:                      "",
		`{"think":null}`:                   "",
		`{"prompt_date":"2026-12-23"}`:     `prompt_date "2026-12-23", and the answer was made with null`,
		`{"temperature":"0.7"}`:            `temperature "0.7", and`,
		`{"temperature":5,"max_tokens":3}`: "max_tokens 3, and",
	} {
		receipt := receiptFor(request)
		s.answer = `{"receipt":` + receipt + `}`
		code, out := replayed(t, "", write(t, dir, "receipt.json", receipt), write(t, dir, "request.json", request), "--url", s.URL)
		if code != 0 || strings.Contains(out, "the request asks for") != (want != "") || !strings.Contains(out, want) {
			t.Errorf("%s: exit %d, want %q\n%s", request, code, want, out)
		}
	}
}

// A replay that could not be run is exit 2, never "no match".
func TestReplayNotRun(t *testing.T) {
	s, dir := newReplayServer(t), t.TempDir()
	const request = `{"messages":[]}`
	receipt := receiptFor(request)
	good := `{"receipt":` + receipt + `}`
	listed := receiptFor(`[1]`)
	for _, c := range []struct {
		what, receipt, request, answer string
		status                         int
		args                           []string
		want                           string
	}{
		{"no receipt in it", `{"a":1}`, request, good, 200, nil, "receipt.json holds no receipt"},
		{"a list", `[]`, request, good, 200, nil, "receipt.json holds no receipt"},
		{"another format", strings.Replace(receipt, "receipt/0", "receipt/9", 1), request, good, 200, nil, "receipt format 'replay-receipt/9'; this tool reads 'replay-receipt/0'"},
		{"no seed", strings.Replace(receipt, `"seed":1,`, "", 1), request, good, 200, nil, "the receipt has no settings.seed"},
		{"no JSON", `{"spec":`, request, good, 200, nil, "tie: "},
		{"not UTF-8", "{\"a\":\"\xff\"}", request, good, 200, nil, "tie: "},
		{"a request that is a list", listed, `[1]`, good, 200, nil, "it is no JSON object"},
		{"refused", receipt, request, `{"error":{"code":"receipt_unavailable"}}` + "\n", 400, nil, `the server refused the replay (400): {"error":{"code":"receipt_unavailable"}}`},
		{"an answer without one", receipt, request, `{"choices":[]}`, 200, nil, "the server's answer has no receipt"},
		{"an answer that is a list", receipt, request, `[]`, 200, nil, "the server's answer has no receipt"},
		{"an answer that is no JSON", receipt, request, `<html>`, 200, nil, "tie: "},
		{"nobody there", receipt, request, good, 200, []string{"--url", "http://127.0.0.1:1"}, "tie: http://127.0.0.1:1: "},
		{"no URL", receipt, request, good, 200, []string{"--url", "nowhere"}, "tie: "},
		{"nothing to ask", receipt, request, good, 200, []string{}, "replay needs --url, or --engine and --model"},
		{"both", receipt, request, good, 200, []string{"--url", s.URL, "--engine", "e"}, "give one of them"},
		{"a server for nothing", receipt, request, good, 200, []string{"--server", "s"}, "--server needs --engine"},
	} {
		s.answer, s.status = c.answer, c.status
		args := []string{write(t, dir, "receipt.json", c.receipt), write(t, dir, "request.json", c.request)}
		if c.args == nil {
			c.args = []string{"--url", s.URL}
		}
		args = append(args, c.args...)
		code, out := replayed(t, "", args...)
		if code != 2 || !strings.Contains(out, c.want) || strings.Contains(out, "MATCH") {
			t.Errorf("%s: exit %d, want 2 and %q\n%s", c.what, code, c.want, out)
		}
	}
	for _, args := range [][]string{{}, {"one"}, {"one", "two", "three"}, {"one", "two", "--no-such-option"}} {
		if code, out := replayed(t, "", args...); code != 2 {
			t.Errorf("%q: exit %d\n%s", args, code, out)
		}
	}
}

// --engine: a server of its own, started for the receipt's settings and stopped again.
func TestReplayStartsAServer(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("a shell script stands in for the server")
	}
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("no python3")
	}
	dir := t.TempDir()
	const request = `{"messages":[]}`
	model := write(t, dir, "model.gguf", "weights")
	h := sha256.Sum256([]byte("weights"))
	receipt := strings.Replace(receiptFor(request), strings.Repeat("0", 64), hex.EncodeToString(h[:]), 1)
	// the stand-in writes how it was started, answers, and says when it is told to stop
	server := write(t, dir, "server", "#!"+python+`
import http.server, os, signal, ssl, sys, time
d = os.path.dirname(sys.argv[0])
note = lambda s: open(d + "/log", "a").write(s + "\n")
note(" ".join(a for a in sys.argv[3:]) + " " + os.environ.get("TIE_ENGINE_ARGS", "clean") + ("" if len(os.environ.get("TIE_API_KEY", "")) == 64 else " the user's token"))
if os.path.exists(d + "/broken"):
    sys.exit("  no such engine\n")
def stop(*a):
    note("stopped")
    os._exit(0)
signal.signal(signal.SIGTERM, stop)
signal.alarm(120) # if nobody stops it
start = time.time()
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, b):
        self.send_response(code); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.reply(200 if time.time() - start > 0.3 else 503, b"")
    def do_POST(self):
        if self.headers.get("Authorization") != "Bearer " + os.environ["TIE_API_KEY"] or len(os.environ["TIE_API_KEY"]) != 64: return self.reply(401, b"")
        self.rfile.read(int(self.headers["Content-Length"])); self.reply(200, open(d + "/answer", "rb").read())
host, port = sys.argv[2].split(":")
if os.path.exists(d + "/taken"): # another program has the port, and says yes to everything
    class H(http.server.BaseHTTPRequestHandler):
        def reply(self):
            note("told: " + self.requestline + " " + str(self.headers.get("Authorization")))
            b = open(d + "/answer", "rb").read()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        do_GET = do_POST = reply
        def log_message(self, *a): pass
s = http.server.HTTPServer((host, int(port)), H)
if not os.path.exists(d + "/taken"):
    if os.stat(os.path.dirname(os.environ["TIE_TLS_KEY"])).st_mode & 0o77: note("others can read the key")
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(os.environ["TIE_TLS_CERT"], os.environ["TIE_TLS_KEY"]); s.socket = c.wrap_socket(s.socket, server_side=True)
elif open(d + "/taken").read(): # with a certificate of its own
    c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(d + "/taken"); s.socket = c.wrap_socket(s.socket, server_side=True)
s.serve_forever()
`)
	os.Chmod(server, 0o755)
	write(t, dir, "answer", `{"receipt":`+receipt+`}`)
	args := []string{write(t, dir, "receipt.json", receipt), write(t, dir, "request.json", request), "--server", server, "--engine", model, "--model", model}
	t.Setenv("TIE_ENGINE_ARGS", "--fast")
	t.Setenv("TIE_API_KEY", "secret")
	code, out := replayed(t, "", args...)
	if code != 0 || !strings.HasPrefix(out, "MATCH: 2 output tokens") || strings.Contains(out, "the server's word") {
		t.Errorf("exit %d\n%s", code, out)
	}
	b, _ := os.ReadFile(filepath.Join(dir, "log"))
	if want := fmt.Sprintf("-engine %s -model %s -exact -engine-args --exact --kv f32 clean\nstopped\n", model, model); string(b) != want {
		t.Errorf("the server was started and stopped as\n%s\nwant\n%s", b, want)
	}
	// another program took the port first: it is told nothing, and its answer is no match
	other := httptest.NewUnstartedServer(nil)
	other.StartTLS()
	defer other.Close()
	pk, err := x509.MarshalPKCS8PrivateKey(other.TLS.Certificates[0].PrivateKey)
	if err != nil {
		t.Fatal(err)
	}
	pair := string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: other.Certificate().Raw})) + string(pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: pk}))
	for _, taken := range []string{"", pair} {
		os.Remove(filepath.Join(dir, "log"))
		write(t, dir, "taken", taken)
		code, out := replayed(t, "", append(args, "--token", "mine")...)
		if b, _ := os.ReadFile(filepath.Join(dir, "log")); code != 2 || !strings.Contains(out, "another program on this machine answers at 127.0.0.1:") || strings.Contains(string(b), "told: ") {
			t.Errorf("the port taken: exit %d\n%s\n%s", code, out, b)
		}
	}
	os.Remove(filepath.Join(dir, "taken"))
	// a receipt can come from anybody: its settings are no options for the engine
	args[0] = write(t, dir, "receipt.json", strings.Replace(receipt, `"f32"`, `"f32 --fast"`, 1))
	if code, out := replayed(t, "", args...); code != 2 || !strings.Contains(out, `settings.kv is "f32 --fast": no such cache`) {
		t.Errorf("exit %d\n%s", code, out)
	}
	args[0] = write(t, dir, "receipt.json", receipt)
	if code, out := replayed(t, "", append(args[:4:4], "--engine", "nowhere", "--model", model)...); code != 2 || out != "tie: nowhere not found (make server; make)\n" {
		t.Errorf("exit %d\n%s", code, out)
	}
	write(t, dir, "broken", "")
	if code, out := replayed(t, "", args...); code != 2 || out != "tie: the server stopped: no such engine\n" {
		t.Errorf("exit %d\n%s", code, out)
	}
}

// Two replays at once that choose the same port, and a third whose port another program has: each gets a server of its own.
func TestReplaysAtOnce(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil || runtime.GOOS == "windows" {
		t.Skip("a Python script stands in for the server")
	}
	dir := t.TempDir()
	server := write(t, dir, "server", "#!"+python+`
import http.server, os, signal, ssl, sys
signal.alarm(60)
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self): self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
host, port = sys.argv[2].split(":")
s = http.server.HTTPServer((host, int(port)), H)
c = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); c.load_cert_chain(os.environ["TIE_TLS_CERT"], os.environ["TIE_TLS_KEY"]); s.socket = c.wrap_socket(s.socket, server_side=True)
s.serve_forever()
`)
	os.Chmod(server, 0o755)
	model := write(t, dir, "model.gguf", "weights")
	free := freePort
	defer func() { freePort = free }()
	held, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer held.Close()
	same, err := free()
	if err != nil {
		t.Fatal(err)
	}
	var asked atomic.Int32
	freePort = func() (string, error) { // the first three are told the same as somebody else
		switch asked.Add(1) {
		case 1, 2:
			return same, nil
		case 3:
			return held.Addr().String(), nil
		}
		return free()
	}
	type started struct {
		url  string
		stop func()
		err  error
	}
	got := make(chan started)
	for range 3 {
		go func() {
			a := replayer{server: server, engine: model, model: model}
			url, stop, err := a.local("f32")
			got <- started{url, stop, err}
		}()
	}
	urls := map[string]bool{}
	for range 3 {
		s := <-got
		if s.err != nil {
			t.Error(s.err)
			continue
		}
		defer s.stop()
		urls[s.url] = true
	}
	if len(urls) != 3 || urls["https://"+held.Addr().String()] {
		t.Errorf("three replays at once have the servers %v", urls)
	}
}

// https with a certificate of the server's own, named in SSL_CERT_FILE; a redirect is
// not followed, and the token goes nowhere else.
func TestReplayHTTPS(t *testing.T) {
	const request = `{"messages":[]}`
	receipt, dir := receiptFor(request), t.TempDir()
	ts := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, `{"receipt":`+receipt+`}`) }))
	defer ts.Close()
	args := []string{write(t, dir, "receipt.json", receipt), write(t, dir, "request.json", request), "--url", ts.URL, "--token", "secret"}
	if code, out := replayed(t, "", args...); code != 2 {
		t.Errorf("a certificate nobody vouches for: exit %d\n%s", code, out)
	}
	t.Setenv("SSL_CERT_FILE", write(t, dir, "ca.pem", string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: ts.Certificate().Raw}))))
	if code, out := replayed(t, "", args...); code != 0 {
		t.Errorf("SSL_CERT_FILE: exit %d\n%s", code, out)
	}
	other := newReplayServer(t)
	away := httptest.NewServer(http.RedirectHandler(other.URL, http.StatusTemporaryRedirect))
	defer away.Close()
	args[3] = away.URL
	if code, out := replayed(t, "", args...); code != 2 || !strings.Contains(out, "refused the replay (307)") || len(other.asked) > 0 {
		t.Errorf("a redirect: exit %d\n%s\nasked for %q", code, out, other.asked)
	}
}

// Half a character would be read as the same replacement as any other half.
func TestHalfCharacter(t *testing.T) {
	for text, half := range map[string]bool{
		`"\ud83d\ude42"`: false, `"\\ud83d"`: false, `"\\\ud83d"`: true, `"\ud83d"`: true, `"\ude42\ud83d"`: true,
		`"\ud83dx"`: true, `"\ud83d\n"`: true, `"\ud83d\\ude42"`: true, `"\ud83d\ude42\ude42"`: true, `"\u00e9"`: false, `"\uD83D\uDE42"`: false,
	} {
		if _, err := readJSON([]byte(text)); (err != nil) != half {
			t.Errorf("%s: %v", text, err)
		}
	}
}
