package main

import (
	"bytes"
	"crypto/md5"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
)

// standInDocker serves one image from a folder, and runs its engine as `docker run` would.
const standInDocker = `#!/bin/sh
d=$(dirname "$0")/image
case "$1" in
create) [ "$2" != gone ] || { echo "no such image" >&2; exit 125; }; echo cid ;;
cp) f="$d/$(basename "$2")"; [ -e "$f" ] || [ -L "$f" ] || { echo "no such file" >&2; exit 1; }; cp -P "$f" "$3" ;;
image) cat "$d/labels" ;;
run) for a; do case $a in *:/o/raw.logits) o=${a%/raw.logits:/o/raw.logits} ;; esac; done
	[ ! -e "$d/broken" ] || { printf 'broken\033[2J\n' >&2; exit 2; }
	case "$*" in *--raw*) printf logits > "$o/raw.logits"; echo "PROMPT_TOKENS:1,2" >&2; echo "GEN_TOKENS:3,4" >&2; echo raw ;; *) cat "$d/chat" ;; esac ;;
rm) ;;
*) exit 1 ;;
esac
`

// The server can be anybody's: it can't lead the token on to another one, or to one on this computer.
func TestVerifyFollowsNoRedirect(t *testing.T) {
	asked := make(chan string, 9)
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { asked <- r.Header.Get("Authorization") }))
	defer other.Close()
	for _, status := range []int{301, 302, 303, 307, 308} {
		s := httptest.NewServer(http.RedirectHandler(other.URL+"/x", status))
		code, out := runTie(t, "verify", "--url", s.URL, "--token", "secret")
		s.Close()
		if code != 2 || !strings.Contains(out, "redirects") || strings.Contains(out, "secret") || len(asked) != 0 {
			t.Errorf("%d: exit %d, asked elsewhere %d times\n%s", status, code, len(asked), out)
		}
	}
}

// A server without a proof says so, and that is a no: not a proof, nor a check that couldn't run.
func TestVerifyNoProof(t *testing.T) {
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		io.WriteString(w, `{"error":{"code":"no_proof","message":"NO PROOF: a reason\u001b[2J"}}`)
	}))
	defer s.Close()
	code, out := runTie(t, "verify", "--attest", s.URL)
	if code != 1 || !strings.Contains(out, "FAIL the server gives a proof: NO PROOF") || !strings.Contains(out, `a reason\x1b[2J`) || !strings.HasSuffix(out, "NOT verified\n") {
		t.Errorf("exit %d\n%s", code, out)
	}
}

func TestVerify(t *testing.T) {
	dir := t.TempDir()
	image := filepath.Join(dir, "image")
	os.Mkdir(image, 0o755)
	if err := os.WriteFile(filepath.Join(dir, "docker"), []byte(standInDocker), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	model, other := write(t, dir, "weights.gguf", "weights"), write(t, dir, "other.gguf", "others")
	reference := fmt.Sprintf(`"reference":{"platform":"linux/amd64","engine_sha256":%q,"raw":{"tokens":[3,4],"logits_md5":"%x","stdout_sha256":%q},`+
		`"chat":{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":32,"text":"Grüße 'x'"}}`, hexSum([]byte("engine")), md5.Sum([]byte("logits")), hexSum([]byte("raw\n")))
	manifest := fmt.Sprintf(`{"schema":"tie-build/v1","n":1.0,"model":{"sha256":%q},%s}`, hexSum([]byte("weights")), reference)
	good := write(t, dir, "BUILD.JSON", strings.Replace(manifest, "1.0", "1", 1))
	zeros := strings.Repeat("0", 64)
	one, some := `,"steering":{"sha256":"`+zeros+`","alpha":1.5}`, `,"steering":{"default":"a","files":[{"name":"a","sha256":"`+zeros+`"}]}`
	var mu sync.Mutex // the server reads and writes these while the test does
	served, answer, asked, steering := manifest, "", "", ""
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		mu.Lock()
		defer mu.Unlock()
		asked += r.Method + " " + r.URL.Path + " " + r.Header.Get("Authorization") + " " + string(b) + "\n"
		if r.URL.Path == "/v1/build" {
			io.WriteString(w, served)
			return
		}
		if r.URL.Path == "/v1/models" {
			fmt.Fprintf(w, `{"data":[{"id":"x"%s}]}`, steering)
			return
		}
		x, _ := json.Marshal(answer)
		if strings.Contains(string(b), `"steering": "none"`) {
			x, _ = json.Marshal("Grüße 'x'")
		}
		fmt.Fprintf(w, `{"choices":[{"message":{"content":%s}}]}`, x)
	}))
	defer s.Close()
	put := func(name, text string) { write(t, image, name, text) }
	reset := func() {
		served, answer, steering = manifest, "Grüße 'x'", ""
		os.RemoveAll(image)
		os.Mkdir(image, 0o755)
		put("BUILD.JSON", manifest)
		put("labels", fmt.Sprintf(`{"a":"b","x.build.manifest.sha256":%q}`, hexSum([]byte(manifest))))
		put("asm-llm", "engine")
		put("model.asmbin", "weights")
		put("chat", "Grüße 'x'\n")
	}
	none := write(t, dir, "none.json", `{"model":{}}`)
	for _, c := range []struct {
		what   string
		change func()
		args   []string
		code   int
		want   string
	}{
		{"a file", nil, []string{"--model", model, "--manifest", good}, 0, "ok   " + model + ": sha256 equals the manifest's\n"},
		{"another file", nil, []string{"--manifest", good, "--model", other}, 1, "FAIL " + other},
		{"a file alone", nil, []string{"--model", model}, 2, "--model needs --manifest"},
		{"a server", nil, []string{"--url", s.URL + "/", "--manifest", good}, 0, `chat answer equals the reference (exact mode): "Grüße 'x'"`},
		{"a server by its own word", nil, []string{"--url", s.URL}, 0, "note: the manifest is the server's own"},
		{"a server and a file", nil, []string{"--url", s.URL, "--model", other}, 1, "FAIL " + other},
		{"another manifest", func() { served = strings.Replace(manifest, "1.0", "2", 1) }, []string{"--url", s.URL, "--manifest", good}, 1, "FAIL the served manifest equals"},
		{"another schema", func() { served = strings.Replace(manifest, "tie-build/v1", "x", 1) }, []string{"--url", s.URL}, 1, "FAIL GET /v1/build: schema x\n"},
		{"no schema", func() { served = `{}` }, []string{"--url", s.URL}, 1, "FAIL GET /v1/build: schema None\n"},
		{"another answer", func() { answer = strings.Repeat("é\n\x1b", 60) }, []string{"--url", s.URL}, 1, "a server not in exact mode answers otherwise"},
		{"a server that steers", func() { answer, steering = "other", one }, []string{"--url", s.URL}, 1, "FAIL the model is STEERED, and you haven't said that you expect that"},
		{"a server that steers as its manifest says", func() {
			answer, steering = "other", one
			served = strings.Replace(manifest, `"n":1.0`, one[1:], 1)
		}, []string{"--url", s.URL}, 1, "--steer-sha256 " + zeros},
		{"a server that steers as expected", func() { answer, steering = "other", one }, []string{"--url", s.URL, "--steer-sha256", zeros, "--steer-alpha", "1.5"}, 0, "the answer was NOT compared"},
		{"a server that steers more", func() { answer, steering = "other", one }, []string{"--url", s.URL, "--steer-sha256", zeros, "--steer-alpha", "1"}, 1, "FAIL the server names the steering file that you expect"},
		{"a server that steers with another file", func() { answer, steering = "other", one }, []string{"--url", s.URL, "--steer-sha256", strings.Repeat("1", 64)}, 1, "FAIL the server names the steering file that you expect"},
		{"a server that doesn't steer", nil, []string{"--url", s.URL, "--steer-sha256", zeros}, 1, "FAIL the server names the steering file that you expect"},
		{"a server whose requests choose", func() { answer, steering = "other", some }, []string{"--url", s.URL}, 0, `chat answer equals the reference (exact mode): "Grüße 'x'"`},
		{"a server whose requests choose the expected one", func() { answer, steering = "other", some }, []string{"--url", s.URL, "--steer-sha256", zeros}, 0, "ok   the server names the steering file that you expect"},
		{"steering, and nothing that is", nil, []string{"--image", "x", "--steer-sha256", zeros}, 2, "--steer-sha256 needs --attest URL or --receipt FILE or --url: nothing here checks it"},
		{"a server of one's own", func() {
			served = strings.Replace(manifest, `"n":1.0`, `"engine":{"version":"9.8.7+own","own":{"server linux/amd64":"abcd"}}`, 1)
		}, []string{"--url", s.URL}, 0, "note: the server (linux/amd64) is NOT release 9.8.7's: whoever built this put in a program of their own, sha256 abcd\n"},
		{"an engine of one's own", func() {
			m := strings.Replace(manifest, `"n":1.0`, `"engine":{"version":"9.8.7+own","own":{"engine linux/amd64":"abcd"}}`, 1)
			put("BUILD.JSON", m)
			put("labels", fmt.Sprintf(`{"x.build.manifest.sha256":%q}`, hexSum([]byte(m))))
		}, []string{"--image", "x"}, 0, "note: the engine (linux/amd64) is NOT release 9.8.7's: whoever built this put in a program of their own, sha256 abcd\n"},
		{"an image", nil, []string{"--image", "x"}, 0, "ok   engine binary is the one the reference was recorded with"},
		{"an image and its manifest", nil, []string{"--image", "x", "--manifest", good, "--rerun"}, 0, "ok   re-run on linux/amd64: chat text identical"},
		{"an image and another manifest", nil, []string{"--image", "x", "--manifest", none}, 1, "FAIL /licenses/BUILD.JSON equals"},
		{"the other platform", nil, []string{"--image", "x", "--platform", "linux/arm64", "--rerun"}, 0, "note: the engine binary was not compared: the manifest's is for linux/amd64"},
		{"another model", func() { put("model.asmbin", "others") }, []string{"--image", "x"}, 1, "FAIL model file in the image"},
		{"another engine", func() { put("asm-llm", "another") }, []string{"--image", "x"}, 1, "FAIL engine binary"},
		{"another engine, which isn't run", func() { put("asm-llm", "another"); put("broken", "") }, []string{"--image", "x", "--manifest", good, "--rerun"}, 1, "NOT RUN: --rerun: the engine is another one than the manifest's"},
		{"another label", func() { put("labels", `{"x.build.manifest.sha256":"aa"}`) }, []string{"--image", "x"}, 1, "FAIL label build.manifest.sha256"},
		{"no labels", func() { put("labels", "null") }, []string{"--image", "x"}, 1, "FAIL label build.manifest.sha256"},
		{"another chat", func() { put("chat", "Hi\n") }, []string{"--image", "x", "--rerun"}, 1, "FAIL re-run on linux/amd64: chat text identical"},
		{"no manifest inside", func() { os.Remove(image + "/BUILD.JSON") }, []string{"--image", "x", "--manifest", good}, 0, "note: x has no build manifest; checking it against"},
		{"no manifest at all", func() { os.Remove(image + "/BUILD.JSON") }, []string{"--image", "x"}, 2, "x has no /licenses/BUILD.JSON: give --manifest"},
		{"no model inside", func() {
			m := strings.Replace(manifest, `"model":{`, `"model":{"url":"https://x",`, 1)
			put("BUILD.JSON", m)
			put("labels", fmt.Sprintf(`{"x.build.manifest.sha256":%q}`, hexSum([]byte(m))))
			os.Remove(image + "/model.asmbin")
		}, []string{"--image", "x", "--rerun"}, 3, "NOT RUN: --rerun: the image has no model file in it"},
		{"no such image", nil, []string{"--image", "gone"}, 2, "docker create failed (exit 125): no such image"},
		{"nothing for the platform", nil, []string{"--url", s.URL, "--platform", "linux/amd64"}, 2, "--platform needs --image: nothing here checks it"},
		{"nothing to run again", nil, []string{"--model", model, "--manifest", good, "--rerun"}, 2, "--rerun needs --image: nothing here checks it"},
		{"an option of attestation's", nil, []string{"--model", model, "--pcr", "4=aa"}, 2, "--pcr needs --attest URL or --receipt FILE: nothing here checks it"},
		{"two things to check", nil, []string{"--attest", s.URL, "--url", s.URL, "--image", "x"}, 2, "give --attest alone: it does not check --url or --image"},
		{"a receipt and a server", nil, []string{"--receipt", good, "--url", s.URL}, 2, "give --receipt alone: it does not check --url"},
	} {
		mu.Lock()
		if reset(); c.change != nil {
			c.change()
		}
		asked = ""
		mu.Unlock()
		code, out := runTie(t, append([]string{"verify", "--token", "secret"}, c.args...)...)
		if code != c.code || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %d and %q\n%s", c.what, code, c.code, c.want, out)
		}
		mu.Lock()
		asked := asked
		mu.Unlock()
		if asked != "" && !strings.HasPrefix(asked, "GET /v1/build Bearer secret ") {
			t.Errorf("%s: asked\n%s", c.what, asked)
		}
	}

	// what stops it
	for _, c := range []struct {
		what   string
		change func()
		args   []string
		want   string
	}{
		{"nobody there", nil, []string{"--url", "http://127.0.0.1:1"}, "tie: "},
		{"no JSON", func() { served = "<html>" }, []string{"--url", s.URL}, "the answer is no JSON object"},
		{"a link to a file of this computer", func() {
			os.Remove(image + "/asm-llm")
			os.Symlink(model, image+"/asm-llm")
		}, []string{"--image", "x"}, "/asm-llm in x is no file"},
		{"an engine that breaks", func() { put("broken", "") }, []string{"--image", "x", "--rerun"}, "the engine refused the model (exit 2):\nbroken\\x1b[2J\n"},
	} {
		mu.Lock()
		if reset(); c.change != nil {
			c.change()
		}
		mu.Unlock()
		x := exec.Command(os.Args[0], append([]string{"verify"}, c.args...)...)
		x.Env = append(os.Environ(), "TIE_TEST_MAIN=1")
		if out, _ := x.CombinedOutput(); x.ProcessState.ExitCode() != 2 || !strings.Contains(string(out), c.want) || strings.Contains(string(out), "\x1b") {
			t.Errorf("%s: exit %d\n%q", c.what, x.ProcessState.ExitCode(), out)
		}
	}
}

// A no-OS image gives evidence for a receipt only with the token. tie start sends it to the key that
// has just passed: that server gets it once, and one with another key gets nothing.
func TestVerifyWithAKnownKey(t *testing.T) {
	var got []string
	s := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = append(got, r.Header.Get("Authorization"))
		if r.Header.Get("Authorization") != "Bearer secret" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		io.WriteString(w, "no evidence")
	}))
	defer s.Close()
	cl := newClient(true)
	if _, err := cl.request("GET", s.URL, "secret", nil); err != nil {
		t.Fatal(err)
	}
	args := []string{"--attest", s.URL, "--insecure-tls", "--token", "", "--token", "secret"}
	got = nil
	if _, err := verifyWith(args, cl.peer); err == nil || !strings.Contains(err.Error(), "evidence:") || len(got) != 1 || got[0] != "Bearer secret" {
		t.Errorf("the key that passed: %v, it got %q", err, got)
	}
	got = nil
	if _, err := verifyWith(args, bytes.Repeat([]byte{1}, 32)); err == nil || !strings.Contains(err.Error(), "TLS key changed") || len(got) != 0 {
		t.Errorf("another key: %v, it got %q", err, got)
	}
	got = nil
	known := append(slices.Clone(args), "--tls-key", hex.EncodeToString(cl.peer))
	if _, err := verifyWith(known, nil); err == nil || !strings.Contains(err.Error(), "evidence:") || len(got) != 1 || got[0] != "Bearer secret" {
		t.Errorf("the key given: %v, it got %q", err, got)
	}
	// a key that nobody knows never gets the token
	for _, more := range [][]string{nil, {"--machine-id", "i-1"}} {
		got = nil
		_, err := verifyWith(append(slices.Clone(args), more...), nil)
		if err == nil || !strings.Contains(err.Error(), "The token was not sent") || slices.ContainsFunc(got, func(a string) bool { return a != "" }) {
			t.Errorf("%q: %v, it got %q", more, err, got)
		}
	}
}

// A receipt without a signature takes evidence that only the token opens. A server whose own evidence has
// passed gets it, and one whose evidence doesn't pass, or that isn't the machine that was named, doesn't.
func TestTokenAfterThePass(t *testing.T) {
	raw, err := os.ReadFile(testdata + "nitrotpm-evidence.json")
	if err != nil {
		t.Fatal(err)
	}
	var sent []string
	s := httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		a := r.Header.Get("Authorization")
		sent = append(sent, a)
		if a == "" && r.URL.Query().Has("receipt") {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Write(raw) // genuine, and somebody else's: made for another nonce, with another key
	}))
	defer s.Close()
	rec := filepath.Join(t.TempDir(), "receipt.json")
	os.WriteFile(rec, []byte(receiptFor("{}")), 0o644)
	_, err = verifyWith([]string{"--attest", s.URL, "--insecure-tls", "--token", "secret", "--receipt", rec, "--attest-platform", "nitrotpm", "--machine-id", "i-1"}, nil)
	if err == nil || !strings.Contains(err.Error(), "its evidence doesn't pass") || len(sent) != 2 || sent[0]+sent[1] != "" {
		t.Errorf("%v, it got %q", err, sent)
	}
}
