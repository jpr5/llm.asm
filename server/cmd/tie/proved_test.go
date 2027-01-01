package main

import (
	"context"
	"encoding/hex"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/start"
)

// The token and the question go to the server whose evidence has passed, and to the key that it passed with, whatever another
// check writes meanwhile into the files that this one keeps.
func TestTokenGoesToTheProvedKeyOnly(t *testing.T) {
	var got []string
	h := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if a := r.Header.Get("Authorization"); a != "" {
			got = append(got, a)
		}
		io.WriteString(w, `{"choices":[{"message":{"content":"A VM."}}]}`)
	})
	w := newWorld(t, h)
	cl := newClient(true)
	cl.request("GET", serverURL(nil)+"/readyz", "", nil)
	theirs := cl.peer // of the server that answers, which isn't the one that has passed
	s := &start.Server{Name: "tie-p", Cloud: "aws", Region: "us-east-2", Image: "ghcr.io/x/y" + aDigest, Token: "secret", Address: "192.0.2.9"}
	if err := saveServer(s); err != nil {
		t.Fatal(err)
	}
	if dir, err := dirOf(s.Name); err != nil || os.WriteFile(filepath.Join(dir, "BUILD.JSON"), []byte(`{"schema":"tie.build/v1"}`), 0o600) != nil {
		t.Fatal("no BUILD.JSON beside the server's record")
	}
	c, _ := start.ByID("aws")
	defer func(f func([]string, []byte, *[]byte) (bool, error)) { verifyServer = f }(verifyServer)
	for _, x := range []struct {
		what   string
		proved []byte
		ok     bool
		want   string
	}{
		{"another key", []byte(strings.Repeat("k", 32)), true, "TLS key changed"},
		{"no key", nil, true, errNotProved.Error()},
		{"no proof", theirs, false, ""},
		{"the right one", theirs, true, "no second check"},
	} {
		got = nil
		calls := 0
		verifyServer = func(args []string, known []byte, peer *[]byte) (bool, error) {
			if calls++; calls > 1 {
				return false, errors.New("no second check")
			}
			for i, a := range args {
				if a == "--save" { // as another check of the same second would
					if err := os.WriteFile(filepath.Join(args[i+1], "tls-key.hex"), []byte(hex.EncodeToString(theirs)), 0o600); err != nil {
						t.Fatal(err)
					}
				}
				if a == "--token" && args[i+1] != "" {
					t.Errorf("%s: the token goes out before the proof", x.what)
				}
			}
			*peer = x.proved
			return x.ok, nil
		}
		ok, _, errs := w.run(func([]string) (bool, error) { return checkServer(context.Background(), c, s, "") }, "")
		if right := x.want == "no second check"; ok || !strings.Contains(errs, x.want) || right != (len(got) == 1) || !right && len(got) != 0 {
			t.Errorf("%s: %v, the token was sent %d times\n%s", x.what, ok, len(got), errs)
		}
	}
}

// Without a proof there is no way to the token.
func TestNotProvedGetsNothing(t *testing.T) {
	n := 0
	ts := httptest.NewTLSServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { n++ }))
	defer ts.Close()
	key := []byte(strings.Repeat("k", 32))
	https, plain := &start.Server{Token: "secret"}, &start.Server{Token: "secret", Kind: start.NoOS}
	for _, p := range []*proved{nil, {}, {ok: true, key: key}, {s: https}, {s: https, key: key}, {s: https, ok: true}, {s: https, ok: true, key: key[:31]}, {s: plain}, {s: plain, ok: true, key: key}} {
		dir := t.TempDir()
		_, _, e1 := p.ask(context.Background(), nil)
		token, e2 := p.token()
		_, e3 := p.curlConf(dir)
		if l, _ := os.ReadDir(dir); !errors.Is(e1, errNotProved) || !errors.Is(e2, errNotProved) || !errors.Is(e3, errNotProved) || token != "" || len(l) != 0 || n != 0 {
			t.Errorf("%+v: %v, %v, %v, %q", p, e1, e2, e3, token)
		}
	}
	if err := (&proved{s: plain, ok: true}).may(); err != nil { // the user has said --plain-http
		t.Error(err)
	}
}

// Two checks of the same second have a folder each.
func TestOwnFolder(t *testing.T) {
	at := filepath.Join(t.TempDir(), "a", "check-1")
	seen := map[string]bool{}
	for range 5 {
		p, err := ownFolder(at)
		if err != nil || seen[p] {
			t.Fatalf("%s %v", p, err)
		}
		seen[p] = true
	}
}

// Another user of the account makes a machine with the marks of ours, and shows a key of his on its console.  Neither the token
// nor the question goes there, nor is its address or its key kept.
func TestMachineWithOurMarks(t *testing.T) {
	defer func(b []byte) { start.ImagesJSON = b }(start.ImagesJSON)
	start.ImagesJSON = []byte(`{"images":[{"model":"big","kind":"gpu-container","cloud":"aws","image":"ghcr.io/x/big` + aDigest + `","cards":["g6"],"disk_gb":50}]}`)
	tokens := 0
	w := newWorld(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			tokens++
		}
		io.WriteString(w, `{"choices":[{"message":{"content":"A VM."}}]}`)
	}))
	cl := newClient(true)
	cl.request("GET", serverURL(nil)+"/readyz", "", nil)
	console := "[   51.2] tie-tls-key[99]: " + hex.EncodeToString(cl.peer) + "\r\n"
	ours := serverURL
	asked := map[string]bool{}
	serverURL = func(s *start.Server) string { asked[s.Address] = true; return ours(s) }
	w.write("twin", "")
	w.write("console", console)
	args := []string{"aws", "--model", "big", "--no-proof", "--allow", "203.0.113.5", "--yes", "--account", accounts["aws"], "--name", "tie-n"}
	ok, out, errs := w.run(cmdStart, "", args...)
	s, err := load("tie-n")
	if !ok || err != nil || s.Address != "192.0.2.9" || s.Instance != "i-0a0a0a0a" || asked["192.0.2.66"] || tokens != 1 {
		t.Fatalf("%v, the token was sent %d times, asked %v, kept %+v\n%s%s", ok, tokens, asked, s, out, errs)
	}
	// only his console has the key
	w.write("console", "")
	w.write("console-twin", console)
	s.TLSKey = ""
	saveServer(s)
	verify := func(args []string) (bool, error) { return verifyNamed("tie-n", args) }
	if _, _, errs := w.run(verify, ""); !strings.Contains(errs, "shows no key on the machine's console") || tokens != 1 {
		t.Errorf("his console: the token was sent %d times\n%s", tokens, errs)
	}
	// one that an earlier tie started has no id: it isn't guessed, also where there is one machine only
	w.write("console", console)
	for _, twin := range []bool{true, false} {
		if !twin {
			os.Remove(filepath.Join(w.dir, "twin"))
		}
		s.Instance = ""
		saveServer(s)
		if _, _, errs := w.run(verify, ""); !strings.Contains(errs, "tie verify tie-n --instance i-") || tokens != 1 {
			t.Errorf("no id: the token was sent %d times\n%s", tokens, errs)
		}
	}
	for id, want := range map[string]string{"i-1": "that is the id of a machine on aws", "i-0c0c0c0c": "has no address yet"} {
		if _, _, errs := w.run(verify, "", "--instance", id); !strings.Contains(errs, want) || tokens != 1 {
			t.Errorf("%s: the token was sent %d times\n%s", id, tokens, errs)
		}
	}
	w.write("twin", "")
	if _, out, errs := w.run(verify, "", "--instance", "i-0a0a0a0a"); !strings.Contains(out, "A: A VM.") || tokens != 2 {
		t.Errorf("with its id: the token was sent %d times\n%s", tokens, errs)
	}
	if s, _ := load("tie-n"); s.Instance != "i-0a0a0a0a" || s.Address != "192.0.2.9" {
		t.Errorf("kept %+v", s)
	}
	// tie stop deletes ours alone; and none where nothing says which it is
	s, _ = load("tie-n")
	s.Instance = ""
	saveServer(s)
	w.log()
	if _, out, errs := w.run(cmdStop, "", "tie-n", "--dry-run"); !strings.Contains(out, "terminate-instances --instance-ids i-0a0a0a0a") || strings.Contains(out, "i-0b0b0b0b") ||
		!strings.Contains(errs, "the machine i-0b0b0b0b has the marks of tie-n, which others can write too") {
		t.Errorf("stop without an id, by the number that it was launched with:\n%s\n%s", errs, out)
	}
	w.write("launch-token", "another")
	if _, _, errs := w.run(cmdStop, "", "tie-n", "--yes"); strings.Contains(w.log(), "terminate-instances") || !strings.Contains(errs, "aws ec2 terminate-instances --instance-ids i-0a0a0a0a") {
		t.Errorf("stop without an id, and nothing shows which it is:\n%s", errs)
	}
	s.Instance = "i-0a0a0a0a"
	saveServer(s)
	_, _, errs = w.run(cmdStop, "", "tie-n", "--yes")
	if l := w.log(); !strings.Contains(l, "terminate-instances --instance-ids i-0a0a0a0a") || strings.Contains(l, "terminate-instances --instance-ids i-0b0b0b0b") ||
		!strings.Contains(errs, "the machine i-0b0b0b0b has the marks of tie-n, but the one that was made for it is i-0a0a0a0a") {
		t.Errorf("stop:\n%s\n%s", errs, l)
	}
}

// What a machine gets at its first boot, it has before it proves anything.  So there is none for an image that somebody else can put in its place.
func TestImageIsNamedBeforeAnyToken(t *testing.T) {
	w := newWorld(t, up)
	old := w.started("tie-old", w.own("google")...)
	expect := w.gpu()[7]
	other := map[string][]string{
		"a container's tag":        {"google", "--image", "ghcr.io/x/y:1", "--manifest", w.build},
		"no tag":                   {"azure", "--image", "ghcr.io/x/y", "--manifest", w.build},
		"half a digest":            {"aws", "--image", "ghcr.io/x/y@sha256:0a0a", "--manifest", w.build},
		"an AMI's name":            {"aws", "--gpu", "g6.xlarge", "--plain-http", "--image", "tie-x", "--expect", expect},
		"a name and another token": {"google", "--gpu", "g4-standard-48", "--plain-http", "--image", "a-project/an-image", "--expect", expect, "--token-of", "tie-old"},
	}
	w.log()
	for what, args := range other {
		ok, _, errs := w.run(cmdStart, "", append(args, "--allow", "203.0.113.5", "--name", "tie-t", "--dry-run")...)
		if log := w.log(); ok || strings.Contains(log, "create") || strings.Contains(log, "run-instances") || exists(filepath.Join(w.home, "tie-t")) {
			t.Errorf("%s: %v\n%s", what, ok, errs)
		}
		if !strings.Contains(errs, "could be another image by now") && !strings.Contains(errs, "another image by now") && !strings.Contains(errs, "no container image") {
			t.Errorf("%s: it says\n%s", what, errs)
		}
	}
	// and past the command line there is no way to such data either
	for _, s := range []*start.Server{{Image: "x/y:1"}, {Kind: start.GPULinux, Image: "x/y:1"}, {Kind: start.GPU, Cloud: "aws", Own: true, Image: "tie-x"}, {Kind: start.NoOS, Cloud: "google", Own: true, Reused: true, Image: "p/i"}} {
		s.Token = old.Token
		if name, b, err := s.UserData(); err == nil || name != "" || b != nil {
			t.Errorf("%+v: %s", s, b)
		}
	}
	// what names an image so that it stays that image
	for _, s := range []*start.Server{{Cloud: "aws", Image: "x/y" + aDigest, Reused: true}, {Kind: start.GPU, Cloud: "aws", Own: true, Reused: true, Image: "ami-07070707"},
		{Kind: start.GPU, Cloud: "aws", Reused: true, Image: "tie-x"}, {Kind: start.NoOS, Cloud: "google", Own: true, Image: "p/i"}} {
		if err := s.Named(); err != nil {
			t.Error(err)
		}
	}
}

// Each way on which tie sends a token: without encryption it stays here, unless the user has said so.  (.invalid is nobody's name, and
// nobody listens at the first port, so what fails there would have been sent.)
func TestTokenIsNotSentInTheOpen(t *testing.T) {
	w := newWorld(t, up)
	const request = `{"messages":[]}`
	body, receipt := w.write("request.json", request), w.write("receipt.json", receiptFor(request))
	ways := map[string]func(url string, more ...string) error{
		"verify --attest": func(url string, more ...string) error {
			_, err := newClient(true).request("GET", url, "secret", nil)
			if len(more) > 0 {
				cl := newClient(true)
				cl.plain = true
				_, err = cl.request("GET", url, "secret", nil)
			}
			return err
		},
		"verify --url": func(url string, more ...string) error {
			_, err := cmdVerify(append([]string{"--url", url, "--token", "secret"}, more...))
			return err
		},
		"replay --url": func(url string, more ...string) error {
			_, err := cmdReplay(append([]string{receipt, body, "--url", url, "--token", "secret"}, more...))
			return err
		},
	}
	for name, way := range ways {
		for url, held := range map[string]bool{"http://no-host.invalid:1": true, "HTTP://192.0.2.1:1": true, "http://localhost.invalid:1": true, "http://127.0.0.1:1": false, "http://localhost:1": false, "http://[::1]:1": false} {
			if err := way(url); err == nil || strings.Contains(err.Error(), "is plain HTTP") != held {
				t.Errorf("%s, %s: %v", name, url, err)
			}
		}
		if err := way("http://no-host.invalid:1", "--plain-http"); err == nil || strings.Contains(err.Error(), "is plain HTTP") {
			t.Errorf("%s, said so: %v", name, err)
		}
	}
}
