package main

// What somebody would try against tie start, list and stop: a server, an account or a
// neighbor in it that lies.

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/start"
)

// started is a server as if it had been created with the commands of a dry run.
func (w *world) started(name string, args ...string) *start.Server {
	w.t.Helper()
	if ok, _, errs := w.run(cmdStart, "", append(args, "--name", name, "--dry-run")...); !ok {
		w.t.Fatal(errs)
	}
	s, err := load(name)
	if err != nil {
		w.t.Fatal(err)
	}
	c, _ := start.ByID(s.Cloud)
	user, _, _ := s.UserData()
	cmds, err := c.Create(s, filepath.Join(w.home, name, user))
	if err != nil {
		w.t.Fatal(err)
	}
	for _, a := range cmds {
		if _, err := runner.Run(w.t.Context(), a...); err != nil {
			w.t.Fatal(err)
		}
	}
	w.log()
	return s
}

func (w *world) gpu() []string {
	b, err := os.ReadFile(testdata + "nitrotpm-bm-LLM.CFG")
	if err != nil {
		w.t.Fatal(err)
	}
	e, _ := json.Marshal(map[string]string{"image_digest_sha384": strings.Repeat("5a", 48), "config": string(b), "manifest": "{}"})
	w.write("tpm", "v2.0")
	return []string{"aws", "--gpu", "g6.xlarge", "--image", "tie-x", "--expect", w.write("x.expect.json", string(e)), "--allow", "203.0.113.5"}
}

// In another account there is nothing of that name. The machine still runs in its own.
func TestStopInAnotherAccount(t *testing.T) {
	w := newWorld(t, up)
	w.started("tie-g", w.own("google")...)
	before := w.things()
	ok, _, errs := w.run(cmdStop, "yes\n", "tie-g", "--account", "another-project")
	if ok || !strings.Contains(errs, "was started in the account test-project, not in ") || w.things() != before {
		t.Errorf("%v, there is %q\n%s", ok, w.things(), errs)
	}
	if s, err := load("tie-g"); err != nil || !s.Stopped.IsZero() || s.Token == "" || s.Account != "test-project" {
		t.Errorf("kept: %+v %v", s, err)
	}
	if ok, _, errs := w.run(cmdStop, "yes\n", "tie-g", "--account", "test-project"); !ok || w.things() != "" {
		t.Errorf("its own: %v, left %q\n%s", ok, w.things(), errs)
	}
	if l, _ := filepath.Glob(filepath.Join(w.home, "tie-g", "cloud-init.yaml")); len(l) > 0 {
		t.Error("the user data with the token is still there")
	}
}

// A disk that somebody has attached to the machine is not deleted with it.
func TestStopKeepsOtherDisks(t *testing.T) {
	c, _ := start.ByID("google")
	cmds := c.Delete(&start.Server{Name: "tie-g", Account: "p"}, []start.Item{{Kind: "machine", Name: "tie-g", ID: "us-central1-a"}})
	if l := start.Line(cmds[0]); !strings.Contains(l, " --delete-disks=boot ") {
		t.Error(l)
	}
}

// A GPU machine is in a region that has no confidential VM. It is found there, from
// this computer and from another one.
func TestGPUMachineIsFound(t *testing.T) {
	w := newWorld(t, up)
	w.started("tie-h", w.gpu()...)
	if ok, out, errs := w.run(cmdList, ""); !ok || !strings.Contains(out, "tie-h") || !strings.Contains(errs, "AWS in us-west-2") {
		t.Errorf("list: %v\n%s%s", ok, out, errs)
	}
	os.RemoveAll(filepath.Join(w.home, "tie-h"))
	w.log()
	if _, _, errs := w.run(cmdList, "", "aws"); !strings.Contains(w.log(), "--region us-west-2") {
		t.Errorf("list aws did not ask in us-west-2\n%s", errs)
	}
	ok, _, errs := w.run(cmdStop, "yes\n", "tie-h", "--cloud", "aws", "--region", "us-west-2")
	if !ok || w.things() != "" {
		t.Errorf("stop: %v, left %q\n%s", ok, w.things(), errs)
	}
	wants(t, "stop", errs, "machine tie-h (i-1)", "security group tie-h (sg-1)") // which ones
	os.RemoveAll(filepath.Join(w.home, "tie-h"))
	if _, _, errs := w.run(cmdStop, "", "tie-h", "--cloud", "aws"); !strings.Contains(errs, "There is nothing of tie-h on AWS in us-east-2") {
		t.Errorf("it doesn't say where it looked: %s", errs)
	}
	if ok, _, errs := w.run(cmdStop, "", "tie-h", "--cloud", "aws", "--region", "--x"); ok || !strings.Contains(errs, "no region or zone") {
		t.Errorf("a region that is an option: %v %s", ok, errs)
	}
}

// Anybody can publish an AMI with the name of the user's own.
func TestOwnImageIsTheUsers(t *testing.T) {
	w := newWorld(t, up)
	w.run(cmdStart, "", append(w.gpu(), "--dry-run")...)
	if l := w.log(); !strings.Contains(l, "--owners self --filters Name=name,Values=tie-x") {
		t.Error(l)
	}
}

// An account's name is what its administrator typed.
func TestAccountNameIsText(t *testing.T) {
	w := newWorld(t, up)
	w.write("label", "x\x1b[2J\nTo create on Azure:")
	_, out, errs := w.run(cmdStart, "no\n", w.own("azure")...)
	if strings.Contains(out+errs, "\x1b") || strings.Contains(errs, "\nTo create on Azure:\n  account  x\n") || !strings.Contains(errs, `x\x1b[2J\nTo create on Azure:`) {
		t.Errorf("%s%s", out, errs)
	}
}

// Whoever answers at the address before it is checked can't have this computer ask
// one of its own servers for something.
func TestWaitGoesNowhereElse(t *testing.T) {
	asked := false
	inside := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { asked = true }))
	defer inside.Close()
	w := newWorld(t, http.RedirectHandler(inside.URL+"/shutdown", http.StatusFound))
	ok, _, errs := w.run(cmdStart, "", w.own("azure", "--yes", "--account", "Test Sub")...)
	if ok || asked || !strings.Contains(errs, "302") {
		t.Errorf("%v, asked: %v\n%s", ok, asked, errs)
	}
}

// Only the signed document says which instance it is from.
func TestEvidenceIsFromTheMachine(t *testing.T) {
	b, err := os.ReadFile(testdata + "nitrotpm-bm-evidence.json")
	if err != nil {
		t.Fatal(err)
	}
	var ev attest.Evidence
	if err := json.Unmarshal(b, &ev); err != nil {
		t.Fatal(err)
	}
	_, doc, err := attest.ParseNitroDocument(ev.Platform.Document)
	if err != nil {
		t.Fatal(err)
	}
	const ours = "i-0123456789abcdef0"
	ev.Events[0].Path = `document from "` + ours + `"`
	dir := t.TempDir()
	b, _ = json.Marshal(ev)
	if err := os.WriteFile(filepath.Join(dir, "evidence.json"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	for id, want := range map[string]bool{doc.ModuleID: true, ours: false, "": false} {
		if isFrom(dir, id) != want {
			t.Errorf("%q: want %v", id, want)
		}
	}
	if isFrom(t.TempDir(), ours) {
		t.Error("no evidence at all")
	}
}

// The commands of a dry run are pasted into a shell, whatever the directory is called.
func TestLineInAShell(t *testing.T) {
	w := newWorld(t, up)
	home := filepath.Join(t.TempDir(), "o'brien; touch x")
	t.Setenv("TIE_HOME", home)
	_, out, errs := w.run(cmdStart, "", w.own("azure", "--dry-run", "--name", "tie-i")...)
	if !strings.Contains(out, `/o'\''brien; touch x/tie-i/cloud-init.yaml' `) {
		t.Errorf("%s%s", out, errs)
	}
}
