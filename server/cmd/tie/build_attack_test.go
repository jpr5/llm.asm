package main

import (
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
	"unicode"

	"llm-asm/server/internal/imagebuild"
)

// An address can hold a login or a signature that opens the file. BUILD.JSON is in the
// image, and a server gives it to whoever asks.
func TestBuildKeepsTheAddressSecret(t *testing.T) {
	s := newFakeRegistry(t)
	b := newBuilder(t, s)
	raw := smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 1}).bytes()
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, pw, _ := r.BasicAuth()
		switch {
		case strings.HasSuffix(r.URL.Path, "/elsewhere.gguf"):
			http.Redirect(w, r, "http://127.0.0.1:1/x?sig=5ec7e7", http.StatusFound)
		case pw != "5ec7e7" || r.URL.Query().Get("sig") != "5ec7e7":
			w.WriteHeader(403)
		default:
			w.Write(raw)
		}
	}))
	defer web.Close()
	at := strings.Replace(web.URL, "http://", "http://me:5ec7e7@", 1) + "/a/"
	code, out := b.run(at+"model.gguf?sig=5ec7e7", "--skip-reference", "--sha256", hexSum(raw))
	if code != 0 || !strings.Contains(out, "# downloading "+web.URL+"/a/model.gguf\n") {
		t.Fatalf("exit %d\n%s", code, out)
	}
	manifest, _ := os.ReadFile(filepath.Join(b.dir, "out", "BUILD-server.json"))
	if !strings.Contains(string(manifest), `"file": "model.gguf"`) || !strings.Contains(string(manifest), "tie build ") {
		t.Errorf("BUILD.JSON: %s", manifest)
	}
	said := out + string(manifest)
	for _, name := range []string{"none.gguf?sig=x5ec7e7", "elsewhere.gguf?sig=5ec7e7", "model.gguf?sig=5ec7e7"} { // refused, led on, other bytes
		code, out := b.run(at+name, "--skip-reference", "--sha256", hexSum([]byte("x")))
		if code != 2 {
			t.Errorf("%s: exit %d\n%s", name, code, out)
		}
		said += out
	}
	if strings.Contains(said, "5ec7e7") {
		t.Errorf("the secret of an address:\n%s", said)
	}
}

func TestLargeManifest(t *testing.T) {
	p := write(t, t.TempDir(), "BUILD.JSON", "{}")
	if err := os.Truncate(p, 1<<30); err != nil {
		t.Skip(err)
	}
	if _, err := readManifest(p); err == nil || !strings.Contains(err.Error(), "is no build manifest: 1073741824 bytes") {
		t.Errorf("%v", err)
	}
}

// Any bytes as a model file: an answer or a refusal, for tie check, tie raw-memory and
// the rewriting of a file. The chat templates here are none that would start Python.
func FuzzModelFile(f *testing.F) {
	for _, m := range []*ggufFile{
		smallModel("llama", "<|start_header_id|>", []string{"a", "b"}, []int32{1, 3}),
		smallModel("gemma4", "<|turn><turn|>", []string{"a", "b"}, []int32{1, 4}),
		smallModel("nemotron_h", "<|im_start|><|im_start|>assistant\\n<think></think>", []string{"a", "[PAD1]"}, []int32{1, 5}),
		smallModel("llama", "", []string{"a"}, []int32{1}).set("llama.nextn_predict_layers", 4, uint32(9)).set("general.alignment", 4, uint32(64)),
	} {
		f.Add(m.bytes())
	}
	dir, err := os.MkdirTemp("/dev/shm", "tie-fuzz-") // a disk makes it a hundred times slower
	if err != nil {
		dir = f.TempDir()
	}
	f.Cleanup(func() { os.RemoveAll(dir) })
	acts := func(s string) bool { // on a terminal
		return strings.ContainsFunc(s, func(r rune) bool { return !unicode.IsPrint(r) })
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		if strings.Contains(string(b), "qwen3") { // their unknown templates go to Python
			t.Skip()
		}
		late := time.AfterFunc(10*time.Second, func() { panic("still at it after 10 seconds") })
		defer late.Stop()
		p := filepath.Join(dir, "model.gguf")
		if err := os.WriteFile(p, b, 0o644); err != nil {
			t.Fatal(err)
		}
		r, g, err := imagebuild.Check(p, imagebuild.CheckOptions{Raw: true})
		if err != nil {
			if s := err.Error(); s == "" || acts(strings.ReplaceAll(s, "\n", "")) {
				t.Errorf("%q", s)
			}
			return
		}
		for _, l := range r.Summary("model.gguf") {
			if acts(l) {
				t.Errorf("%q", l)
			}
		}
		r.ReportJSON()
		for _, m := range []string{"arm64", "amd64"} {
			if _, err := g.RawGiB(m); err != nil {
				t.Error(err)
			}
		}
		if err := g.WriteWith(p+".fixed", "tokenizer.chat_template", []byte("<|start_header_id|>")); err != nil {
			return
		}
		if _, err := imagebuild.ReadGGUF(p + ".fixed"); err != nil {
			t.Errorf("the rewritten file: %v", err)
		}
	})
}
