package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestLinked: what is in the programs that the images carry, by package, against the lists in
// testdata/linked. A package that comes in unasked, or one that goes, fails here: look at it,
// and then write the lists anew with UPDATE_LINKED=1. The standard library's own internal
// packages aren't listed, they change with Go's version.
//
// The tags are those that the Dockerfile and scripts/gpu/container.sh set.
func TestLinked(t *testing.T) {
	if _, err := exec.LookPath("go"); err != nil {
		t.Skip("no go here")
	}
	never := []string{"expvar", "net/http/pprof", "runtime/pprof", "runtime/trace", "testing", "plugin", "net/rpc", "net/http/cgi", "text/template", "html/template"}
	for _, v := range []struct {
		name, arch, tags, pkg string
		without               []string // files of the server's that this program must not have
	}{
		{"server", "amd64", "nofetch", ".", []string{"fetch.go", "diskfree.go", "attest.go"}},
		{"server", "arm64", "nofetch", ".", []string{"fetch.go", "diskfree.go", "attest.go"}},
		{"server-fetch", "amd64", "", ".", []string{"attest.go"}},
		{"server-fetch", "arm64", "", ".", []string{"attest.go"}},
		{"server-gpu", "amd64", "gpu,nofetch", ".", []string{"fetch.go", "diskfree.go", "attest.go", "systemone.go", "spec.go"}},
		{"server-gpu-fetch", "amd64", "gpu", ".", []string{"attest.go", "systemone.go", "spec.go"}},
		{"server-attest-amd64", "amd64", "nofetch,attest", ".", []string{"fetch.go", "diskfree.go"}},
		{"server-attest-arm64", "arm64", "nofetch,attest,nocvm", ".", []string{"fetch.go", "diskfree.go", "attest_cvm.go", "attest_tdx.go", "attest_google.go"}},
		{"tie", "amd64", "", "./cmd/tie", nil},
		{"tie", "arm64", "", "./cmd/tie", nil},
	} {
		t.Run(v.name+"-"+v.arch, func(t *testing.T) {
			list := func(more ...string) []string {
				c := exec.Command("go", append(append([]string{"list", "-tags", v.tags}, more...), v.pkg)...)
				c.Env = append(os.Environ(), "GOOS=linux", "GOARCH="+v.arch, "CGO_ENABLED=0")
				c.Stderr = os.Stderr
				b, err := c.Output()
				if err != nil {
					t.Fatal(err)
				}
				return strings.Fields(string(b))
			}
			var got []string
			for _, p := range list("-deps") {
				first, _, _ := strings.Cut(p, "/")
				if std := !strings.Contains(first, ".") && first != "llm-asm"; std && (first == "vendor" || slices.Contains(strings.Split(p, "/"), "internal")) {
					continue
				}
				got = append(got, p)
			}
			slices.Sort(got)
			for _, p := range got {
				if slices.Contains(never, p) {
					t.Errorf("%s is in it: no image may have that", p)
				}
			}
			file := filepath.Join("testdata", "linked", v.name+".txt")
			if os.Getenv("UPDATE_LINKED") != "" {
				if err := os.MkdirAll(filepath.Dir(file), 0o755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(file, []byte(strings.Join(got, "\n")+"\n"), 0o644); err != nil {
					t.Fatal(err)
				}
			}
			b, err := os.ReadFile(file)
			if err != nil {
				t.Fatal(err)
			}
			want := strings.Fields(string(b))
			for _, p := range got {
				if !slices.Contains(want, p) {
					t.Errorf("%s is new in it (%s)", p, file)
				}
			}
			for _, p := range want {
				if !slices.Contains(got, p) {
					t.Errorf("%s is no longer in it (%s)", p, file)
				}
			}
			files := list("-f", `{{join .GoFiles " "}}`)
			for _, f := range v.without {
				if slices.Contains(files, f) {
					t.Errorf("%s is compiled into it", f)
				}
			}
		})
	}
}

// The builds set the tags of the list above.
func TestLinkedTags(t *testing.T) {
	for file, want := range map[string][]string{
		"../Dockerfile": {`-tags "nofetch$(cat /tags)"`, "1:arm64) tags=,attest,nocvm ;;", "1:*) tags=,attest ;;",
			"COPY --from=frontend /out/server /server", "COPY --from=frontend-fetch /out/server /server"},
		"../scripts/gpu/container.sh": {"\ntags=gpu\n", `[ -n "$MODEL_URL" ] || tags=gpu,nofetch`, `-tags "$tags"`},
	} {
		b, err := os.ReadFile(file)
		if os.IsNotExist(err) {
			t.Skip("not in a checkout")
		}
		if err != nil {
			t.Fatal(err)
		}
		for _, w := range want {
			if !strings.Contains(string(b), w) {
				t.Errorf("%s has no %q", file, w)
			}
		}
	}
}
