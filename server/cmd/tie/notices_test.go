package main

import (
	"io/fs"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// ourFiles are the embedded files that are this project's own work, or licence texts. Any other
// one is somebody else's, and the notice of the program that carries it names it.
var ourFiles = []string{
	"internal/settings/settings.tsv", "exact.version", "cmd/tie/layers.tsv", "cmd/tie-gpu-cc/tie-gpu", "internal/gpucc/card/launch.page", "internal/imagebuild/known/gpu.json",
	"internal/imagebuild/known/licenses/", "internal/imagebuild/parts.json", "internal/start/images.json", "internal/chatform/forms.json", "internal/rules/tools.rules", "internal/modules/modules.tsv", "internal/cards/cards.tsv",
}

// programNotices: the notices (licenses/notices) that go with a program; one that isn't here carries nothing of others.
var programNotices = map[string][]string{
	".":              {"server", "tools", "server-attest", "nvidia-open"},
	"cmd/tie":        {"tie"},
	"cmd/tie-boot":   {"tie"}, // (scripts/gpu/cc-image.sh)
	"cmd/tie-gpu-cc": {"tie"},
}

func TestNoticesNameEmbeddedFiles(t *testing.T) {
	const top = "../../../"
	notice := func(names []string) (s string) {
		for _, n := range names {
			b, err := os.ReadFile(top + "licenses/notices/" + n + ".txt")
			if err != nil {
				t.Fatal(err)
			}
			s += string(b)
		}
		return s
	}
	ours := func(f string) bool {
		return slices.ContainsFunc(ourFiles, func(o string) bool { return f == o || strings.HasSuffix(o, "/") && strings.HasPrefix(f, o) })
	}
	named := func(text, name string) bool {
		return regexp.MustCompile(`(^|[\s(])` + regexp.QuoteMeta(name) + `($|[\s,.;:)])`).MatchString(text)
	}

	cmds, err := filepath.Glob("../*")
	if err != nil || len(cmds) == 0 {
		t.Fatal(err)
	}
	programs := []string{"."}
	for _, c := range cmds {
		programs = append(programs, "cmd/"+filepath.Base(c))
	}
	files := 0
	for _, p := range programs {
		text := notice(programNotices[p])
		c := exec.Command("go", "list", "-e", "-tags", "attest,ccengine", "-deps", "-f",
			`{{$p := .}}{{range .EmbedPatterns}}{{$p.ImportPath}}	{{with $p.Module}}{{.Path}}{{end}}	{{$p.Dir}}	{{.}}{{"\n"}}{{end}}`, "./"+p)
		c.Dir = "../.."
		c.Env = append(os.Environ(), "GOOS=linux", "GOARCH=amd64", "CGO_ENABLED=0")
		out, err := c.Output()
		if err != nil {
			t.Fatal(p, err)
		}
		for l := range strings.Lines(string(out)) {
			x := strings.Split(strings.TrimSpace(l), "\t")
			if len(x) != 4 {
				continue
			}
			pkg, inside := strings.CutPrefix(x[0], "llm-asm/server")
			if !inside { // a module's file is under the module's licence
				if files++; !named(text, x[1]) {
					t.Errorf("%s: %s of the module %s is in it, and its notice %v doesn't name the module", p, x[3], x[1], programNotices[p])
				}
				continue
			}
			found, _ := filepath.Glob(filepath.Join(x[2], x[3]))
			if len(found) == 0 { // (written by the build)
				found = []string{x[3]}
			}
			for _, f := range found {
				f = path.Join(strings.TrimPrefix(pkg, "/"), path.Dir(x[3]), filepath.Base(f))
				if files++; !ours(f) && !named(text, path.Base(f)) {
					t.Errorf("%s: server/%s is in it, and its notice %v doesn't name it (or put it in ourFiles)", p, f, programNotices[p])
				}
			}
		}
	}
	if files < 10 {
		t.Errorf("only %d embedded files found", files)
	}

	// what Rust and the assemblers put in: the session with a GPU in confidential mode has one file.
	// What isn't in the checkout is the build's own (kernels, graph programs).
	text := notice([]string{"gpu-cc-session"})
	embeds := regexp.MustCompile(`(?m)^[^/;#\n]*(?:\binclude_(?:bytes|str)!\s*\(\s*|\bincbin\s+)["']([^"']+)["']`)
	puts, there := map[[2]string]bool{}, map[string]bool{}
	for _, d := range []string{"01-qwen3-inference", "aarch64", "gpu", "shared"} {
		err := filepath.WalkDir(top+d, func(f string, e fs.DirEntry, err error) error {
			if err != nil {
				return err
			}
			if e.IsDir() && slices.Contains([]string{"build", "target", "tests"}, e.Name()) {
				return filepath.SkipDir
			}
			there[e.Name()] = true
			if e.IsDir() || !slices.Contains([]string{".rs", ".s", ".S", ".asm", ".inc"}, filepath.Ext(f)) {
				return nil
			}
			b, err := os.ReadFile(f)
			for _, m := range embeds.FindAllStringSubmatch(string(b), -1) {
				puts[[2]string{strings.TrimPrefix(f, top), path.Base(m[1])}] = true
			}
			return err
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	if !puts[[2]string{"gpu/cc/session/src/spdm.rs", "gb202.der"}] {
		t.Errorf("the file of gpu/cc/session wasn't found among %d", len(puts))
	}
	for p := range puts {
		if there[p[1]] && !(strings.HasPrefix(p[0], "gpu/cc/session/") && named(text, p[1])) {
			t.Errorf("%s puts %s in, and no notice names it", p[0], p[1])
		}
	}
}
