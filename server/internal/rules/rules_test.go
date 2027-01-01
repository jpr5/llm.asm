package rules

import (
	"flag"
	"os"
	"strings"
	"testing"
	"unicode"
)

var write = flag.Bool("write", false, "write shared/tool_rules.inc")

// The images' file is what the compiler makes of tools.rules now.
func TestInclude(t *testing.T) {
	const path = "../../../shared/tool_rules.inc"
	if unicode.Version != "15.0.0" { // (what go.mod's Go has, and so the servers of a release: the file says which characters can be printed)
		t.Skip("this Go has the characters of Unicode " + unicode.Version + ": run it with GOTOOLCHAIN=go1.26.12")
	}
	want := Tools.Include()
	if *write {
		if err := os.WriteFile(path, []byte(want), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	got, err := os.ReadFile(path)
	if err != nil || string(got) != want {
		t.Fatalf("shared/tool_rules.inc isn't what tools.rules says (%v): go test ./internal/rules -write", err)
	}
	t.Logf("%d functions, %d texts, %d bytes for all kinds", len(Tools.Fns), len(Tools.Texts), Tools.Size(Tools.All()))
	for _, g := range Tools.groups {
		t.Logf("%-10s %5d bytes", g.name, Tools.Size(Tools.Kind(g.name)))
	}
}

// Every function is a kind's or everybody's.
func TestKinds(t *testing.T) {
	for i, mask := range Tools.kinds() {
		if mask == 0 {
			t.Errorf("no kind of model needs %s: a group in tools.rules lacks it", Tools.Fns[i].Name)
		}
	}
}

func TestCompileErrors(t *testing.T) {
	for src, want := range map[string]string{
		"fn f() { x = 1 }":                   "line 1: no variable x",
		"fn f() {\n  say 1 + \"a\"\n}":       "line 3: a value of type \"t\" where \"i\" should be",
		"fn f() { g() }":                     "line 1: no function g",
		"fn f() { break }":                   "line 1: break outside a loop",
		"fn f() {":                           "line 1: f has no end",
		"fn f() { }\ngroup a = f, h\n":       "line 2: no function h",
		"const A = b":                        "line 1: b is no constant",
		"fn f() int { return \"no number\"}": "line 1: a value of type \"t\" where \"i\" should be",
	} {
		if _, err := Compile(src); err == nil || !strings.HasSuffix(err.Error(), want) {
			t.Errorf("%q: %v, want %s", src, err, want)
		}
	}
}
