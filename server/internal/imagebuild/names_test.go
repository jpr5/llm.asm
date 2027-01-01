package imagebuild

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"llm-asm/server/internal/modelcrc"
)

// The name of a model goes into LLM.CFG, a line for each setting, into tags, files' names and labels: no character of it begins another
// line or another setting.  Each one is either refused, or stands in LLM.CFG as it was given.
func TestNoNameBecomesASetting(t *testing.T) {
	license := filepath.Join(t.TempDir(), "l")
	if err := os.WriteFile(license, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	config := func(name string) []string {
		b := &Build{Name: name, report: &Report{}}
		return strings.Split(string(b.rawConfig("amd64", "8080", strings.Repeat("0", 64), &modelcrc.Sidecar{}, &Parts{Version: "1.2.3"})), "\n")
	}
	plain := config("axb")
	taken := 0
	try := func(c string) {
		b := &Build{Name: "a" + c + "b", License: license, Base: "o/m", Platforms: []string{"linux/amd64"}}
		if err := b.prepare(); err != nil {
			if !strings.Contains(err.Error(), "--name") {
				t.Fatalf("%q: this test shows nothing: %v", c, err)
			}
			return
		}
		taken++
		got := config(b.Name)
		if len(got) != len(plain) {
			t.Errorf("%q: LLM.CFG has %d lines and not %d", c, len(got), len(plain))
			return
		}
		for i := range got {
			if want := strings.ReplaceAll(plain[i], "axb", b.Name); got[i] != want {
				t.Errorf("%q: %q, want %q", c, got[i], want)
			}
		}
		if strings.ContainsAny(c, " \t\r\n=$%\\\"'`&|;<>()#*?!") {
			t.Errorf("%q is taken", c)
		}
	}
	for c := range 256 {
		try(string([]byte{byte(c)}))
	}
	for _, c := range []string{"\u0085", "\u2028", "\u00e9", "\r\n", "$(x)", "${x}", "%n", "../"} {
		try(c)
	}
	if taken != 26+10+3 {
		t.Errorf("%d characters are taken: letters, digits and . _ - are %d", taken, 26+10+3)
	}
	// and of the others that stand in a setting: the repository and the commit
	for c := range 256 {
		for _, base := range []string{fmt.Sprintf("o/a%cb", c), fmt.Sprintf("o/m@0123%cabc", c)} {
			b := &Build{Name: "a", License: license, Base: base, Platforms: []string{"linux/amd64"}}
			if b.prepare() == nil && strings.ContainsAny(string(rune(c)), " \t\r\n=$%\\\"'`&|;<>()#*?!") {
				t.Errorf("--base %q is taken", base)
			}
		}
	}
}
