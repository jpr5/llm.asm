package settings

import (
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// TestTable: every setting reaches whoever asks for it by its name, and by no other.
func TestTable(t *testing.T) {
	if len(names) < 150 {
		t.Fatalf("%d settings", len(names))
	}
	rows := 0
	for l := range strings.Lines(table) {
		if l[0] == '#' {
			continue
		}
		rows++
		f := strings.Split(strings.TrimSuffix(l, "\n"), "\t")
		if len(f) != 3 || !regexp.MustCompile(`^TIE_[A-Z][A-Z0-9_]*$`).MatchString(f[0]) || len(f[2]) < 5 {
			t.Errorf("a line of settings.tsv: %q", l)
		}
	}
	if rows != len(names) {
		t.Errorf("%d lines and %d names: one is there twice", rows, len(names))
	}
	for n := range names {
		t.Run(n, func(t *testing.T) {
			bare := strings.TrimPrefix(n, "TIE_")
			t.Setenv(n, "")
			os.Unsetenv(n)
			t.Setenv(bare, "bare")
			if v, ok := Lookup(n); ok || v != "" || Get(n) != "" {
				t.Errorf("%s alone gives %s=%q", bare, n, v)
			}
			if Set(n, "x"); Get(n) != "x" {
				t.Errorf("set to x: %q", Get(n))
			}
			if s := Unknown([]string{n + "=x"}); (s != "") != (names[n][0] == "cfg" && !theirs(n)) { // (a key of LLM.CFG alone does nothing here)
				t.Errorf("%s: %q", n, s)
			}
			s := Unknown([]string{n + "X=the-secret"})
			if !strings.Contains(s, n+"X") || strings.Contains(s, "the-secret") {
				t.Errorf("%sX: %q", n, s)
			}
			to := Scripts([]string{n + "=x"})
			if got := slices.Contains(to, bare+"=x"); got != slices.Contains(names[n], "scripts") || !slices.Contains(to, n+"=x") {
				t.Errorf("for the scripts: %q", to)
			}
		})
	}
}

func TestUnknown(t *testing.T) {
	if s := Unknown([]string{"PATH=/bin", "NOT_OURS=4", "TIE_SERVICE_HOST=10.0.0.1", "TIE_PORT=tcp://10.0.0.1:80", "TIE_WEB_PORT_80_TCP_ADDR=10.0.0.1", "TIE_SERVICE_PORT_HTTP=80", "TIE_TEST_MAIN=1"}); s != "" {
		t.Error(s)
	}
	s := Unknown([]string{"TIE_SLOT=4", "TIE_API_KYE=the-secret", "TIE_\n\x1b[2Jx=1", "TIE_" + strings.Repeat("A", 5000) + "=1"})
	if !strings.Contains(s, "TIE_API_KYE, TIE_SLOT") || strings.ContainsAny(s, "\n\x1b") || strings.Contains(s, "secret") || len(s) > 400 {
		t.Errorf("%q", s)
	}
	defer func() {
		if recover() == nil {
			t.Error("a name that the table hasn't got is asked for")
		}
	}()
	Get("TIE_SLOT")
}
