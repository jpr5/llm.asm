package modelparts

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestFilesAndSum(t *testing.T) {
	dir := t.TempDir()
	at := func(i, n int) string { return filepath.Join(dir, fmt.Sprintf("m-%05d-of-%05d.gguf", i, n)) }
	put := func(p, text string) string {
		t.Helper()
		if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	sha := func(s string) string { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
	for i := 1; i <= 4; i++ {
		put(at(i, 4), fmt.Sprint("file ", i))
	}
	table := put(filepath.Join(dir, "table.gguf"), "table")
	put(at(1, 2), "first")
	for _, c := range []struct {
		name, path, table string
		want              []string
		sum               string
	}{
		{"all there", at(1, 4), "", []string{at(1, 4), at(2, 4), at(3, 4), at(4, 4)}, sha(List + sha("file 1") + "\n" + sha("file 2") + "\n" + sha("file 3") + "\n" + sha("file 4") + "\n")},
		{"one of them is the table", at(1, 4), at(4, 4), []string{at(1, 4), at(2, 4), at(3, 4), at(4, 4)}, ""},
		{"a table elsewhere", at(1, 4), table, []string{at(1, 4), at(2, 4), at(3, 4), at(4, 4)}, ""},
		{"a later one named", at(2, 4), "", []string{at(2, 4)}, sha("file 2")},
		{"the others are away", at(1, 2), table, []string{at(1, 2)}, sha("first")},
		{"one of one", at(1, 1), "", []string{at(1, 1)}, ""},
		{"another name", table, "", []string{table}, sha("table")},
		{"no number", "-00001-of-0000x.gguf", "", []string{"-00001-of-0000x.gguf"}, ""},
		{"nothing before it", "00001-of-00004.gguf", "", []string{"00001-of-00004.gguf"}, ""},
		{"too many", at(1, 257), "", []string{at(1, 257)}, ""},
	} {
		if got := Files(c.path, c.table); !slices.Equal(got, c.want) {
			t.Errorf("%s: %q, want %q", c.name, got, c.want)
		}
		if c.sum != "" {
			if got, err := SHA256(c.path, c.table); got != c.sum || err != nil {
				t.Errorf("%s: %s %v, want %s", c.name, got, err, c.sum)
			}
		}
	}
	// the second of two is the table, and named: a model of one file. It isn't named, or is another one: two files
	second := put(at(2, 2), "second")
	if got := Files(at(1, 2), second); len(got) != 1 {
		t.Errorf("a model and its table: %q", got)
	}
	for _, other := range []string{"", table} {
		if got := Files(at(1, 2), other); len(got) != 2 {
			t.Errorf("two files, --ple %q: %q", other, got)
		}
	}
	// every file counts, its place and its absence too
	seen := map[string]string{}
	note := func(what string) {
		s, err := SHA256(at(1, 4), "")
		if err != nil || seen[s] != "" {
			t.Errorf("%s: %s %v, as %s", what, s, err, seen[s])
		}
		seen[s] = what
	}
	note("as it is")
	for i := 1; i <= 4; i++ {
		put(at(i, 4), "changed")
		note(fmt.Sprint("changed ", i))
		put(at(i, 4), fmt.Sprint("file ", i))
	}
	os.Rename(at(2, 4), at(9, 9))
	note("one away")
	os.Rename(at(3, 4), at(2, 4))
	note("another in its place")
	os.Rename(at(2, 4), at(3, 4))
	os.Rename(at(9, 9), at(2, 4))
	os.Chmod(at(3, 4), 0)
	if _, err := SHA256(at(1, 4), ""); err == nil && os.Getuid() != 0 {
		t.Error("a file that can't be read has a sum")
	}
	os.Chmod(at(3, 4), 0o644)
	// the docs' line for a shell (docs/MODELS.md)
	if _, err := exec.LookPath("sha256sum"); err == nil {
		out, err := exec.Command("sh", "-c", "cd "+dir+" && (echo tie-model-files/1; sha256sum m-*-of-00004.gguf | cut -d' ' -f1) | sha256sum").Output()
		if want, _ := SHA256(at(1, 4), ""); err != nil || strings.Fields(string(out))[0] != want {
			t.Errorf("in a shell: %s %v, want %s", out, err, want)
		}
	}
}
