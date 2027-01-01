//go:build unix

package access

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

func TestLike(t *testing.T) {
	defer syscall.Umask(syscall.Umask(0o027))
	for _, c := range []struct{ old, want os.FileMode }{{0, 0o640}, {0o600, 0o600}, {0o640, 0o640}, {0o644, 0o644}, {0o400, 0o400}} {
		path := filepath.Join(t.TempDir(), "model")
		if c.old != 0 {
			if err := os.WriteFile(path, nil, 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.Chmod(path, c.old); err != nil {
				t.Fatal(err)
			}
		}
		f, err := os.CreateTemp(filepath.Dir(path), "new")
		if err != nil {
			t.Fatal(err)
		}
		if err := Like(f, path); err != nil {
			t.Fatal(err)
		}
		st, err := f.Stat()
		if err != nil || st.Mode().Perm() != c.want {
			t.Errorf("over %o: %o, not %o %v", c.old, st.Mode().Perm(), c.want, err)
		}
		f.Close()
	}
}
