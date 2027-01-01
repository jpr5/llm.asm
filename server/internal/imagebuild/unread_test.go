package imagebuild

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"testing"
)

// What can't be read or asked isn't taken for what isn't there: a login, and whether a checkout has changes.
func TestUnreadIsntMissing(t *testing.T) {
	d := t.TempDir()
	t.Setenv("DOCKER_CONFIG", d)
	t.Setenv("HOME", d)
	t.Setenv("XDG_RUNTIME_DIR", d)
	t.Setenv("REGISTRY_AUTH_FILE", "")
	if user, _, err := storedLogin("ghcr.io"); user != "" || err != nil {
		t.Errorf("no file with logins: %q, %v", user, err)
	}
	if err := os.Mkdir(filepath.Join(d, "config.json"), 0o700); err != nil { // reading it is an error, for root too
		t.Fatal(err)
	}
	if _, _, err := storedLogin("ghcr.io"); err == nil {
		t.Error("a file with logins that can't be read is taken for none")
	}

	root := t.TempDir()
	run := func(args ...string) {
		t.Helper()
		if b, err := exec.Command("git", append([]string{"-C", root, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"}, args...)...).CombinedOutput(); err != nil {
			t.Fatalf("git %v: %v %s", args, err, b)
		}
	}
	if got := revision(root); got != "" {
		t.Errorf("a folder without a commit: %q", got)
	}
	run("init", "-q")
	if err := os.WriteFile(filepath.Join(root, "f"), []byte("1"), 0o600); err != nil {
		t.Fatal(err)
	}
	run("add", "f")
	run("commit", "-q", "-m", "one")
	clean, dirty := regexp.MustCompile("^[0-9a-f]{40}$"), regexp.MustCompile("^[0-9a-f]{40}-dirty$")
	if got := revision(root); !clean.MatchString(got) {
		t.Errorf("a clean checkout: %q", got)
	}
	if err := os.WriteFile(filepath.Join(root, ".git", "index"), []byte("no index"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := revision(root); !dirty.MatchString(got) {
		t.Errorf("git can't say whether there are changes, and the checkout counts as clean: %q", got)
	}
}
