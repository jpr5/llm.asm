package gpucctest

import (
	"os"
	"testing"
)

// SocketDir is a folder of the test for unix sockets. A socket's path has 107 bytes at most,
// and t.TempDir's has the test's name in it, and TMPDIR.
func SocketDir(t testing.TB) string {
	t.Helper()
	d, err := os.MkdirTemp("/tmp", "tie")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(d) })
	return d
}
