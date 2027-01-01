//go:build unix

// Package access gives a file that takes another one's place no more readers than that one has, and says how much a folder can take.
package access

import (
	"io/fs"
	"os"
	"syscall"
)

// Like gives f, which is about to be renamed to path, the owner, the group and the access bits of the file that is there.  Where
// that can't be done, f is its owner's alone.  Without a file there it gets what the umask leaves.
func Like(f *os.File, path string) error {
	old, err := os.Stat(path)
	if os.IsNotExist(err) {
		mask := syscall.Umask(0o077)
		syscall.Umask(mask)
		return f.Chmod(0o666 &^ fs.FileMode(mask))
	} else if err != nil {
		return err
	}
	now, err := f.Stat()
	if err != nil {
		return err
	}
	a, ok := old.Sys().(*syscall.Stat_t)
	b, ok2 := now.Sys().(*syscall.Stat_t)
	if !ok || !ok2 || listed(path) || (a.Uid != b.Uid || a.Gid != b.Gid) && f.Chown(int(a.Uid), int(a.Gid)) != nil {
		return f.Chmod(old.Mode().Perm() & 0o600)
	}
	return f.Chmod(old.Mode().Perm())
}
