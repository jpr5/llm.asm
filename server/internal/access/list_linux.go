package access

import (
	"errors"
	"syscall"
)

// listed: has the file an access list, or can nobody say?  The access bits don't tell then who may read it.
func listed(path string) bool {
	n, err := syscall.Getxattr(path, "system.posix_acl_access", nil)
	if errors.Is(err, syscall.ENODATA) || errors.Is(err, syscall.ENOTSUP) { // none, or a file system without any
		return false
	}
	return err != nil || n > 0
}
