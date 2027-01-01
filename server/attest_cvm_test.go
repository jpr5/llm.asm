//go:build attest && !nocvm

package main

import (
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TIE_ATTEST=1 on a machine with AMD SEV-SNP whose device the container wasn't given: the error names that device, not the TPM.
func TestNoTPM(t *testing.T) {
	root := t.TempDir()
	os.MkdirAll(filepath.Join(root, "sys/class/misc/sev-guest"), 0o755)
	for _, c := range []struct{ platform, root, want string }{
		{"auto", root, "--device /dev/sev-guest"},
		{"auto", t.TempDir(), "open /dev/tpmrm0"},
		{"azure", root, "open /dev/tpmrm0"},
	} {
		err := noTPM(Config{AttestPlatform: c.platform, AttestTPM: "/dev/tpmrm0"}, machine(c.root), fs.ErrNotExist)
		if !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, not %q", c.platform, err, c.want)
		}
	}
}
