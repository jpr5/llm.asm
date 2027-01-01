//go:build attest

package main

import (
	"fmt"
	"path/filepath"
	"strings"

	"github.com/google/go-tpm/tpm2/transport"
	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

// openNitroTPM: the NitroTPM of an AWS instance. TIE_ATTEST_TPM names the
// kernel's resource manager (/dev/tpmrm0); before Linux 6.3 that does not
// carry AWS's vendor command, which then goes to the device itself
// (/dev/tpm0), if the server may open it.
func openNitroTPM(path string, opt attest.Options) (*attest.Device, error) {
	t, err := linuxtpm.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %v (is NitroTPM on in the AMI: --tpm-support v2.0 --boot-mode uefi?)", path, err)
	}
	return attest.OpenNitroTPM(t, rawTPM(path), opt)
}

// rawTPM opens the device behind a resource manager's path; nil when path is
// not one.
func rawTPM(path string) func() (transport.TPMCloser, error) {
	dir, name := filepath.Split(path)
	n, ok := strings.CutPrefix(name, "tpmrm")
	if !ok {
		return nil
	}
	return func() (transport.TPMCloser, error) { return linuxtpm.Open(dir + "tpm" + n) }
}
