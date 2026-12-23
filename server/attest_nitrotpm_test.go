//go:build attest

package main

import (
	"errors"
	"io"
	"io/fs"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

func TestAttestNitroTPMConfig(t *testing.T) {
	c, _, err := parseConfig([]string{"-attest", "-attest-platform", "nitrotpm"}, io.Discard)
	if err != nil || c.AttestPlatform != attest.PlatformNitroTPM {
		t.Fatalf("%v %q", err, c.AttestPlatform)
	}
	// the device behind the resource manager, for kernels before 6.3
	if rawTPM("/dev/tpm0") != nil {
		t.Error("/dev/tpm0 has a device behind it")
	}
	dir := t.TempDir()
	_, err = rawTPM(dir + "/tpmrm0")()
	var pe *fs.PathError
	if !errors.As(err, &pe) || pe.Path != dir+"/tpm0" {
		t.Errorf("opened %v, want %s/tpm0", err, dir)
	}
	// no TPM: the server does not start, and says what the AMI needs
	c.AttestTPM = dir + "/tpmrm0"
	if _, err := startAttestation(c, nil, nil); err == nil || !strings.Contains(err.Error(), "--tpm-support v2.0") {
		t.Errorf("no TPM: %v", err)
	}
}
