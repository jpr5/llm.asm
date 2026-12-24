package main

// AMD's revocation list for the chip behind an SEV-SNP report: from AMD when
// --fetch-certs asks for it, or the one kept beside saved evidence.

import (
	"fmt"
	"os"
	"path/filepath"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

// amdFile is where verify --save keeps it, beside evidence.json.
const amdFile = "amd-crl.der"

// amdRevocation fills it in. AMD's service often answers that it was asked too
// much: then the check goes on without the list, and a warning says so.
func amdRevocation(e *verify.Expect, ev *attest.Evidence, dir string, fetch bool) error {
	var err error
	if fetch {
		if e.AMDRevocation, err = verify.FetchAMDRevocation(ev); err != nil {
			fmt.Fprintln(os.Stderr, "tie:", printable(err.Error()))
		}
		return nil
	}
	if ev.Platform == nil || ev.Platform.Type != "sev-snp" && ev.Platform.Type != attest.PlatformAzureSNP {
		return nil
	}
	if f := filepath.Join(dir, amdFile); dir != "" && exists(f) {
		e.AMDRevocation, err = os.ReadFile(f)
	}
	return err
}

// saveAMD keeps the list in dir; without one, a file of an earlier run goes.
func saveAMD(dir string, list []byte) error {
	f := filepath.Join(dir, amdFile)
	if list == nil {
		if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	return os.WriteFile(f, list, 0o644)
}
