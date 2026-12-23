//go:build tpmsim

package verify

import (
	"strings"
	"testing"

	"llm-asm/server/internal/attest/nitrotest"
)

// The PCR reads and extends against the TCG reference TPM: its SHA-384 bank
// is what the document holds. NV storage and AWS's vendor command stay
// nitrotest's (the reference TPM's NV indices are too small, and it has no
// such command).
func TestSimNitroTPM(t *testing.T) {
	m := &nitrotest.TPM{Signer: nitroSigner(t), Now: nitroNow, Real: openSim(t)}
	nonce := []byte(strings.Repeat("n", 32))
	exp := Expect{Nonce: nonce, nitroRoots: m.Signer.Roots(), Manifest: []byte(snpManifest()), Now: nitroNow, Platforms: []string{"nitrotpm"}}
	for range 2 { // a start, and another on the same TPM
		if r := Verify(nitroEvidence(t, openNitro(t, m, snpFiles(t, "weights")), nonce, nil), exp); !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
	}
}
