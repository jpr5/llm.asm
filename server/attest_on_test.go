//go:build attest

package main

import (
	"io"
	"testing"

	"llm-asm/server/internal/attest"
)

// auth.go has the nonce's length by itself.
func TestNonceLength(t *testing.T) {
	if minNonce != attest.MinNonce || maxNonce != attest.MaxNonce {
		t.Errorf("%d to %d, internal/attest has %d to %d", minNonce, maxNonce, attest.MinNonce, attest.MaxNonce)
	}
}

func TestAttestConfigEnv(t *testing.T) {
	t.Setenv("TIE_ATTEST", "1")
	t.Setenv("TIE_ATTEST_PCR", "14")
	t.Setenv("TIE_ATTEST_PLATFORM", "sev-snp")
	c, _, err := parseConfig(nil, io.Discard)
	if err != nil || !c.Attest || c.AttestPCR != 14 || c.AttestPlatform != "sev-snp" {
		t.Fatalf("env: %v %+v", err, c)
	}
}
