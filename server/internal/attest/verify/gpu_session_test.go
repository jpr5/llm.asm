package verify

import (
	"bytes"
	"crypto/sha512"
	"slices"
	"strings"
	"testing"
	"time"

	"crypto/ecdsa"
	"math/big"

	"llm-asm/server/internal/attest"
)

// The certificates of a real RTX PRO 6000 Blackwell, as it sends them when a
// session is opened, and its report under the key that they give.
func TestSessionKey(t *testing.T) {
	rep, nonce := nvidiaSample(t, "google-g4-gpu.json")
	var certs [][]byte
	for _, c := range pemBlocks(rep.Chain)[:2] {
		certs = append(certs, c.Raw)
	}
	slices.Reverse(certs)
	key, chain, err := SessionKey(certs, time.Time{})
	if err != nil {
		t.Fatal(err)
	}
	n := len(rep.Report) - spdmSignatureSize
	h := sha512.Sum384(rep.Report[:n])
	if !ecdsa.Verify(key, h[:], new(big.Int).SetBytes(rep.Report[n:n+48]), new(big.Int).SetBytes(rep.Report[n+48:])) {
		t.Error("the report is not signed by the session's key")
	}
	if r, _ := VerifyGPU(&attest.GPUReport{Report: rep.Report, Chain: chain}, Expect{Nonce: nonce}); !r.OK() {
		t.Errorf("the report with the session's chain: %q", failedChecks(r))
	}

	hopper, _ := nvidiaSample(t, "nvidia-hopper.json")
	h100 := pemBlocks(hopper.Chain)
	changed := bytes.Clone(certs[1])
	changed[len(changed)-1] ^= 1
	fake := newFakeGPU(t, "GB20X A01 GSP BROM")
	made := pemBlocks(fake.report(nonce).Chain)
	for what, c := range map[string]struct {
		certs [][]byte
		want  string
	}{
		"in the wrong order": {[][]byte{certs[1], certs[0]}, ""},
		"one missing":        {certs[1:], "1 certificates"},
		"none":               {nil, "0 certificates"},
		"one changed":        {[][]byte{certs[0], changed}, ""},
		"no certificate":     {[][]byte{certs[0], {0x30, 0x82, 0, 0}}, ""},
		"an H100":            {[][]byte{h100[1].Raw, h100[0].Raw}, ""},
		"somebody's own":     {[][]byte{made[1].Raw, made[0].Raw}, ""},
	} {
		if _, _, err := SessionKey(c.certs, time.Time{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", what, err)
		}
	}
}
