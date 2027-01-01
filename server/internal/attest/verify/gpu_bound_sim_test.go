//go:build tpmsim

package verify

import (
	"encoding/pem"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// checkBound on the forms whose nonce a TPM signs, with the server's own code and the TCG reference TPM.

func TestSimGPUBoundOnAzureTDX(t *testing.T) {
	p, _, exp := azureTDX(t)
	checkBound(t, boundForm{name: "azure-tdx", exp: exp, from: func(t *testing.T, g *fakeGPU) *attest.Evidence {
		d, err := attest.Open(p, attest.Options{PCR: 15, Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact", TDQuote: p.quoted, GPU: reportsOf(g)})
		return evidence(t, do(t, d, err), exp.Nonce, nil)
	}})
}

func azureSNP(t *testing.T) (func(t *testing.T, g *fakeGPU) *attest.Evidence, Expect) {
	signer, roots := testSigner(t)
	p := newParavisor(t, attest.HCLReportTypeSNP)
	p.report = (&fakeSNP{signer: signer}).quote
	for _, pcr := range []uint32{4, 7} { // as after any boot
		extend(t, p, pcr, make([]byte, 32))
	}
	exp := Expect{Nonce: []byte(strings.Repeat("n", 32)), roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement},
		Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	return func(t *testing.T, g *fakeGPU) *attest.Evidence {
		d, err := attest.Open(p, attest.Options{PCR: 15, Files: snpFiles(t, "weights"), Arch: "amd64", GPU: reportsOf(g), PlatformCerts: func() (string, string, error) {
			return string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: signer.Vcek.Raw})), "", nil
		}})
		return evidence(t, do(t, d, err), exp.Nonce, nil)
	}, exp
}

func TestSimGPUBoundOnAzureSNP(t *testing.T) {
	from, exp := azureSNP(t)
	checkBound(t, boundForm{name: "azure-sev-snp", exp: exp, from: from})
}

// PCR 7 has whose keys may sign what starts, and not what did.
func TestSimAzureSystemPins(t *testing.T) {
	from, exp := azureSNP(t)
	gpu := newFakeGPU(t, "GH100 A01 GSP BROM")
	exp.nvidiaRoots = gpu.roots
	ev := from(t, gpu)
	for _, c := range []struct {
		pins []int
		says string
	}{
		{nil, "not pinned here: --pcr 4=HEX, --pcr 7=HEX"},
		{[]int{7}, "not pinned here: --pcr 4=HEX"},
		{[]int{0, 7}, "not pinned here: --pcr 4=HEX"},
		{[]int{4}, "not pinned here: --pcr 7=HEX"},
		{[]int{4, 7}, "and with it the kernel only if that is the same file"},
	} {
		e := exp
		e.PCRs = map[int]string{}
		for _, p := range c.pins {
			e.PCRs[p] = ev.PCRs[string(rune('0'+p))]
		}
		r := Verify(ev, e)
		wantOK(t, r)
		if !hasLine(r, "warn", c.says) {
			t.Errorf("%v: no warning with %q in %q", c.pins, c.says, r.Checks)
		}
	}
}
