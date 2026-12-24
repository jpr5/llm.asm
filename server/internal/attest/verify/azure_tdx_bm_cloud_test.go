package verify

// The no-OS image on Azure's Intel TDX, westus, December 23, 2026: evidence
// tie-attest asked for and saved there. azure-tdx-bm: the image on a
// Standard_DC4es_v6; -tmodel: one bit of the model flipped, on a DC2es_v6; it
// booted and answered. The VM's id is overwritten with zeros in the runtime data
// and in the event log, and the AK certificate left out, as in azure_tdx_test.go:
// so one check fails on each, that REPORT_DATA covers the runtime data, which
// passed on the files as recorded.

import (
	"crypto/sha256"
	"encoding/json"
	"os"
	"testing"

	"llm-asm/server/internal/attest"
)

// Authenticode SHA-256 of the BOOTX64.EFI of azure-tdx-bm; -tmodel ran one built
// before it.
const azureTDXBMImage = "8379b15e8811e6ab0173456d595e2d9463ecb36e2452c007d7a1dbb87ef45606"

func TestCloudAzureTDXBareMetal(t *testing.T) {
	var collateral TDXCollateral
	if err := json.Unmarshal(must(os.ReadFile("testdata/azure-tdx-bm-collateral.json")), &collateral); err != nil {
		t.Fatal(err)
	}
	exp := Expect{Manifest: must(os.ReadFile("testdata/azure-tdx-bm-BUILD.JSON")), Now: collateral.Fetched, Platforms: []string{"azure-tdx"},
		ImageDigests: []string{azureTDXBMImage}, ConfigSHA256: hexSHA(string(must(os.ReadFile("testdata/azure-tdx-bm-LLM.CFG"))))}
	exp.TDXCollateral = &collateral
	ev, nonce := load(t, "azure-tdx-bm")
	exp.Nonce = nonce
	r := Verify(ev, exp)
	failBesideID(t, r)
	for _, line := range []string{
		"signed by the platform's quoting enclave, chained to Intel's root",
		"TCB status: platform, TDX module and quoting enclave up to date",
		"launch measurement (MRTD) " + azureMRTD,
		"HCLAkPub is the key that signed the quote",
		"platform report is fresh",
		"event log replays to the quoted PCR 15",
		"boot image is the expected BOOTX64.EFI (Authenticode sha256 " + azureTDXBMImage,
		"measured LLM.CFG is the expected one",
	} {
		hasCheck(t, r, "ok", line)
	}

	changed, n := load(t, "azure-tdx-bm-tmodel")
	e := exp
	e.Nonce, e.ImageDigests, e.ConfigSHA256 = n, nil, ""
	failBesideID(t, Verify(changed, e), "is the manifest's model")
	changed.Events = ev.Events // the genuine digests claimed
	r = Verify(changed, e)
	mustFail(t, r, "events replay to the quoted PCR 15")
	mustFail(t, r, "event log's PCR 15 events are the measurements")

	e = exp
	e.ImageDigests = []string{bmImage}
	failBesideID(t, Verify(ev, e), "boot image is the expected BOOTX64.EFI")
	e = exp
	e.Nonce = n
	mustFail(t, Verify(ev, e), "quote covers SHA-256(nonce)")

	// With a TD quote over the runtime data as it is here, by a test-only signer in
	// Intel's place, everything has to pass.
	f := newFakeTDX()
	h := must(attest.ParseHCLReport(ev.Platform.HCLReport))
	var rd [64]byte
	sum := sha256.Sum256(h.RuntimeData)
	copy(rd[:], sum[:])
	ev.Platform.TDQuote = must(f.quote(rd))
	e = f.expect()
	e.Nonce, e.Manifest, e.Now, e.TLSKey, e.RTMRs = exp.Nonce, exp.Manifest, exp.Now, "", nil
	e.ImageDigests, e.ConfigSHA256 = exp.ImageDigests, exp.ConfigSHA256
	if r := Verify(ev, e); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
}
