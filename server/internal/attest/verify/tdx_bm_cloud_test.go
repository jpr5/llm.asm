package verify

// The no-OS image on Google Cloud's Intel TDX, a c3-standard-4, us-central1-a,
// December 23, 2026: evidence tie-attest asked for and saved there. gcp-bm: the
// image; -tmodel: one bit of the model flipped (and MODEL.CRC made to match);
// -tcfg: engine=--fast in LLM.CFG; -tefi: one letter of BOOTX64.EFI changed.
// All four booted and answered.

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"testing"

	"llm-asm/server/internal/attest"
)

const gcpBMImage = "7c43b48f9419d4ef78cf5cd47e8da7fd7860ea3263a5a5035ed2b82439c010837e3fe403dc0db86ceb331cb4f3517fdd"

func TestCloudTDXBareMetal(t *testing.T) {
	var collateral TDXCollateral
	if err := json.Unmarshal(must(os.ReadFile("testdata/gcp-bm-collateral.json")), &collateral); err != nil {
		t.Fatal(err)
	}
	exp := Expect{Manifest: must(os.ReadFile("testdata/gcp-bm-BUILD.JSON")), Now: collateral.Fetched,
		ImageDigests: []string{gcpBMImage}, ConfigSHA256: hexSHA(string(must(os.ReadFile("testdata/gcp-bm-LLM.CFG"))))}
	exp.TDXCollateral = &collateral
	check := func(name string, change func(*attest.Evidence, *Expect)) *Result {
		ev, nonce := load(t, name)
		e := exp
		e.Nonce = nonce
		if change != nil {
			change(ev, &e)
		}
		return Verify(ev, e)
	}
	r := check("gcp-bm", nil)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	hasCheck(t, r, "ok", "boot image is the expected BOOTX64.EFI (Authenticode sha384 "+gcpBMImage)
	hasCheck(t, r, "ok", "event log replays to the quoted RTMR1")
	hasCheck(t, r, "ok", "TCB status: platform, TDX module and quoting enclave up to date")

	onlyFail(t, check("gcp-bm-tmodel", nil), "is the manifest's model")
	onlyFail(t, check("gcp-bm-tcfg", nil), "measured LLM.CFG is the expected one")
	onlyFail(t, check("gcp-bm-tefi", nil), "boot image is the expected BOOTX64.EFI")

	// each part of one with the rest of another
	other, _ := load(t, "gcp-bm-tefi")
	mustFail(t, check("gcp-bm", func(ev *attest.Evidence, _ *Expect) { ev.Platform = other.Platform }), "REPORT_DATA starts with SHA-256(nonce)")
	good, nonce := load(t, "gcp-bm")
	onlyFail(t, check("gcp-bm-tefi", func(ev *attest.Evidence, _ *Expect) { ev.EventLog = good.EventLog }), "event log replays to the quoted RTMR1")
	changed, _ := load(t, "gcp-bm-tmodel")
	r = check("gcp-bm-tmodel", func(ev *attest.Evidence, e *Expect) {
		ev.Events, e.Nonce = good.Events, must(hex.DecodeString(changed.Nonce))
	})
	mustFail(t, r, "events replay to the quoted RTMR3")
	mustFail(t, r, "REPORT_DATA covers the measurements")
	mustFail(t, check("gcp-bm", func(_ *attest.Evidence, e *Expect) { e.Nonce = append(append([]byte(nil), nonce[1:]...), nonce[0]) }), "REPORT_DATA starts with SHA-256(nonce)")

	seen := SeenOnGoogle
	defer func() { SeenOnGoogle = seen }()
	SeenOnGoogle = nil
	onlyFail(t, check("gcp-bm", nil), "neither pinned nor one TIE has seen on Google Cloud")
}
