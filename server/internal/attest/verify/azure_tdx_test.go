package verify

// Evidence and receipts recorded on a real Intel TDX confidential VM on Azure
// (Standard_DC4es_v6, westus, Emerald Rapids, Ubuntu 24.04), December 23, 2026,
// about 12:24 am Pacific: the image built on it with scripts/tie build --row
// qwen3-0.6b-q8_0 --form server --attest, in exact mode over https, and the
// files tie verify --attest --fetch-certs --save wrote. "restart" is after a
// container restart, "tampered" the same image with one bit of the model
// flipped, "terminator" the server seen through a TLS terminator with a key of
// its own.
//
// Azure writes the VM's id into the runtime data. Here it is overwritten with
// zeros, and the hardware's signature covers it: so on these files exactly one
// check fails that passed on the files as recorded, that REPORT_DATA covers the
// runtime data. Whatever else is wrong fails beside it. The AK certificate, which
// names the VM too and is not checked, is left out.

import (
	"crypto/sha256"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// What Azure's paravisor in westus measured; the RTMRs are zero.
const azureMRTD = "efef2fafedab1cecacab0acbb3ec70ab6638b474a4469022745c1c8ba0470be4cfa1170ad5c82f57bff4833acde55e4c"

var azureTDXRecorded = time.Date(2026, 12, 23, 8, 25, 0, 0, time.UTC)

const noID = "REPORT_DATA covers the runtime data"

// failBesideID: the check the missing id fails, and those in want, no other.
func failBesideID(t *testing.T, r *Result, want ...string) {
	t.Helper()
	got := failedChecks(r)
	for _, w := range append([]string{noID}, want...) {
		i := slices.IndexFunc(got, func(f string) bool { return strings.Contains(f, w) })
		if i < 0 {
			t.Fatalf("want a failed check %q, failed: %q", w, failedChecks(r))
		}
		got = slices.Delete(got, i, i+1)
	}
	if len(got) != 0 {
		t.Fatalf("failed too: %q", got)
	}
}

func TestCloudAzureTDX(t *testing.T) {
	read := func(name string) []byte { return must(os.ReadFile("testdata/azure-tdx-" + name)) }
	var collateral TDXCollateral
	if err := json.Unmarshal(read("collateral.json"), &collateral); err != nil {
		t.Fatal(err)
	}
	first, nonce := load(t, "azure-tdx")
	second, _ := load(t, "azure-tdx-restart")
	exp := Expect{Manifest: read("BUILD.JSON"), PCRBases: recordedBases, Now: collateral.Fetched, Platforms: []string{"azure-tdx"},
		PCRs: map[int]string{4: first.PCRs["4"], 7: first.PCRs["7"]}}
	exp.TDXMeasurements = []string{azureMRTD}
	exp.RTMRs = map[int]string{}
	for i := range 4 {
		exp.RTMRs[i] = strings.Repeat("00", 48)
	}
	exp.TDXCollateral = &collateral
	live := exp
	live.Nonce, live.TLSKey = nonce, tlsKey(t, "azure-tdx")

	r := Verify(first, live)
	failBesideID(t, r)
	for _, line := range []string{
		"signed by the platform's quoting enclave, chained to Intel's root",
		"TCB status: platform, TDX module and quoting enclave up to date",
		"HCLAkPub is the key that signed the quote",
		"platform report is fresh",
	} {
		hasCheck(t, r, "ok", line)
	}
	without := live
	without.TDXCollateral = nil
	r = Verify(first, without)
	failBesideID(t, r)
	hasCheck(t, r, "warn", "TCB status NOT checked")

	other := live
	other.TLSKey = tlsKey(t, "azure-tdx-terminator")
	failBesideID(t, Verify(first, other), "measured TLS key")
	for name, want := range map[string]string{"azure-tdx-terminator": "measured TLS key", "azure-tdx-tampered": "is the manifest's model"} {
		ev, n := load(t, name)
		e := exp
		e.Nonce, e.TLSKey = n, tlsKey(t, name)
		failBesideID(t, Verify(ev, e), want)
	}
	ev, n := load(t, "azure-tdx-tampered")
	ev.Events[3].SHA256 = first.Events[3].SHA256 // the genuine digest claimed
	e := exp
	e.Nonce = n
	failBesideID(t, Verify(ev, e), "events replay to the quoted PCR 15")

	answer, request := read("answer.json"), read("request.json")
	for _, a := range []struct {
		answer, request []byte
		ev, other       *attest.Evidence
	}{
		{answer, request, first, second},
		{read("stream-answer.json"), read("stream-request.json"), first, second},
		{read("restart-answer.json"), request, second, first},
	} {
		failBesideID(t, VerifyReceipt(a.answer, a.request, a.ev, exp))
		failBesideID(t, VerifyReceipt(a.answer, a.request, a.other, exp), "another start")
	}

	// The same recording with a TD quote over the runtime data as it is here, by
	// a test-only signer in Intel's place: the TPM's part and the paravisor's are
	// Azure's own, and now everything has to pass.
	f := newFakeTDX()
	e = f.expect()
	e.Nonce, e.Manifest, e.Now, e.TLSKey = nonce, exp.Manifest, exp.Now, live.TLSKey
	e.PCRBases = recordedBases
	signed := func() *attest.Evidence {
		ev, _ := load(t, "azure-tdx")
		h := must(attest.ParseHCLReport(ev.Platform.HCLReport))
		var rd [64]byte
		sum := sha256.Sum256(h.RuntimeData)
		copy(rd[:], sum[:])
		ev.Platform.TDQuote = must(f.quote(rd))
		return ev
	}
	if r := Verify(signed(), e); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	if r := VerifyReceipt(answer, request, signed(), e); !r.OK() {
		t.Fatalf("receipt: %q", failedChecks(r))
	}
	for what, c := range map[string]struct {
		change func(*attest.Evidence)
		want   string
	}{
		"the quote":             {func(ev *attest.Evidence) { ev.Platform.TDQuote[48+130] ^= 1 }, "quoting enclave, chained"},
		"no quote":              {func(ev *attest.Evidence) { ev.Platform.TDQuote = nil }, "TD quote parses"},
		"a quote for another":   {func(ev *attest.Evidence) { ev.Platform.TDQuote = must(f.quote([64]byte{1})) }, noID},
		"the runtime data":      {func(ev *attest.Evidence) { ev.Platform.HCLReport[1236+1] ^= 1 }, ""},
		"another's TPM key":     {func(ev *attest.Evidence) { ev.AK.Public = azureSNPKey(t) }, ""},
		"SEV-SNP inside":        {func(ev *attest.Evidence) { ev.Platform.HCLReport[1224] = attest.HCLReportTypeSNP }, "HCL report: Intel TDX"},
		"a PCR value":           {func(ev *attest.Evidence) { ev.PCRs["0"] = ev.PCRs["1"] }, "PCR values match"},
		"the TPM's signature":   {func(ev *attest.Evidence) { ev.Quote.Signature[30] ^= 1 }, "quote is signed by the attestation key"},
		"a measurement":         {func(ev *attest.Evidence) { ev.Events[0].SHA256 = ev.Events[1].SHA256 }, ""},
		"called azure-sev-snp":  {func(ev *attest.Evidence) { ev.Platform.Type = "azure-sev-snp" }, ""},
		"called Google's (tdx)": {func(ev *attest.Evidence) { ev.Platform.Type = "tdx" }, ""},
	} {
		ev := signed()
		c.change(ev)
		if r := Verify(ev, e); r.OK() {
			t.Errorf("%s: accepted", what)
		} else if got := failedChecks(r); c.want != "" && (len(got) != 1 || !strings.Contains(got[0], c.want)) {
			t.Errorf("%s: want exactly %q, failed: %q", what, c.want, got)
		}
	}
}

// azureSNPKey is the attestation key of another Azure VM.
func azureSNPKey(t *testing.T) []byte { ev, _ := load(t, "azure-snp-receipt"); return ev.AK.Public }
