package verify

import (
	"crypto/ecdsa"
	"crypto/rand"
	"crypto/sha512"
	"crypto/x509"
	"encoding/hex"
	"fmt"
	"math/big"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/fxamacker/cbor/v2"
	"github.com/google/go-sev-guest/abi"

	"llm-asm/server/internal/attest"
)

// What a maker's hardware has signed, field by field: each byte is changed and signed again with the (test's) maker's own key. So
// only a check of the field itself can see it, and not the signature, as in TestEveryFieldCounts. What the verdict doesn't turn
// with is in signedOnly, with its reason, and nothing else is. A TPM's signature stands under more than quotes, and nothing had
// looked at the word that tells them apart: a field that no check reads has to be seen here before somebody else sees it.

// signedField: bytes from..to of what is signed, or a member by its name; the verdict stays the same with any other value.
// says: how the verdict shows the value or says that nothing judges it ("": not at all).
type signedField struct {
	of       string
	from, to int
	name     string
	says     string
	why      string
}

const intelJudges = "TCB status NOT checked" // with Intel's collateral it is (TestTDXCollateral)

var signedOnly = []signedField{
	{"sev-snp", 0x4, 0x8, "", "", "GUEST_SVN: a number that whoever started the VM gave it"},
	{"sev-snp", 0x8, 0xc, "", "policy 0x", "POLICY: debugging and migration are held to off; the least firmware, SMT and sockets are shown"},
	{"sev-snp", 0x10, 0x30, "", "", "FAMILY_ID, IMAGE_ID: names that whoever started the VM gave it"},
	{"sev-snp", 0x38, 0x40, "", "", "CURRENT_TCB: what runs now. The reported level counts, to which the host can go back"},
	{"sev-snp", 0x40, 0x48, "", "", "PLATFORM_INFO: of SMT, memory and so on. The bits that bulletins ask for are looked at (TestSNPFirmwareLevels)"},
	{"sev-snp", 0x48, 0x49, "", "", "whether an author's key vouched for the ID block, and whether the chip hides its id. Which key signed is checked"},
	{"sev-snp", 0xc0, 0x140, "", "", "HOST_DATA, ID_KEY_DIGEST, AUTHOR_KEY_DIGEST: the host's, or of whoever started the VM"},
	{"sev-snp", 0x140, 0x180, "", "", "REPORT_ID, REPORT_ID_MA: random, for this start"},
	{"sev-snp", 0x182, 0x186, "", "reported TCB", "bytes of REPORTED_TCB that no level of this chip is in"},
	{"sev-snp", 0x18a, 0x18b, "", "NOT judged", "the chip's stepping"},
	{"sev-snp", 0x1a0, 0x1e0, "", "", "CHIP_ID: the key that signs is this chip's own"},
	{"sev-snp", 0x1e0, 0x1ef, "", "", "COMMITTED_TCB and the firmware's versions: the levels say it"},
	{"sev-snp", 0x1f0, 0x1f8, "", "", "LAUNCH_TCB: counts where it is lower than the reported one (TestSNPFirmwareLevels)"},
	{"sev-snp", 0x1f8, 0x208, "", "", "LAUNCH_MIT_VECTOR, CURRENT_MIT_VECTOR: a bit for each fix that the firmware knows of. AMD's bulletins go by the levels"},

	{"tdx", 0x8, 0x30, "", intelJudges, "the quoting enclave's versions, vendor and data"},
	{"tdx", 0x30, 0x40, "", "TEE TCB SVN", "TEE_TCB_SVN: judged with Intel's collateral"},
	{"tdx", 0x40, 0x70, "", intelJudges, "MRSEAM: which TDX module"},
	{"tdx", 0xa9, 0xb0, "", "TD attributes [0-9a-f]", "TD_ATTRIBUTES: debugging and migration are held to off, the rest is shown"},
	{"tdx", 0xb0, 0xb8, "", "", "XFAM: which of the processor's registers the VM may use"},
	{"tdx", 0xe8, 0x118, "", "", "MRCONFIGID: the host's"},
	{"tdx", 0x118, 0x148, "", "MR_OWNER", "MROWNER: the host's"},
	{"tdx", 0x148, 0x178, "", "", "MROWNERCONFIG: the host's"},
	{"tdx, the quoting enclave", 0x0, 0x80, "", intelJudges, "CPUSVN, MISCSELECT, ATTRIBUTES, MRENCLAVE. Debugging is held to off"},
	{"tdx, the quoting enclave", 0xa0, 0x100, "", intelJudges, "reserved"},
	{"tdx, the quoting enclave", 0x102, 0x140, "", intelJudges, "ISVSVN, and what is reserved behind it"},

	{"a TPM's quote", 0x2a, 0x43, "", "", "the TPM's clock, its counts of restarts and its firmware's version: the nonce says when, and the registers begin again with a restart"},

	{"a GPU's report", 0x2, 0x4, "", "", "what was asked for: with a signature, and all measurements"},
	{"a GPU's report", 0x24, 0x25, "", "", "the place of the certificate that was asked for: the one that signed is checked"},
	{"a GPU's report", 0x27, 0x29, "", "", "the same in the answer"},
	{"a GPU's report", 0x2d, 0x64, "", "GPU measurements NOT compared", "a measurement: its number, kind and value. With --fetch-certs they are compared with NVIDIA's (nvrim)"},
	{"a GPU's report", 0x64, 0x84, "", "", "the GPU's own random number"},

	{"nitrotpm", 0, 0, "module_id", "document from ", "the instance: compared with --machine-id"},
	{"nitrotpm", 0, 0, "timestamp", ", made 20", "when: the nonce says that it's fresh"},
	{"nitrotpm", 0, 0, "(public_key|user_data)", "", "what was asked for beside the nonce. The server asks for neither"},
	{"nitrotpm", 0, 0, "a member more", "", "AWS can add one"},
	{"nitrotpm", 0, 0, "PCR (7|8|9|12|13)", "not pinned here: .*--pcr", "of the boot, and said so where there is something in it"},
	{"nitrotpm", 0, 0, "PCR ([0-3]|5|6|10|11|14|1[6-9]|2[0-3])", "", "the firmware's own, and what a system or its programs put there: --pcr pins any of them"},
}

type signedSample struct {
	name string
	size int
	// check verifies evidence whose signed bytes have been through change, before they were signed
	check func(change func([]byte)) *Result
}

func signedSamples(t *testing.T) []signedSample {
	nonce := []byte(strings.Repeat("n", 32))
	var out []signedSample

	signer, roots := testSigner(t)
	snpExp := Expect{Nonce: nonce, roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	snp := &fakeSNP{signer: signer, certs: true}
	snpDevice := must(attest.OpenSNP(snp.quote, nil, attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact"}))
	snpEvidence := must(snpDevice.Evidence(nonce, nil))
	out = append(out, signedSample{"sev-snp", abi.ReportSize - abi.SignatureSize, func(change func([]byte)) *Result {
		ev := cloned(snpEvidence)
		if b := ev.Platform.Report; change != nil {
			const sig = abi.ReportSize - abi.SignatureSize
			change(b[:sig])
			h := sha512.Sum384(b[:sig])
			R, S, err := ecdsa.Sign(rand.Reader, signer.Keys.Vcek, h[:])
			must(0, err)
			for i, v := range []*big.Int{R, S} { // each 72 bytes, the lowest first
				le := v.FillBytes(b[sig+72*i : sig+72*i+72])
				slices.Reverse(le)
			}
		}
		return Verify(ev, snpExp)
	}})

	tdx := newFakeTDX()
	tdxExp := tdx.expect()
	tdxExp.RTMRs = map[int]string{0: "", 1: "", 2: tdxRTMR, 3: ""}
	tdxDevice := tdx.open(t, "weights")
	tdxGenuine := must(tdxDevice.Evidence(tdxExp.Nonce, nil))
	tdxEvidence := func() *attest.Evidence {
		ev := cloned(tdxGenuine)
		ev.Platform.TDQuote = must(tdx.quote(tdx.asked[len(tdx.asked)-1]))
		return ev
	}
	first := tdxGenuine.Platform.TDQuote
	for i := range 4 {
		at := tdQuoteHeader + 328 + 48*i
		tdxExp.RTMRs[i] = hex.EncodeToString(first[at : at+48])
	}
	out = append(out, signedSample{"tdx", tdQuoteHeader + tdQuoteBody, func(change func([]byte)) *Result {
		tdx.signed, tdx.enclave = change, nil
		return Verify(tdxEvidence(), tdxExp)
	}}, signedSample{"tdx, the quoting enclave", 384, func(change func([]byte)) *Result {
		tdx.signed, tdx.enclave = nil, change
		return Verify(tdxEvidence(), tdxExp)
	}})

	g := newFakeGoogle(t)
	gExp := g.expect()
	gEvidence := g.evidence(t, nonce)
	gExp.PCRs = map[int]string{}
	for _, p := range attest.GooglePCRs {
		gExp.PCRs[p] = gEvidence.PCRs[fmt.Sprint(p)]
	}
	attested := slices.Clone(gEvidence.Quote.Attest)
	out = append(out, signedSample{"a TPM's quote", len(attested), func(change func([]byte)) *Result {
		ev := cloned(gEvidence)
		ev.Quote.Attest = slices.Clone(attested)
		if change != nil {
			change(ev.Quote.Attest)
		}
		signQuote(ev, g.key)
		return Verify(ev, gExp)
	}})

	gpu := newFakeGPU(t, "GH100 A01 GSP BROM")
	report := gpu.report(nonce).Report
	out = append(out, signedSample{"a GPU's report", len(report) - spdmSignatureSize, func(change func([]byte)) *Result {
		b := slices.Clone(report[:len(report)-spdmSignatureSize])
		if change != nil {
			change(b)
		}
		r, _ := VerifyGPU(gpu.signed(b), Expect{Nonce: nonce, Now: gpuTestNow, nvidiaRoots: gpu.roots})
		return r
	}})
	return out
}

func TestEverySignedFieldCounts(t *testing.T) {
	used := make([]bool, len(signedOnly))
	for _, s := range signedSamples(t) {
		t.Run(s.name, func(t *testing.T) {
			if r := s.check(nil); !r.OK() {
				t.Fatalf("the genuine one fails: %q", failedChecks(r))
			}
			covered := func(at int, r *Result) bool {
				for i, f := range signedOnly {
					if f.of == s.name && f.name == "" && at >= f.from && at < f.to {
						if f.says != "" && !slices.ContainsFunc(r.Checks, func(c Check) bool { return regexp.MustCompile(f.says).MatchString(c.What) }) {
							return false
						}
						used[i] = true
						return true
					}
				}
				return false
			}
			var open []string
			from := -1
			for at := 0; at <= s.size; at++ {
				passes := false
				if at < s.size {
					for _, x := range []byte{0xFF, 1} {
						r := s.check(func(b []byte) { b[at] ^= x })
						passes = passes || r.OK() && !covered(at, r)
					}
				}
				if passes && from < 0 {
					from = at
				} else if !passes && from >= 0 {
					open, from = append(open, fmt.Sprintf("%#x to %#x", from, at)), -1
				}
			}
			if len(open) > 0 {
				t.Errorf("bytes that are signed, and that nothing looks at or tells: %s", strings.Join(open, ", "))
			}
		})
	}
	nitroFields(t, used)
	for i, f := range signedOnly {
		if !used[i] {
			t.Errorf("signedOnly: %s, %#x to %#x %s: every change turns the verdict now: take it out", f.of, f.from, f.to, f.name)
		}
	}
}

// AWS's document is CBOR: its members, each with another value.
func nitroFields(t *testing.T, used []bool) {
	signer := nitroSigner(t)
	tpm := newNitroTPM(signer)
	nonce := []byte(strings.Repeat("n", 32))
	d := openNitro(t, tpm, snpFiles(t, "weights"))
	ev := nitroEvidence(t, d, nonce, nil)
	_, genuine, err := attest.ParseNitroDocument(ev.Platform.Document)
	if err != nil {
		t.Fatal(err)
	}
	exp := Expect{Nonce: nonce, nitroRoots: signer.Roots(), Manifest: []byte(snpManifest()), PCRs: map[int]string{4: hex.EncodeToString(genuine.PCRs[4])},
		Platforms: []string{"nitrotpm"}, Now: nitroNow}
	check := func(change func(map[string]any)) *Result {
		var m map[string]any
		if err := cbor.Unmarshal(must(cbor.Marshal(genuine)), &m); err != nil {
			t.Fatal(err)
		}
		change(m)
		return Verify(withDocument(ev, must(signer.Sign(must(cbor.Marshal(m)), nil))), exp)
	}
	if r := check(func(map[string]any) {}); !r.OK() {
		t.Fatalf("the genuine document fails: %q", failedChecks(r))
	}
	other := &x509.Certificate{Raw: []byte("another")}
	changes := map[string]func(map[string]any){
		"module_id":          func(m map[string]any) { m["module_id"] = "i-0another-tpm1" },
		"timestamp":          func(m map[string]any) { m["timestamp"] = genuine.Timestamp + 1000 },
		"digest":             func(m map[string]any) { m["digest"] = "SHA256" },
		"certificate":        func(m map[string]any) { m["certificate"] = other.Raw },
		"cabundle":           func(m map[string]any) { m["cabundle"] = [][]byte{} },
		"public_key":         func(m map[string]any) { m["public_key"] = []byte("another") },
		"user_data":          func(m map[string]any) { m["user_data"] = []byte("another") },
		"nonce":              func(m map[string]any) { m["nonce"] = []byte("another") },
		"pcrs":               func(m map[string]any) { m["pcrs"] = map[uint32][]byte{0: make([]byte, 48)} },
		"a member more":      func(m map[string]any) { m["another"] = 1 },
		"nitrotpm_pcrs none": func(m map[string]any) { m["nitrotpm_pcrs"] = map[uint32][]byte{} },
	}
	for p := range uint32(24) {
		changes[fmt.Sprintf("PCR %d", p)] = func(m map[string]any) {
			all := map[uint32][]byte{}
			for k, v := range genuine.PCRs {
				all[k] = slices.Clone(v)
			}
			all[p] = slices.Repeat([]byte{7}, 48)
			m["nitrotpm_pcrs"] = all
		}
	}
	for name, change := range changes {
		r := check(change)
		if !r.OK() {
			continue
		}
		i := slices.IndexFunc(signedOnly, func(f signedField) bool {
			return f.of == "nitrotpm" && f.name != "" && regexp.MustCompile("^(?:"+f.name+")$").MatchString(name) &&
				(f.says == "" || slices.ContainsFunc(r.Checks, func(c Check) bool { return regexp.MustCompile(f.says).MatchString(c.What) }))
		})
		if i < 0 {
			t.Errorf("nitrotpm: %s is signed, and nothing looks at it or tells it", name)
		} else {
			used[i] = true
		}
	}
}

const tdQuoteHeader, tdQuoteBody = 48, 584

// signedAgain changes a TD quote (version 4) and signs it again, as the platform's enclaves do.
func (f *fakeTDX) signedAgain(q []byte) []byte {
	if f.signed == nil && f.enclave == nil {
		return q
	}
	const sig = tdQuoteHeader + tdQuoteBody + 4
	const report = sig + 128 + 6 // behind the signature, the key and the kind and size of what vouches for the key
	if f.enclave != nil {
		f.enclave(q[report : report+384])
		copy(q[report+384:], rawSig(f.pckKey, q[report:report+384]))
	}
	if f.signed != nil {
		f.signed(q[:sig-4])
		copy(q[sig:], rawSig(f.ak, q[:sig-4]))
	}
	return q
}
