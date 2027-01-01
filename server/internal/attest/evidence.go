// Package attest is the evidence that a TIE server is running a given
// engine and model: measurements made once per start, among them the key
// of the server's TLS certificate and the key it signs replay receipts
// with (receipt.go), and a report signed for a client's nonce that ties them to the CPU vendor's signature chain. On an Azure
// confidential VM the measurements go into its virtual TPM, which quotes
// them, and the platform report covers the TPM's attestation key
// (tpm.go). On other SEV-SNP guests (AWS, Google Cloud), whose vTPM is
// outside the hardware's trust boundary, the SNP report itself carries
// the nonce and the measurements in its REPORT_DATA (snp.go). On AWS
// instances without SEV-SNP (Graviton) AWS itself signs, a weaker claim
// that rests on no confidential-computing hardware (nitrotpm.go). On Google
// Cloud's VMs with an NVIDIA GPU Google signs for the VM and NVIDIA for the
// GPU (google.go).
//
// No cryptography is implemented here. The keys behind the evidence live in
// the TPM or the AMD secure processor, which make its signatures; receipts are
// signed by crypto/ed25519 with a key in the server's memory. Verification uses
// Go's standard library (crypto/sha256, crypto/rsa, crypto/x509), go-tpm for the TPM
// structures and go-sev-guest for AMD SEV-SNP reports and certificates.
// docs/ATTESTATION.md describes the scheme and what it proves.
package attest

import (
	"crypto/sha256"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"unicode/utf8"

	"llm-asm/server/internal/once"
)

// Schema of the evidence served at GET /v1/attestation.
const Schema = "tie.attestation/v1"

// The measurements, in the order they are extended into the PCR. The first
// four are always there; ple (a Qwen4 model's table), mtp (its guessing layer, in a file of its own), draft, kev and steer only when
// the server runs them, tls when it serves HTTPS (TLSKeyDigest of its certificate),
// machine when it was given a secret (MachineBinding),
// receipt (ReceiptSignature.KeyDigest of the receipt key) and start (StartStatement) not from
// servers older than those.
var (
	RequiredEvents = []string{"engine", "server", "manifest", "model"}
	OptionalEvents = []string{"ple", "mtp", "draft", "kev", SteerEvent, "tls", MachineEvent, ReceiptEvent, StartEvent}
)

// SteerEvent: the model is steered (docs/STEERING.md). Its digest is steer.Info's, over the file, the strength and the
// layers; Evidence.Steering has the three to compare.
const SteerEvent = "steer"

// StartEvent is a server's last measurement, the SHA-256 of StartStatement. A PCR holds
// digests and no names, and it needn't have been zero before: this measures both.
const StartEvent = "start"

// StartStatement is what a server says of its measurements: which is which, the value they
// were extended onto (base, hex), and what it is itself. events are those before StartEvent;
// pcr is 0 where there is none. Their digests aren't in it: the register holds those.
func StartStatement(arch, mode string, pcr int, base string, events []Event) []byte {
	b := fmt.Appendf(nil, "TIE start v1\narch %q\nmode %q\npcr %d\nbase %q\n", arch, mode, pcr, base)
	for _, e := range events {
		b = fmt.Appendf(b, "event %q %t\n", e.Name, e.Absent)
	}
	return b
}

// KindBareMetal marks evidence from the bare-metal image on an Azure
// confidential VM (x86/baremetal/platform/attest.asm): the firmware measured
// LLM.CFG, the build manifest and the model into the PCR before the image
// left boot services (EV_IPL events "tie:config", "tie:manifest",
// "tie:model", each the SHA-256 of the file), the image itself is in PCR 4
// (its Authenticode digest, measured by the firmware), and the TCG event
// log comes with the evidence. On AWS (nitro.asm) the same with NitroTPM, and on
// Google Cloud with a GPU in confidential mode (google.asm) with Google's virtual TPM.
const KindBareMetal = "baremetal"

// BareMetalEvents are the bare-metal image's measurements, in order. After them, and after
// GPUImageEvents, comes tls from an image with HTTPS (shared/tls):
// TLSKeyDigest of the key that it made at this start.  Only GPUSessionEvent comes after it.
var BareMetalEvents = []string{"config", "manifest", "model"}

// BeforeTLS leaves out the last event if it is the key of an image's HTTPS: every no-OS image
// that has it measures it after its files.
func BeforeTLS(events []Event) []Event {
	if n := len(events) - 1; n >= 0 && events[n].Name == "tls" && !events[n].Absent {
		return events[:n]
	}
	return events
}

// CheckBareMetalEvents: exactly these events, in order, and maybe what steers the model and the key of HTTPS.
func CheckBareMetalEvents(events []Event) error {
	files, _ := ImageFiles(events)
	return CheckEventsAre(files, BareMetalEvents)
}

// ImageFiles are an image's events without the key of HTTPS and what steers the model, and whether something does.
func ImageFiles(events []Event) ([]Event, bool) {
	events = BeforeTLS(events)
	if n := len(events) - 1; n >= 0 && events[n].Name == SteerEvent && !events[n].Absent {
		return events[:n], true
	}
	return events, false
}

// GPUImageEvents are those of a no-OS GPU image on AWS (nitro.asm): the GPU's
// firmware, which the image loads, too. The CPU's image there has BareMetalEvents.
var GPUImageEvents = []string{"config", "manifest", "model", "firmware"}

// GPUSessionEvent is the last measurement of the no-OS image with a GPU in confidential
// mode (google.asm): the SHA-256 of what the GPU signed when this start opened its session
// with it, GPUReport.Session.
const GPUSessionEvent = "gpu"

// CheckGPUSessionEvents: those of that image, in this order: the files of GPUImageEvents, a Qwen4
// model's PLE table if it has one, the key of HTTPS if it has that, and the GPU's session.
func CheckGPUSessionEvents(events []Event) error {
	n := len(events) - 1
	if n < 0 || events[n].Name != GPUSessionEvent || events[n].Absent {
		return fmt.Errorf("the last event is not %q", GPUSessionEvent)
	}
	files, want := BeforeTLS(events[:n]), GPUImageEvents
	if len(files) == len(want)+1 {
		want = append(slices.Clone(want), "ple")
	}
	return CheckEventsAre(files, want)
}

// KnownEvent: a measurement that some image or server of this release or an earlier one makes.
func KnownEvent(name string) bool {
	return slices.Contains(slices.Concat(RequiredEvents, OptionalEvents, GPUImageEvents, []string{GPUSessionEvent}), name)
}

// CheckEventsAre: exactly these events, in order.
func CheckEventsAre(events []Event, names []string) error {
	if len(events) != len(names) {
		return fmt.Errorf("%d events, want %d", len(events), len(names))
	}
	for i, n := range names {
		if events[i].Name != n {
			return fmt.Errorf("event %d is %q, want %q", i, events[i].Name, n)
		}
	}
	return nil
}

// TLSKeyDigest is the tls event's digest: SHA-256 of the certificate's
// SubjectPublicKeyInfo (DER), so a renewed certificate for the same key
// gives the same digest. A client compares it with the key its TLS
// connection to the server was made with.
func TLSKeyDigest(c *x509.Certificate) []byte {
	s := sha256.Sum256(c.RawSubjectPublicKeyInfo)
	return s[:]
}

// Event is one measurement: the SHA-256 of a file, extended into the PCR as
// is (PCR = SHA-256(PCR || sha256)). Absent marks a file that was not there
// (a server without a build manifest); its digest is the SHA-256 of nothing.
type Event struct {
	Name   string `json:"name"`
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Absent bool   `json:"absent,omitempty"`
}

// Signed is a TPM attestation structure (TPMS_ATTEST) and the TPM's
// signature over it (TPMT_SIGNATURE), both in TPM wire format.
type Signed struct {
	Attest    []byte `json:"attest"`
	Signature []byte `json:"signature"`
}

// Key is a TPM key's public area (TPMT_PUBLIC, wire format).
type Key struct {
	Public []byte `json:"public"`
	Handle string `json:"handle,omitempty"`
	// Cert is the cloud's certificate for the attestation key, where the
	// cloud provides one (Azure: NV index 0x01C101D0, informational; Google:
	// NV index 0x01C10002, what the evidence rests on), DER.
	Cert []byte `json:"cert,omitempty"`
}

// Platform.Type of the evidence that only x86-64 machines give: the two kinds of Azure
// confidential VM, a TD quote with the measurements in it, and Google's virtual TPM.
const (
	PlatformAzureSNP   = "azure-sev-snp"
	PlatformAzureTDX   = "azure-tdx"
	PlatformTDX        = "tdx"
	PlatformGoogleVTPM = "google-vtpm"
)

// Platform is the confidential-computing report that binds the attestation
// key to the hardware.
type Platform struct {
	// Type: "azure-sev-snp" (an Azure confidential VM on AMD SEV-SNP; the
	// HCL report holds an SNP report whose REPORT_DATA covers the vTPM's
	// attestation key), "azure-tdx" (the same on Intel TDX: a TD quote for the
	// TD report in the HCL report comes with it), "sev-snp" (an SEV-SNP guest that asks the AMD
	// secure processor for the report itself, AWS and Google Cloud:
	// REPORT_DATA = SHA-256(nonce) || the measurements replayed from zero;
	// no TPM quote), "tdx" (an Intel TDX guest, Google Cloud: the same
	// REPORT_DATA in a TD quote) or "nitrotpm" (an AWS instance's NitroTPM: a
	// document AWS signs over the PCRs and the nonce; not a confidential VM)
	// or "google-vtpm" (a Google Cloud VM's virtual TPM, whose key Google
	// certifies, with an NVIDIA GPU's report; Google's word, google.go).
	Type string `json:"type"`
	// Document: the attestation document (nitrotpm), COSE_Sign1.
	Document []byte `json:"document,omitempty"`
	// Report: the SEV-SNP attestation report (sev-snp), 1184 bytes.
	Report []byte `json:"report,omitempty"`
	// TDQuote: the TD quote (tdx, azure-tdx), version 4 or 5, with Intel's certificates
	// for the platform in it.
	TDQuote []byte `json:"td_quote,omitempty"`
	// VLEK: the cloud's versioned loaded endorsement key certificate (PEM)
	// when the report is signed by a VLEK (AWS), as the host returned it.
	VLEK string `json:"vlek,omitempty"`
	// HCLReport: Azure's HCL report from vTPM NV index 0x01400001.
	HCLReport []byte `json:"hcl_report,omitempty"`
	// VCEK: the chip's certificate (PEM) and Chain: the ASK (or ASVK) and
	// ARK (PEM), as the host serves them (Azure: THIM; sev-snp: the
	// certificate table of the extended report, or AMD's KDS at start); the
	// verifier checks the VCEK or VLEK against AMD's roots embedded in
	// go-sev-guest, not against Chain.
	// google-vtpm: the CA certificates (PEM) between the attestation key's
	// and Google's root.
	VCEK  string `json:"vcek,omitempty"`
	Chain string `json:"chain,omitempty"`
	// UserData: the 64 bytes written to NV index 0x01400002 before the
	// report was read (SHA-256 of the nonce, then zeros), hex; empty when
	// the write was refused (the report is then not fresh).
	UserData string `json:"user_data,omitempty"`
	// UserDataError: why the write was refused, when it was.
	UserDataError string `json:"user_data_error,omitempty"`
}

// HasTDQuote: a platform whose hardware report is a TD quote.
func (p *Platform) HasTDQuote() bool {
	return p != nil && (p.Type == PlatformTDX || p.Type == PlatformAzureTDX)
}

// Evidence is the body of GET /v1/attestation.
type Evidence struct {
	Schema   string            `json:"schema"`
	Nonce    string            `json:"nonce"`
	Receipt  string            `json:"receipt,omitempty"` // SHA-256 of the receipt it was asked for (ReceiptBinding)
	Arch     string            `json:"arch"`
	PCR      int               `json:"pcr,omitempty"`
	PCRBase  string            `json:"pcr_base"`
	Events   []Event           `json:"events"`
	PCRs     map[string]string `json:"pcrs,omitempty"`
	Quote    *Signed           `json:"quote,omitempty"`
	AK       *Key              `json:"ak,omitempty"`
	Platform *Platform         `json:"platform,omitempty"`
	GPU      *GPUReport        `json:"gpu,omitempty"`
	Mode     string            `json:"mode,omitempty"`
	// Build: the build manifest's bytes as the server read them (base64),
	// so their SHA-256 can be compared with the manifest event.
	Build []byte `json:"build,omitempty"`
	// Kind: empty for the server, KindBareMetal for the bare-metal image.
	Kind string `json:"kind,omitempty"`
	// EventLog: the firmware's TCG event log (crypto-agile format) as it
	// stood before ExitBootServices (bare metal); google-vtpm: as the
	// kernel keeps it.
	EventLog []byte `json:"event_log,omitempty"`
	// Steering: what steers the model, a steer.Info, when SteerEvent is measured; that event's digest holds it.  (As JSON: a server that can't
	// steer has nothing of package steer.)
	Steering json.RawMessage `json:"steering,omitempty"`
	// SteeringFiles: the same where each request chooses, a steer.List: all that it chooses from.
	SteeringFiles json.RawMessage `json:"steering_files,omitempty"`
	// Note: for whoever reads it. Nobody signs it, and nothing is decided by it.
	Note string `json:"note,omitempty"`
}

// NoteWithoutTLS is in evidence with no key of HTTPS among its measurements.
const NoteWithoutTLS = "This server measured no TLS key.  The evidence shows what the machine that made it runs.  It doesn't show that your connection ends " +
	"in that machine: somebody in between could have passed it on.  What ties an answer to it is a receipt signed with the receipt key measured here (exact mode)."

// Replay extends the events onto base and returns the PCR value they give.
func Replay(base []byte, events []Event) ([]byte, error) {
	v := append([]byte(nil), base...)
	for _, e := range events {
		d, err := hex.DecodeString(e.SHA256)
		if err != nil || len(d) != sha256.Size {
			return nil, fmt.Errorf("event %s: sha256 %q is not 32 bytes of hex", e.Name, e.SHA256)
		}
		h := sha256.New()
		h.Write(v)
		h.Write(d)
		v = h.Sum(nil)
	}
	return v, nil
}

// CheckEventNames: the required events in order, then optional ones in
// their order, each at most once.
func CheckEventNames(events []Event) error {
	if len(events) < len(RequiredEvents) {
		return fmt.Errorf("%d events, want at least %d", len(events), len(RequiredEvents))
	}
	for i, n := range RequiredEvents {
		if events[i].Name != n {
			return fmt.Errorf("event %d is %q, want %q", i, events[i].Name, n)
		}
	}
	j := 0
	for _, e := range events[len(RequiredEvents):] {
		for j < len(OptionalEvents) && OptionalEvents[j] != e.Name {
			j++
		}
		if j == len(OptionalEvents) {
			return fmt.Errorf("unexpected event %q", e.Name)
		}
		j++
	}
	return nil
}

// QualifyingData is what the TPM signs as extraData for a nonce: its SHA-256,
// so a nonce of any length fits the TPM's limit.
func QualifyingData(nonce []byte) []byte {
	s := sha256.Sum256(nonce)
	return s[:]
}

// A nonce has 16 to 64 bytes. The upper limit is also what keeps the two
// things apart that the hardware signs in the same place: SHA-256 of a nonce,
// and ReceiptBinding, a SHA-256 of 79 bytes.
const MinNonce, MaxNonce = 16, 64

// ReceiptBinding is what the no-OS image has the hardware sign in place of
// QualifyingData(nonce) when it is asked for evidence for a receipt it wrote:
// SHA-256 of a tag, of the nonce's SHA-256 and of the receipt's. The image has
// no TLS and no key of its own; this ties the answer to its evidence.
func ReceiptBinding(nonce []byte, receipt [sha256.Size]byte) []byte {
	b := append([]byte("TIE receipt v1\x00"), QualifyingData(nonce)...)
	s := sha256.Sum256(append(b, receipt[:]...))
	return s[:]
}

// UserData is the 64 bytes written into the Azure HCL report for a nonce.
func UserData(nonce []byte) []byte {
	u := make([]byte, 64)
	copy(u, QualifyingData(nonce))
	return u
}

// What evidence may have: the largest there is, with an event log, the certificates and a manifest of 1 MiB, stays far below.
const (
	maxEvidence       = 16 << 20
	maxEvidenceValues = 1 << 16
)

// ReadEvidence reads evidence that a server gave, or a file.  Whoever made it may be the one that it's to be checked against, and
// a list of numbers takes a hundred times its text once it's read: so it's counted first.
func ReadEvidence(raw []byte) (*Evidence, error) {
	switch {
	case len(raw) > maxEvidence:
		return nil, fmt.Errorf("longer than %d bytes", maxEvidence)
	case !utf8.Valid(raw):
		return nil, errors.New("not UTF-8")
	}
	values, quoted := 0, false
	for i := 0; i < len(raw); i++ {
		switch c := raw[i]; {
		case c == '"':
			quoted = !quoted
		case quoted && c == '\\':
			i++
		case !quoted && (c == ',' || c == '[' || c == '{'):
			if values++; values > maxEvidenceValues {
				return nil, fmt.Errorf("more than %d values", maxEvidenceValues)
			}
		}
	}
	ev := new(Evidence)
	if err := once.Unmarshal(raw, ev); err != nil {
		return nil, err
	}
	return ev, nil
}
