package verify

// Every value a client can pin, against every kind of evidence: a right value
// passes, a wrong one fails, and one the evidence cannot show fails too. None
// is ignored.

import (
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

func TestPinsNeverIgnored(t *testing.T) {
	pins := []struct {
		name string
		set  func(*Expect, string)
	}{
		{"snp-measurement", func(e *Expect, v string) { e.SNPMeasurements = []string{v} }},
		{"image-digest", func(e *Expect, v string) { e.ImageDigests = []string{v} }}, // --efi FILE gives one too
		{"tdx-measurement", func(e *Expect, v string) { e.TDXMeasurements = []string{v} }},
		{"rtmr", func(e *Expect, v string) { e.RTMRs = map[int]string{2: v} }},
		{"config", func(e *Expect, v string) { e.ConfigSHA256 = v }},
		{"pcr", func(e *Expect, v string) { e.PCRs = map[int]string{4: v} }},
		{"engine-sha256", func(e *Expect, v string) { e.EngineSHA256 = v }},
		{"server-sha256", func(e *Expect, v string) { e.ServerSHA256 = v }},
		{"model-sha256", func(e *Expect, v string) { e.ModelSHA256 = v }},
		{"ple-sha256", func(e *Expect, v string) { e.FileSHA256 = map[string]string{"ple": v} }},
		{"draft-sha256", func(e *Expect, v string) { e.FileSHA256 = map[string]string{"draft": v} }},
		{"kev-sha256", func(e *Expect, v string) { e.FileSHA256 = map[string]string{"kev": v} }},
		{"tls-key", func(e *Expect, v string) { e.TLSKey = v }},
	}
	fake := newFakeTDX()
	tdx := Expect{Now: tdxDay}
	tdx.tdxRoots = fake.expect().tdxRoots
	tdx.TDXMeasurements = []string{tdxMRTD} // an RTMR counts only with it (TestCloudTDX)
	google := newFakeGoogle(t)
	googleExp := google.expect()
	recording := func(name string) func(*testing.T) (*attest.Evidence, []byte) {
		return func(t *testing.T) (*attest.Evidence, []byte) { return load(t, name) }
	}
	for _, p := range []struct {
		name string
		load func(*testing.T) (*attest.Evidence, []byte)
		exp  Expect
		// right values by pin; "-" is taken from the evidence. A pin not here
		// is one this evidence has nothing for: every value of it is refused.
		right map[string]string
	}{
		{"aws sev-snp", recording("aws-snp"), Expect{Now: awsRecorded},
			map[string]string{"snp-measurement": awsMeasurement, "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"gcp sev-snp", recording("gcp-snp"), Expect{Now: gcpRecorded},
			map[string]string{"snp-measurement": gcpMeasurement, "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"azure container", recording("azure-snp-tls"), Expect{Now: recordedTLS},
			map[string]string{"snp-measurement": azureMeasurement, "pcr": "-", "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"azure bare metal", recording("azure-bm"), Expect{Now: bmRecorded},
			map[string]string{"snp-measurement": azureMeasurement, "image-digest": bmImage, "config": bmConfig, "pcr": "-"}},
		{"tdx (a test signer)", func(t *testing.T) (*attest.Evidence, []byte) {
			nonce := []byte("0123456789abcdef")
			return must(fake.open(t, "weights").Evidence(nonce, nil)), nonce
		}, tdx, map[string]string{"tdx-measurement": tdxMRTD, "rtmr": tdxRTMR, "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"azure tdx", recording("azure-tdx"), Expect{Now: azureTDXRecorded},
			map[string]string{"tdx-measurement": azureMRTD, "rtmr": strings.Repeat("00", 48), "pcr": "-", "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"aws nitrotpm", recording("nitrotpm"), Expect{Now: nitroRecorded, Platforms: []string{"nitrotpm"}},
			map[string]string{"pcr": nitroPCR4, "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"google-vtpm (a test signer)", func(t *testing.T) (*attest.Evidence, []byte) {
			nonce := []byte("0123456789abcdef")
			return google.evidence(t, nonce), nonce
		}, googleExp, map[string]string{"pcr": "-", "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
		{"bare metal, no platform", recording("qemu-bm"), Expect{AllowNoPlatform: true},
			map[string]string{"image-digest": qemuImage, "config": "-", "pcr": "-"}},
		{"container, no platform", func(t *testing.T) (*attest.Evidence, []byte) {
			ev, nonce := load(t, "azure-snp-tls")
			ev.Platform = nil
			return ev, nonce
		}, Expect{AllowNoPlatform: true, Now: recordedTLS},
			map[string]string{"pcr": "-", "engine-sha256": "-", "server-sha256": "-", "model-sha256": "-", "tls-key": "-"}},
	} {
		t.Run(p.name, func(t *testing.T) {
			ev, nonce := p.load(t)
			p.exp.Nonce = nonce
			before := failedChecks(Verify(ev, p.exp))
			// what fails with the pin set and did not without it
			added := func(set func(*Expect, string), v string) []string {
				e := p.exp
				set(&e, v)
				return slices.DeleteFunc(failedChecks(Verify(ev, e)), func(f string) bool { return slices.Contains(before, f) })
			}
			fromEvidence := func(pin string) string {
				if pin == "pcr" {
					return ev.PCRs["4"]
				}
				name, _, _ := strings.Cut(pin, "-")
				for _, e := range ev.Events {
					if e.Name == name {
						return e.SHA256
					}
				}
				return ""
			}
			wrong := strings.Repeat("5a", 32)
			for _, pin := range pins {
				right, has := p.right[pin.name]
				if right == "-" {
					right = fromEvidence(pin.name)
				}
				if has && right == "" {
					t.Fatalf("%s: no right value", pin.name)
				}
				if has {
					if f := added(pin.set, right); len(f) != 0 {
						t.Errorf("%s: the right value fails: %q", pin.name, f)
					}
				}
				if f := added(pin.set, wrong); len(f) != 1 {
					t.Errorf("%s: a wrong value, or one this evidence cannot show: want one more failed check, got %q", pin.name, f)
				}
			}
			// a PCR the quote does not cover: served beside it, nobody signed the value
			if ev.Quote != nil {
				ev.PCRs["10"] = wrong
				pcr10 := func(e *Expect, v string) { e.PCRs = map[int]string{10: v} }
				for _, v := range []string{wrong, ""} {
					if f := added(pcr10, v); len(f) != 1 || !strings.Contains(f[0], "PCR 10") {
						t.Errorf("an unquoted PCR pinned to %q: %q", v, f)
					}
				}
			}
		})
	}
}
