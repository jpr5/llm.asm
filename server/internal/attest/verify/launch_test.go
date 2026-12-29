package verify

import (
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Azure's launch measurement on the evidence recorded there, live and with
// receipts: pinned, one TIE has seen, and one nobody vouches for.
func TestAzureLaunchMeasurement(t *testing.T) {
	seen := SeenOnAzure
	defer func() { SeenOnAzure = seen }()
	other := strings.Repeat("5a", 48)
	for _, c := range []struct {
		name, option, value string
		at                  time.Time
		pin                 func(*Expect, string)
		id                  []string // what fails on the recording anyway (azure_tdx_test.go)
		receipt             bool
	}{
		{"azure-snp-receipt", "--snp-measurement ", azureMeasurement, time.Date(2026, 12, 23, 4, 50, 0, 0, time.UTC),
			func(e *Expect, v string) { e.SNPMeasurements = []string{v} }, nil, true},
		{"azure-bm", "--snp-measurement ", azureMeasurement, bmRecorded,
			func(e *Expect, v string) { e.SNPMeasurements = []string{v} }, nil, false},
		{"azure-tdx", "--tdx-measurement ", azureMRTD, azureTDXRecorded,
			func(e *Expect, v string) { e.TDXMeasurements = []string{v} }, []string{noID}, true},
	} {
		ev, nonce := load(t, c.name)
		checks := map[string]func(pin string) *Result{"live": func(pin string) *Result {
			e := Expect{Nonce: nonce, Now: c.at, PCRBases: recordedBases}
			if pin != "" {
				c.pin(&e, pin)
			}
			return Verify(ev, e)
		}}
		if c.receipt {
			answer := must(os.ReadFile("testdata/" + c.name + "-answer.json"))
			checks["receipt"] = func(pin string) *Result {
				e := Expect{Now: c.at, PCRBases: recordedBases}
				if pin != "" {
					c.pin(&e, pin)
				}
				return VerifyReceipt(answer, nil, ev, e)
			}
		}
		for how, check := range checks {
			t.Run(c.name+" "+how, func(t *testing.T) {
				// fails: exactly these, besides the recording's own
				fails := func(r *Result, want ...string) {
					t.Helper()
					got := failedChecks(r)
					for _, w := range append(slices.Clone(c.id), want...) {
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
				SeenOnAzure = seen
				r := check("")
				fails(r)
				hasCheck(t, r, "ok", c.value+" is not pinned, but it equals the value TIE saw on Azure (westus, ")
				hasCheck(t, r, "ok", "2026); Microsoft publishes none")
				r = check(c.value)
				fails(r)
				hasCheck(t, r, "ok", c.value+" is an accepted one")
				fails(check(other), "is an accepted one") // on the list, but not what the client asked for
				if c.name == "azure-tdx" {                // a pinned RTMR counts with a listed MRTD, since that is checked
					for rtmr, want := range map[string][]string{strings.Repeat("00", 48): nil, other: {"RTMR2 equals"}} {
						e := Expect{Nonce: nonce, Now: c.at, PCRBases: recordedBases}
						e.RTMRs = map[int]string{2: rtmr}
						fails(Verify(ev, e), want...)
					}
				}

				SeenOnAzure = nil
				fails(check(""), c.option+c.value) // the line gives the option to pin it
				fails(check(c.value))
				// a value seen on the other platform does not count
				for _, s := range seen {
					if s.Value != c.value {
						SeenOnAzure = append(SeenOnAzure, SeenMeasurement{ev.Platform.Type, s.Value, s.Where, s.When})
					} else {
						SeenOnAzure = append(SeenOnAzure, SeenMeasurement{"tdx", s.Value, s.Where, s.When})
					}
				}
				fails(check(""), "neither pinned nor one TIE has seen")
			})
		}
	}
}

// AWS's launch measurement on the evidence recorded there, live and with a
// receipt: one TIE has seen passes and says where, any other is a warning and no
// failure, and a pinned value is the only one that counts.
func TestAWSLaunchMeasurement(t *testing.T) {
	seen := SeenOnAWS
	defer func() { SeenOnAWS = seen }()
	const known, unknown = awsMeasurement + " is not pinned, but it equals the value TIE saw on AWS (us-east-2, ", awsMeasurement + " not pinned (the cloud's guest firmware"
	live, nonce := load(t, "aws-snp")
	saved, _ := load(t, "aws-snp-receipt")
	answer := must(os.ReadFile("testdata/aws-snp-receipt-answer.json"))
	for how, check := range map[string]func(pins ...string) *Result{
		"live": func(pins ...string) *Result {
			return Verify(live, Expect{Nonce: nonce, Now: awsRecorded, SNPMeasurements: pins})
		},
		"receipt": func(pins ...string) *Result {
			return VerifyReceipt(answer, nil, saved, Expect{Now: time.Date(2026, 12, 23, 4, 2, 0, 0, time.UTC), SNPMeasurements: pins})
		},
	} {
		t.Run(how, func(t *testing.T) {
			ok := func(r *Result) *Result {
				t.Helper()
				if !r.OK() {
					t.Errorf("%q", failedChecks(r))
				}
				return r
			}
			SeenOnAWS = seen
			r := ok(check())
			hasCheck(t, r, "ok", known)
			for _, c := range r.Checks {
				if strings.Contains(c.What, "not pinned (the cloud's") {
					t.Errorf("a known value warns too: %q", c.What)
				}
			}
			hasCheck(t, ok(check(awsMeasurement)), "ok", awsMeasurement+" is an accepted one")
			if f := failedChecks(check(strings.Repeat("5a", 48))); len(f) != 1 || !strings.Contains(f[0], "is an accepted one") {
				t.Errorf("another value pinned: %q", f)
			}
			// not on the list, or seen on another platform only
			for _, l := range [][]SeenMeasurement{nil, {{attest.PlatformAzureSNP, awsMeasurement, "x", "y"}}, {{"sev-snp", strings.Repeat("5a", 48), "x", "y"}}} {
				SeenOnAWS = l
				hasCheck(t, ok(check()), "warn", unknown)
			}
		})
	}
	if got := Seen("sev-snp", false); got != nil { // tie start would say that the check refuses the rest
		t.Errorf("Seen: %q", got)
	}
}

// docs/ATTESTATION.md lists the same values.
func TestSeenOnAWSDocs(t *testing.T) {
	var table strings.Builder
	for _, s := range SeenOnAWS {
		if len(s.Value) != 96 || s.Value != strings.ToLower(s.Value) || s.Platform != "sev-snp" {
			t.Errorf("%+v", s)
		}
		table.WriteString("| `" + s.Value + "` | " + s.Where + " | " + s.When + " |\n")
	}
	doc := string(must(os.ReadFile("../../../../docs/ATTESTATION.md")))
	if !strings.Contains(doc, "|---|---|---|\n"+table.String()+"\n") {
		t.Errorf("docs/ATTESTATION.md does not have this table:\n%s", table.String())
	}
}

// Google Cloud's warn, as before.
func TestLaunchMeasurementElsewhere(t *testing.T) {
	for name, at := range map[string]time.Time{"gcp-snp": gcpRecorded, "gcp-tdx": tdxDay.AddDate(0, 0, 1)} {
		ev, nonce := load(t, name)
		r := Verify(ev, Expect{Nonce: nonce, Now: at})
		if !r.OK() {
			t.Errorf("%s: %q", name, failedChecks(r))
		}
		hasCheck(t, r, "warn", "not pinned (the cloud's guest firmware")
	}
}

// docs/ATTESTATION.md has the list as it is here.
func TestSeenOnAzureDocs(t *testing.T) {
	var table strings.Builder
	for _, s := range SeenOnAzure {
		if len(s.Value) != 96 || s.Value != strings.ToLower(s.Value) || !strings.HasPrefix(s.Platform, "azure-") || !slices.Contains(attest.Platforms, s.Platform) {
			t.Errorf("%+v", s)
		}
		table.WriteString("| `" + s.Platform + "` | `" + s.Value + "` | " + s.Where + " | " + s.When + " |\n")
	}
	doc := string(must(os.ReadFile("../../../../docs/ATTESTATION.md")))
	if !strings.Contains(doc, "|---|---|---|---|\n"+table.String()+"\n") {
		t.Errorf("docs/ATTESTATION.md does not have this table:\n%s", table.String())
	}
}

// Azure's platform report has to be made for the nonce on a live server. In saved
// evidence an older one is a warning. The two recordings are of one VM, so one's
// report fits the other's vTPM key.
func TestAzureReportAge(t *testing.T) {
	ev, nonce := load(t, "azure-snp-receipt")
	other, _ := load(t, "azure-snp-receipt-restart")
	live := Expect{Nonce: nonce, Now: time.Date(2026, 12, 23, 4, 50, 0, 0, time.UTC), PCRBases: recordedBases}
	saved := live
	saved.Saved = true
	const fresh, warning = "platform report is fresh", "platform report NOT made for this nonce"
	ev.Platform.UserData = "" // the hardware signed the user data in the report; this field is the server's
	if r := Verify(ev, live); !r.OK() {
		t.Fatalf("%q", failedChecks(r))
	}
	ev.Platform = other.Platform
	onlyFail(t, Verify(ev, saved), fresh) // it says it is for another nonce
	ev.Platform.UserData = ""
	onlyFail(t, Verify(ev, live), fresh)
	answer := must(os.ReadFile("testdata/azure-snp-receipt-answer.json"))
	for _, r := range []*Result{Verify(ev, saved), VerifyReceipt(answer, nil, ev, Expect{Now: live.Now, PCRBases: recordedBases})} {
		if !r.OK() {
			t.Fatalf("%q", failedChecks(r))
		}
		hasCheck(t, r, "warn", warning)
	}
}
