package verify

import (
	"strings"
	"testing"
)

// What nothing was compared with is said: a pass without a word would read as if
// it had been.
func TestNotComparedIsSaid(t *testing.T) {
	ev, nonce := load(t, "aws-snp")
	warnings := func(e Expect) string {
		e.Nonce, e.Now = nonce, awsRecorded
		var w []string
		r := Verify(ev, e)
		if !r.OK() {
			t.Fatalf("%q", failedChecks(r))
		}
		for _, c := range r.Checks {
			if c.Status == "warn" {
				w = append(w, c.What)
			}
		}
		return strings.Join(w, "\n")
	}
	w := warnings(Expect{})
	for _, want := range []string{"the build manifest is the server's own", "NOT compared with anything: it is the program that answers", "SEV-SNP firmware level NOT judged", "not pinned (the cloud's guest firmware"} {
		if !strings.Contains(w, want) {
			t.Errorf("no warning %q in\n%s", want, w)
		}
	}
	bm, bmNonce := load(t, "azure-bm")
	e := bmExpect(t, bmNonce)
	e.ConfigSHA256 = ""
	r := Verify(bm, e)
	hasCheck(t, r, "warn", "PCR 2 not pinned")
	hasCheck(t, r, "warn", "LLM.CFG NOT compared")
	if w := warnings(Expect{Manifest: ev.Build, ServerSHA256: ev.Events[1].SHA256, SNPMeasurements: []string{awsMeasurement}}); strings.Contains(w, "ompared") || strings.Contains(w, "manifest") {
		t.Errorf("everything was given, and still:\n%s", w)
	}
}
