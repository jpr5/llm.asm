package verify

import (
	"encoding/hex"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// testdata/google-g4-noos-gpu.json is the GPU's half of the evidence that our no-OS image gave on a real
// card in confidential mode (Google's g4-standard-48, December 25, 2026, commit b5ff6cc6, driver of our own): its
// report, its certificates, and what it signed when the session was opened. Google's half names the project
// and the VM, so it isn't here. gpu/cc/record/g4-console.txt is the console of a start of the same day.
func TestGPUSessionOfACard(t *testing.T) {
	raw := must(os.ReadFile("testdata/google-g4-noos-gpu.json"))
	load := func() *attest.Evidence {
		ev := new(attest.Evidence)
		if err := json.Unmarshal(raw, ev); err != nil {
			t.Fatal(err)
		}
		return ev
	}
	exp := Expect{Nonce: must(hex.DecodeString(load().Nonce)), Now: time.Date(2026, 12, 25, 18, 0, 0, 0, time.UTC)}
	check := func(change func(ev *attest.Evidence)) []string {
		ev, r := load(), &Result{}
		change(ev)
		verifyGPU(r, ev, exp)
		return failedChecks(r)
	}
	if f := check(func(*attest.Evidence) {}); len(f) != 0 {
		t.Fatalf("%q", f)
	}
	facts := must(ReadGPU(load().GPU, exp.Now))
	if facts.VBIOS != "98.02.C4.00.02" || !strings.HasPrefix(string(facts.Fields[gpuDriverVersion].Value), "610.57.04\x00") && string(facts.Fields[gpuDriverVersion].Value) != "610.57.04" {
		t.Errorf("VBIOS %s, driver %q", facts.VBIOS, facts.Fields[gpuDriverVersion].Value)
	}
	bit := func(b []byte, at int) []byte { c := slices.Clone(b); c[(at+len(c))%len(c)] ^= 1; return c }
	const signed, nonce, session = "GPU report signed by that key", "GPU report made for this nonce", "the other end of this start's session"
	for name, c := range map[string]struct {
		change func(ev *attest.Evidence)
		line   string
	}{
		"a measurement":           {func(ev *attest.Evidence) { ev.GPU.Report = bit(ev.GPU.Report, 1000) }, signed},
		"the report's nonce":      {func(ev *attest.Evidence) { ev.GPU.Report = bit(ev.GPU.Report, 10) }, nonce},
		"the report's signature":  {func(ev *attest.Evidence) { ev.GPU.Report = bit(ev.GPU.Report, -10) }, signed},
		"the key exchange":        {func(ev *attest.Evidence) { ev.GPU.Session = bit(ev.GPU.Session, 200) }, session},
		"its signature":           {func(ev *attest.Evidence) { ev.GPU.Session = bit(ev.GPU.Session, -10) }, session},
		"no key exchange":         {func(ev *attest.Evidence) { ev.GPU.Session = nil }, session},
		"what the image measured": {func(ev *attest.Evidence) { ev.Events[0].SHA256 = strings.Repeat("ab", 32) }, nonce},
		"the session it measured": {func(ev *attest.Evidence) { ev.Events[4].SHA256 = strings.Repeat("ab", 32) }, session},
		"measured, and signed not": {func(ev *attest.Evidence) {
			ev.GPU.Session = bit(ev.GPU.Session, 200)
			ev.Events[4].SHA256 = hexSHA(string(ev.GPU.Session))
		}, session},
	} {
		if f := check(c.change); !slices.ContainsFunc(f, func(s string) bool { return strings.Contains(s, c.line) }) {
			t.Errorf("%s changed: %q", name, f)
		}
	}
	other, _ := nvidiaSample(t, "google-g4-gpu.json") // another genuine GPU of the same kind
	if f := check(func(ev *attest.Evidence) { ev.GPU.Report, ev.GPU.Chain = other.Report, other.Chain }); len(f) < 2 {
		t.Errorf("another GPU's report: %q", f)
	}
}
