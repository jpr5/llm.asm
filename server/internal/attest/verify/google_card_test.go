package verify

import (
	"bytes"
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
// google-g4-noos-595-gpu.json: the same of another start that day, with NVIDIA's firmware 595.112.07 (da580e41).
func TestGPUSessionOfACard(t *testing.T) {
	t.Run("610.57.04", func(t *testing.T) { testSessionOfACard(t, "google-g4-noos-gpu.json", "610.57.04", nil) })
	// its report names the version of the boot code, which NVIDIA's values for this VBIOS ask for
	t.Run("595.112.07", func(t *testing.T) { testSessionOfACard(t, "google-g4-noos-595-gpu.json", "595.112.07", []byte{3}) })
}

func testSessionOfACard(t *testing.T, file, driver string, minSVN []byte) {
	raw := must(os.ReadFile("testdata/" + file))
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
	if facts.VBIOS != "98.02.C4.00.02" || strings.TrimRight(string(facts.Fields[gpuDriverVersion].Value), "\x00") != driver {
		t.Errorf("VBIOS %s, driver %q", facts.VBIOS, facts.Fields[gpuDriverVersion].Value)
	}
	if v := bytes.TrimRight(facts.Fields[37].Value, "\x00"); !bytes.Equal(v, minSVN) {
		t.Errorf("the boot code's version: %x", v)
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
