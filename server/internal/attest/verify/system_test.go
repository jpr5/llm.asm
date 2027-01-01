package verify

import (
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

// Every verdict on a VM with an operating system says what shows that system, or that nothing does; one on an image without says nothing of it.
func TestSystemIsNamed(t *testing.T) {
	const asItSays = "the VM's operating system is as it says"
	want := map[string]string{
		"aws-snp":           asItSays + ": the launch measurement is the firmware's alone",
		"gcp-snp":           asItSays + ": the launch measurement is the firmware's alone",
		"azure-snp-receipt": asItSays + ": not pinned here: --pcr 4=HEX, --pcr 7=HEX",
		"gcp-tdx":           "the VM's operating system: the kernel is pinned",
		"nitrotpm":          asItSays + ": not pinned here: --pcr 8=HEX, --pcr 9=HEX",
		"azure-tdx":         asItSays + ": not pinned here: --pcr 4=HEX, --pcr 7=HEX",
		"made-tdx-gpu":      asItSays + ", and so is the NVIDIA driver that asked the GPU: not pinned here: --rtmr 1=HEX",
		"azure-bm":          "", "gcp-bm": "", "nitrotpm-bm": "",
	}
	for _, s := range evidenceSamples(t) {
		name, _, _ := strings.Cut(s.name, ",")
		says, known := want[name]
		if ev := s.ev(); ev.Kind == "" != (says != "") && known {
			t.Errorf("%s: kind %q", name, ev.Kind)
		}
		if !known {
			if name != "google-g4-noos-gpu" {
				t.Errorf("%s: what does it say of the system?", name)
			}
			continue
		}
		var got []string
		for _, c := range s.check(nil).Checks {
			if strings.Contains(c.What, "operating system") {
				got = append(got, c.What)
			}
		}
		if says == "" && len(got) > 0 || says != "" && (len(got) != 1 || !strings.HasPrefix(got[0], says)) {
			t.Errorf("%s: %q, not %q", name, got, says)
		}
	}
	r := &Result{}
	checkSystem(r, &attest.Evidence{Platform: &attest.Platform{Type: attest.PlatformNitroTPM}}, Expect{PCRs: map[int]string{4: "aa", 7: "aa"}},
		func(p int) string { return map[bool]string{true: "00aa", false: "0000"}[p == 4 || p == 7 || p == 12] })
	if !hasLine(r, "warn", "not pinned here: --pcr 12=HEX") {
		t.Errorf("the command line beside a kernel in one file: %q", r.Checks)
	}
}
