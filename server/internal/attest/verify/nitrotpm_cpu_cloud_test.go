package verify

// The no-OS image for CPUs on three EC2 instances with NitroTPM, us-west-2, December 24,
// 2026, about 3 pm Pacific, against AWS's own root: Qwen3-4B Q4_K_M in exact mode, one
// AMI for Intel and AMD and one for Graviton. For each, evidence for a nonce and for
// the receipt of an answer, as tie saved them. The documents name instances that were
// gone minutes later; AWS's signature covers that, so it can't be taken out.

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

func TestCloudNitroTPMCPU(t *testing.T) {
	for name, c := range map[string]struct {
		arch, boot string
		at         time.Time
	}{
		"intel":    {"amd64", "BOOTX64.EFI", time.Date(2026, 12, 24, 22, 44, 0, 0, time.UTC)}, // c7i.xlarge
		"amd":      {"amd64", "BOOTX64.EFI", time.Date(2026, 12, 24, 22, 51, 0, 0, time.UTC)}, // c7a.xlarge
		"graviton": {"arm64", "BOOTAA64.EFI", time.Date(2026, 12, 24, 23, 5, 0, 0, time.UTC)}, // c7g.xlarge
	} {
		t.Run(name, func(t *testing.T) {
			recorded := c.at
			read := func(name string) []byte { return must(os.ReadFile("testdata/nitrotpm-cpu-" + name)) }
			var image struct { // what the build wrote beside the image
				SHA384   string `json:"image_digest_sha384"`
				Config   string `json:"config"`
				Manifest string `json:"manifest"`
			}
			if err := json.Unmarshal(read(c.arch+"-expect.json"), &image); err != nil {
				t.Fatal(err)
			}
			exp := Expect{Manifest: []byte(image.Manifest), Now: recorded, Platforms: []string{"nitrotpm"},
				ImageDigests: []string{image.SHA384}, ConfigSHA256: hexSHA(image.Config)}
			check := func(change func(*attest.Evidence, *Expect)) *Result {
				ev, nonce := load(t, "nitrotpm-cpu-"+name)
				e := exp
				e.Nonce = nonce
				if change != nil {
					change(ev, &e)
				}
				return Verify(ev, e)
			}
			r := check(nil)
			wantNone(t, r)
			for _, s := range []string{"chained to AWS's Nitro root", "event log replays to the signed PCR 4", "events: config, manifest, model",
				"boot image is the expected " + c.boot + " (Authenticode sha384 " + image.SHA384, "measured LLM.CFG is the expected one", "is the manifest's model"} {
				hasCheck(t, r, "ok", s)
			}
			other := strings.Repeat("ab", 48)
			onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ImageDigests = []string{other} }), "boot image is the expected")
			onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ConfigSHA256 = other[:64] }), "measured LLM.CFG is the expected one")
			onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ModelSHA256 = other[:64] }), "measured model is the expected one")
			onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.Platforms = nil }), "platform nitrotpm is not accepted")
			onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.Now = recorded.Add(6 * time.Hour) }), "has expired")
			mustFail(t, check(func(ev *attest.Evidence, _ *Expect) { ev.Events[2].SHA256 = other[:64] }), "events replay to the signed PCR 15")
			// a GPU's firmware that nobody measured
			mustFail(t, check(func(ev *attest.Evidence, _ *Expect) {
				ev.Events = append(ev.Events, attest.Event{Name: "firmware", SHA256: other[:64]})
			}), "events replay to the signed PCR 15")

			answer, request := read(name+"-answer.json"), read(name+"-request.json")
			ev, nonce := load(t, "nitrotpm-cpu-"+name+"-receipt")
			live := exp
			live.Nonce = nonce
			wantNone(t, VerifyReceipt(answer, request, ev, live))
			e := exp
			e.Now = time.Time{} // years later, and without the nonce, the document's own time counts
			r = VerifyReceipt(answer, request, ev, e)
			wantNone(t, r)
			hasCheck(t, r, "ok", "it holds the hash of the nonce and the receipt")
			onlyFail(t, VerifyReceipt([]byte(strings.Replace(string(answer), `"content":"`, `"content":"X`, 1)), request, ev, e), "the answer's text")
			onlyFail(t, VerifyReceipt(answer, append(request, ' '), ev, e), "made for the given request")
			plain, _ := load(t, "nitrotpm-cpu-"+name)
			mustFail(t, VerifyReceipt(answer, request, plain, e), "made for a nonce alone")
		})
	}
}
