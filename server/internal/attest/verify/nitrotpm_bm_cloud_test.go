package verify

// The no-OS GPU image on an EC2 g6.xlarge (L4, us-west-2) with NitroTPM, December 23,
// 2026, about 8:20 pm Pacific, against AWS's own root: Qwen3-0.6B Q4_K_M in exact
// mode. Evidence for a nonce, and for the receipts of two answers, as tie
// saved them. The documents name the instance, which was gone a minute later; AWS's
// signature covers that, so it can't be taken out.

import (
	"encoding/hex"
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// nitroBMImage is the Authenticode SHA-384 of the BOOTX64.EFI that ran.
const nitroBMImage = "b084e3506fbeace36311f2205069a4f1f1388bf1606fc57ca616252d7e44764c58af285c7dfafeb7246085d6ca4e62a3"

func TestCloudNitroTPMBareMetal(t *testing.T) {
	read := func(name string) []byte { return must(os.ReadFile("testdata/nitrotpm-bm-" + name)) }
	recorded := time.Date(2026, 12, 24, 4, 21, 0, 0, time.UTC)
	exp := Expect{Manifest: read("BUILD.JSON"), Now: recorded, Platforms: []string{"nitrotpm"},
		ImageDigests: []string{nitroBMImage}, ConfigSHA256: hexSHA(string(read("LLM.CFG")))}
	check := func(change func(*attest.Evidence, *Expect)) *Result {
		ev, nonce := load(t, "nitrotpm-bm")
		e := exp
		e.Nonce = nonce
		if change != nil {
			change(ev, &e)
		}
		return Verify(ev, e)
	}
	r := check(nil)
	wantNone(t, r)
	for _, s := range []string{"chained to AWS's Nitro root", "event log replays to the signed PCR 4", "boot image is the expected BOOTX64.EFI (Authenticode sha384 " + nitroBMImage,
		"measured LLM.CFG is the expected one", "is the manifest's model", "measured GPU firmware 00da3fd9b41db8af… is the manifest's"} {
		hasCheck(t, r, "ok", s)
	}
	other := strings.Repeat("ab", 48)
	onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ImageDigests = []string{other} }), "boot image is the expected")
	onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ConfigSHA256 = other[:64] }), "measured LLM.CFG is the expected one")
	onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.ModelSHA256 = other[:64] }), "measured model is the expected one")
	onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.Platforms = nil }), "platform nitrotpm is not accepted")
	onlyFail(t, check(func(_ *attest.Evidence, e *Expect) { e.Now = recorded.Add(4 * time.Hour) }), "has expired")
	mustFail(t, check(func(ev *attest.Evidence, _ *Expect) { ev.Events[3].SHA256 = other[:64] }), "events replay to the signed PCR 15")
	mustFail(t, check(func(ev *attest.Evidence, _ *Expect) { ev.Kind = "" }), "it holds the nonce")
	// a measurement of a later release: not verified, and what to do about it; one that is known but
	// in the wrong place is said as before
	r = check(func(ev *attest.Evidence, _ *Expect) { ev.Events[3].Name = "next\x1b[2J" })
	mustFail(t, r, `this version of tie doesn't know "next\x1b[2J"`)
	mustFail(t, r, "Update tie")
	hasCheck(t, r, "ok", "events replay to the signed PCR 15")
	mustFail(t, check(func(ev *attest.Evidence, _ *Expect) {
		ev.Events = append(ev.Events, attest.Event{Name: "next", SHA256: other[:64]})
	}), "Update tie")
	mustFail(t, check(func(ev *attest.Evidence, _ *Expect) { ev.Events[3].Name = "ple" }), "events: config, manifest, model, ple")

	for _, name := range []string{"capital", "sampled"} {
		answer, request := read(name+"-answer.json"), read(name+"-request.json")
		ev, nonce := load(t, "nitrotpm-bm-"+name)
		live := exp
		live.Nonce = nonce
		wantNone(t, VerifyReceipt(answer, request, ev, live))
		e := exp
		e.Now = time.Time{} // years later, and without the nonce, the document's own time counts
		r := VerifyReceipt(answer, request, ev, e)
		wantNone(t, r)
		hasCheck(t, r, "ok", "it holds the hash of the nonce and the receipt")
		onlyFail(t, VerifyReceipt([]byte(strings.Replace(string(answer), `"content":"`, `"content":"X`, 1)), request, ev, e), "the answer's text")
		onlyFail(t, VerifyReceipt(answer, append(request, ' '), ev, e), "made for the given request")
		plain, _ := load(t, "nitrotpm-bm")
		mustFail(t, VerifyReceipt(answer, request, plain, e), "made for a nonce alone")
		// the plain document, called evidence for this receipt
		sum := must(hex.DecodeString(ev.Receipt))
		plain.Receipt = hex.EncodeToString(sum)
		mustFail(t, VerifyReceipt(answer, request, plain, e), "it holds the hash of the nonce and the receipt")
	}
	// one receipt's evidence for the other
	a, _ := load(t, "nitrotpm-bm-capital")
	mustFail(t, VerifyReceipt(read("sampled-answer.json"), nil, a, exp), "evidence for this receipt")
}
