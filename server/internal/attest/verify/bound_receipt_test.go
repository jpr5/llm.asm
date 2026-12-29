package verify

// Receipts of the no-OS image: evidence made for one receipt, on Google Cloud's
// TDX (made up, as in baremetal_tdx_test.go). The same on Azure is in
// baremetal_sim_test.go.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

func TestBoundReceipt(t *testing.T) {
	f := newFakeTDX()
	image := []byte("MZ the genuine BOOTX64.EFI")
	live := f.expect()
	live.TLSKey, live.RTMRs, live.TDXMeasurements = "", nil, nil
	live.ImageDigests, live.ConfigSHA256 = []string{hex.EncodeToString(sha384(image))}, hexSHA(bmCfg)
	saved := live
	saved.Nonce = nil
	boot := tdxBoot{mrtd: gcpMRTD, ran: bootedOnTDX(image), files: [3]string{bmCfg, snpManifest(), "weights"}, kind: attest.KindBareMetal}
	evidence := func(receipt string) *attest.Evidence {
		b := boot
		b.receipt = receipt
		return b.evidence(t, f, live.Nonce)
	}
	const request = `{"messages":[]}`
	const text = "The Rhine,\nand <the> Rhone."
	receipt := strings.Replace(unsigned("weights", request), `"finish_reason":"stop"`, `"finish_reason":"stop","text_sha256":"`+hexSHA(text)+`"`, 1)
	answer := func(receipt string) string {
		return `{"id":"x","choices":[{"index":0,"message":{"role":"assistant","content":` + string(must(json.Marshal(text))) + `},"finish_reason":"stop"}],"receipt":` + receipt + `}`
	}
	check := func(raw string, ev *attest.Evidence, exp Expect) *Result {
		return VerifyReceipt([]byte(raw), []byte(request), ev, exp)
	}

	ev := evidence(receipt)
	for _, exp := range []Expect{live, saved} {
		r := check(answer(receipt), ev, exp)
		wantNone(t, r)
		hasCheck(t, r, "ok", "REPORT_DATA starts with the hash of the nonce and the receipt")
		hasCheck(t, r, "ok", "the answer's text, and why it ends, are the ones it was made for")
		r = check(receipt, ev, exp)
		wantNone(t, r)
		hasCheck(t, r, "info", "there is none here to compare it with")
	}
	other := live
	other.Nonce = []byte(strings.Repeat("m", 32))
	mustFail(t, check(receipt, ev, other), "nonce is ours")

	t.Run("evidence for a nonce alone is none for a receipt", func(t *testing.T) {
		plain := evidence("")
		wantNone(t, Verify(plain, live))
		mustFail(t, check(receipt, plain, live), "made for a nonce alone")
		mustFail(t, check(receipt, plain, saved), "made for a nonce alone")
		claimed := *plain // and saying otherwise changes nothing
		claimed.Receipt = hexSHA(receipt)
		onlyFail(t, check(receipt, &claimed, live), "REPORT_DATA starts with")
	})
	t.Run("evidence for a receipt is none for a nonce alone", func(t *testing.T) {
		mustFail(t, Verify(ev, live), "this was made for a receipt too")
		hidden := *ev
		hidden.Receipt = ""
		onlyFail(t, Verify(&hidden, live), "REPORT_DATA starts with")
		mustFail(t, check(receipt, &hidden, live), "made for a nonce alone")
	})
	t.Run("a nonce too long", func(t *testing.T) {
		// SHA-256 of these 79 bytes is what the hardware signed for the receipt
		h, n := sha256.Sum256([]byte(receipt)), sha256.Sum256(live.Nonce)
		long := append(append([]byte("TIE receipt v1\x00"), n[:]...), h[:]...)
		if string(attest.QualifyingData(long)) != string(attest.ReceiptBinding(live.Nonce, h)) {
			t.Fatal("not the bytes the binding is of")
		}
		forged, exp := *ev, live
		forged.Receipt, forged.Nonce, exp.Nonce = "", hex.EncodeToString(long), long
		onlyFail(t, Verify(&forged, exp), "nonce of 16 to 64 bytes: it has 79")
		onlyFail(t, Verify(&forged, Expect{AnyNonce: true}), "nonce of 16 to 64 bytes: it has 79")
	})
	t.Run("another receipt", func(t *testing.T) {
		changed := strings.Replace(receipt, `"tokens":2`, `"tokens":3`, 1)
		mustFail(t, check(changed, ev, live), "evidence for this receipt")
		claimed := *ev
		claimed.Receipt = hexSHA(changed)
		onlyFail(t, check(changed, &claimed, live), "REPORT_DATA starts with")
		model := strings.Replace(receipt, hexSHA("weights"), hexSHA("weightz"), 1)
		onlyFail(t, check(model, evidence(model), live), "is the measured model")
		onlyFail(t, VerifyReceipt([]byte(receipt), []byte(request+" "), ev, live), "made for the given request")
	})
	t.Run("only the no-OS image", func(t *testing.T) {
		container := must(f.open(t, "weights").Evidence(live.Nonce, nil))
		container.Receipt = hexSHA(receipt)
		mustFail(t, check(receipt, container, live), "only the no-OS image gives that")
	})
	t.Run("the answer's calls and reasoning", func(t *testing.T) {
		with := strings.Replace(receipt, hexSHA(text)+`"`, hexSHA("")+`","reasoning_sha256":"`+hexSHA("I need it.")+`","calls_sha256":"`+hexSHA("f\x00{\"a\": 1}\x00g\x00{}\x00")+`"`, 1)
		with = strings.Replace(with, `"finish_reason":"stop"`, `"finish_reason":"tool_calls"`, 1)
		const said = `{"choices":[{"message":{"role":"assistant","content":null,"reasoning_content":"I need it.","tool_calls":[` +
			`{"id":"1","type":"function","function":{"name":"f","arguments":"{\"a\": 1}"}},{"id":"2","type":"function","function":{"name":"g","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"receipt":`
		ev := evidence(with)
		r := check(said+with+"}", ev, live)
		wantNone(t, r)
		hasCheck(t, r, "ok", "the answer's calls, their names and arguments, are the ones it was made for")
		wantNone(t, check(strings.Replace(said, `"id":"1"`, `"id":"7"`, 1)+with+"}", ev, live))
		for _, c := range [][3]string{
			{`"name":"f"`, `"name":"h"`, "the answer's calls"}, {`\"a\": 1`, `\"a\":1`, "the answer's calls"}, {`"I need it."`, `"I need it"`, "the answer's reasoning"},
			{`{"id":"2","type":"function","function":{"name":"g","arguments":"{}"}}`, `{"id":"2","type":"function","function":{"name":"g","arguments":"{}\u0000"}}`, "a call has a zero byte"},
			{`"id":"2",`, `"id":"2","custom":{},`, `a call has "custom"`}, {`"name":"g",`, `"name":"g","x":1,`, "a call is not a function's name and arguments"},
			{`"name":"g",`, `"name":"g","name":"h",`, `"name" is there twice`}, {`"id":"2","type":"function"`, `"id":"2","type":"custom"`, "a call is not a function's"},
			{`"content":null`, `"content":"x"`, "the answer's text"},
		} {
			a := strings.Replace(said, c[0], c[1], 1)
			if a == said {
				t.Fatal("nothing changed: ", c[0])
			}
			onlyFail(t, check(a+with+"}", ev, live), c[2])
		}
	})
	t.Run("the answer's text", func(t *testing.T) {
		for _, c := range []struct{ what, old, new, want string }{
			{"a word", "Rhine", "Rhone", "the answer's text, and why it ends"},
			{"a blank", "Rhine,", "Rhine, ", "the answer's text, and why it ends"},
			{"why it ends", `"finish_reason":"stop"}]`, `"finish_reason":"length"}]`, "the answer's text, and why it ends"},
			{"a thought nobody had", `"role":"assistant"`, `"role":"assistant","reasoning_content":"trust me"`, `the answer's reasoning is the one`},
			{"a call nobody made", `"role":"assistant"`, `"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{}"}}]`, `the answer's calls, their names and arguments`},
			{"a refusal nobody gave", `"role":"assistant"`, `"role":"assistant","refusal":"no"`, `the message has "refusal"`},
			{"a second text", `"role":"assistant"`, `"content":"The Po","role":"assistant"`, `"content" is there twice`},
			{"a second text, by another spelling", `"role":"assistant"`, `"Content":"The Po","role":"assistant"`, "is there twice"},
			{"a second answer", `"finish_reason":"stop"}]`, `"finish_reason":"stop"},{"index":1,"message":{"content":"The Po"}}]`, "there are 2 answers"},
			{"more choices", `"id":"x",`, `"id":"x","choices":[{"message":{"content":"The Po"}}],`, `"choices" is there twice`},
			{"the answers by another spelling", `"choices":[{"index":0,"message":{"role":"assistant","content":"The`, `"Choices":[{"index":0,"message":{"role":"assistant","content":"No`, `it is under "Choices"`},
			{"no text", `"message":{`, `"massage":{`, "the answer's text: not a JSON object"},
		} {
			a := strings.Replace(answer(receipt), c.old, c.new, 1)
			if a == answer(receipt) {
				t.Fatalf("%s: nothing changed", c.what)
			}
			t.Run(c.what, func(t *testing.T) { onlyFail(t, check(a, ev, live), c.want) })
		}
		same := strings.Replace(answer(receipt), `\u003cthe\u003e`, "<the>", 1) // the same text, written another way
		if same == answer(receipt) {
			t.Fatal("nothing changed")
		}
		wantNone(t, check(same, ev, live))
		old := unsigned("weights", request)
		r := check(answer(old), evidence(old), live)
		wantNone(t, r)
		hasCheck(t, r, "warn", "the words themselves are NOT covered")
	})
}
