package verify

import (
	"bytes"
	"os"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Receipts signed on a real SEV-SNP guest (AWS c6a.large with AmdSevSnp,
// us-east-2), with the evidence tie verify --attest --save wrote for each of
// two starts of the server: an image built there with scripts/tie build
// --row qwen3-0.6b-q8_0 --form server --attest, in exact mode over https.
// recorded 2026-12-22, about 8:02 pm Pacific; certificates are checked as of then.
func TestCloudReceipts(t *testing.T) {
	read := func(name string) []byte {
		b, err := os.ReadFile("testdata/aws-snp-receipt" + name)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	first, nonce := load(t, "aws-snp-receipt")
	second, _ := load(t, "aws-snp-receipt-restart")
	exp := Expect{Manifest: read("-BUILD.JSON"), SNPMeasurements: []string{awsMeasurement}, Now: time.Date(2026, 12, 23, 4, 2, 0, 0, time.UTC)}

	live := exp
	live.Nonce, live.TLSKey = nonce, tlsKey(t, "aws-snp-receipt")
	if r := Verify(first, live); !r.OK() {
		t.Fatalf("evidence: %q", failedChecks(r))
	}
	if e := first.Events[len(first.Events)-1]; e.Name != attest.ReceiptEvent {
		t.Fatalf("the last event is %q", e.Name)
	}

	answer, request := read("-answer.json"), read("-request.json")
	for _, c := range []struct {
		what            string
		answer, request []byte
		ev, other       *attest.Evidence
	}{
		{"plain", answer, request, first, second},
		{"streamed", read("-stream-answer.json"), read("-stream-request.json"), first, second},
		{"after a restart", read("-restart-answer.json"), request, second, first},
	} {
		if r := VerifyReceipt(c.answer, c.request, c.ev, exp); !r.OK() {
			t.Errorf("%s: %q", c.what, failedChecks(r))
		}
		onlyFail(t, VerifyReceipt(c.answer, c.request, c.other, exp), "another start")
	}
	changed := bytes.Replace(answer, []byte(`"max_tokens":120`), []byte(`"max_tokens":121`), 1)
	onlyFail(t, VerifyReceipt(changed, request, first, exp), "the receipt was changed")
	onlyFail(t, VerifyReceipt(answer, append(request, ' '), first, exp), "made for the given request")

	// AWS's certificate runs out after a year: --at is for evidence older than that
	late := exp
	late.Now = time.Date(2028, 1, 1, 0, 0, 0, 0, time.UTC)
	onlyFail(t, VerifyReceipt(answer, request, first, late), "chained to AMD's root")
}
