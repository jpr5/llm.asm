package verify

import (
	"bytes"
	"os"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Receipts signed on real confidential VMs, AWS (c6a.large with AmdSevSnp,
// us-east-2: the measurements in the SNP report), Google Cloud (n2d-standard-2,
// us-central1-a: the same) and Azure (Standard_DC2as_v5,
// westus: in PCR 15 of the vTPM), with the evidence tie verify --attest --save
// wrote for each of two starts of the server: an image built there with
// scripts/tie build --row qwen3-0.6b-q8_0 --form server --attest, in exact
// mode over https. Recorded 2026-12-22, about 8:02 pm (AWS), 10:48 pm
// (Google Cloud) and 8:50 pm (Azure) Pacific; certificates are checked as of then.
func TestCloudReceipts(t *testing.T) {
	for _, c := range []struct {
		name, measurement string
		recorded          time.Time
		forged            string // the check that fails when the key's digest is written into other evidence
	}{
		{"aws-snp-receipt", awsMeasurement, time.Date(2026, 12, 23, 4, 2, 0, 0, time.UTC), "REPORT_DATA covers the measurements"},
		{"gcp-snp-receipt", gcpMeasurementDec22, time.Date(2026, 12, 23, 6, 48, 0, 0, time.UTC), "REPORT_DATA covers the measurements"},
		{"azure-snp-receipt", azureMeasurement, time.Date(2026, 12, 23, 4, 50, 0, 0, time.UTC), "events replay to the quoted PCR 15"},
	} {
		t.Run(c.name, func(t *testing.T) {
			read := func(name string) []byte {
				b, err := os.ReadFile("testdata/" + c.name + name)
				if err != nil {
					t.Fatal(err)
				}
				return b
			}
			first, nonce := load(t, c.name)
			second, _ := load(t, c.name+"-restart")
			exp := Expect{Manifest: read("-BUILD.JSON"), PCRBases: recordedBases, SNPMeasurements: []string{c.measurement}, Now: c.recorded}

			live := exp
			live.Nonce, live.TLSKey = nonce, tlsKey(t, c.name)
			if r := Verify(first, live); !r.OK() {
				t.Fatalf("evidence: %q", failedChecks(r))
			}
			key := first.Events[len(first.Events)-1]
			if key.Name != attest.ReceiptEvent {
				t.Fatalf("the last event is %q", key.Name)
			}

			answer, request := read("-answer.json"), read("-request.json")
			for _, a := range []struct {
				what            string
				answer, request []byte
				ev, other       *attest.Evidence
			}{
				{"plain", answer, request, first, second},
				{"streamed", read("-stream-answer.json"), read("-stream-request.json"), first, second},
				{"after a restart", read("-restart-answer.json"), request, second, first},
			} {
				if r := VerifyReceipt(a.answer, a.request, a.ev, exp); !r.OK() {
					t.Errorf("%s: %q", a.what, failedChecks(r))
				}
				onlyFail(t, VerifyReceipt(a.answer, a.request, a.other, exp), "another start")
			}
			changed := bytes.Replace(answer, []byte(`"max_tokens":120`), []byte(`"max_tokens":121`), 1)
			onlyFail(t, VerifyReceipt(changed, request, first, exp), "the receipt was changed")
			onlyFail(t, VerifyReceipt(answer, append(request, ' '), first, exp), "made for the given request")
			second.Events[len(second.Events)-1] = key
			onlyFail(t, VerifyReceipt(answer, nil, second, exp), c.forged)

			// AWS's certificate runs out after a year, a chip's own after seven:
			// --at is for evidence older than that
			late := exp
			late.Now = time.Date(2040, 1, 1, 0, 0, 0, 0, time.UTC)
			onlyFail(t, VerifyReceipt(answer, request, first, late), "chained to AMD's root")
		})
	}
}
