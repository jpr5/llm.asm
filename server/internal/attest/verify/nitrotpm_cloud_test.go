package verify

import (
	"bytes"
	"os"
	"slices"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Evidence and receipts recorded on a real AWS Graviton instance (c7g.large,
// us-east-2, Ubuntu 24.04 with NitroTPM on), against AWS's own root: an image
// built there with scripts/tie build --row qwen3-0.6b-q8_0 --form server
// --attest, in exact mode over https, over two starts of the server; then the
// same image through a TLS terminator, and with one bit of the model flipped
// (400 MB in). Recorded 2026-12-22, about 9:17 pm Pacific. AWS's signing
// certificate was valid for three hours; certificates are checked as of then.
var nitroRecorded = time.Date(2026, 12, 23, 5, 17, 0, 0, time.UTC)

// PCR 4 and 7 (SHA-384) as tpm2_pcrread gave them on the instance.
const (
	nitroPCR4 = "4e86925f856e36c15b6acc2a350bb77e85871dbd84654bf0ffe68c88b766e3c7c94f3befb24aec873bf62e1f6037d3f2"
	nitroPCR7 = "5ddaeb81a4c3dd0e5b7bfd1fe9baa5376840e676ffe65d61b235b99383b90c75e3d78087534bd065e1c77a9971917972"
)

func TestCloudNitroTPM(t *testing.T) {
	read := func(name string) []byte {
		b, err := os.ReadFile("testdata/" + name)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	pinned := Expect{Manifest: read("nitrotpm-BUILD.JSON"), PCRBases: recordedBases, PCRs: map[int]string{4: nitroPCR4, 7: nitroPCR7},
		Platforms: []string{"nitrotpm"}, Now: nitroRecorded}
	live := func(nonce []byte, key string) Expect {
		e := pinned
		e.Nonce, e.TLSKey = nonce, tlsKey(t, key)
		return e
	}
	first, nonce := load(t, "nitrotpm")
	if r := Verify(first, live(nonce, "nitrotpm")); !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	unnamed := live(nonce, "nitrotpm")
	unnamed.Platforms = nil
	onlyFail(t, Verify(first, unnamed), "--attest-platform nitrotpm")
	mustFail(t, Verify(first, live(make([]byte, 32), "nitrotpm")), "it holds the nonce")

	t.Run("terminator, another model", func(t *testing.T) {
		ev, n := load(t, "nitrotpm-terminator")
		onlyFail(t, Verify(ev, live(n, "nitrotpm-terminator")), "measured TLS key")
		ev, n = load(t, "nitrotpm-tampered")
		onlyFail(t, Verify(ev, live(n, "nitrotpm-tampered")), "is the manifest's model")
		ev.Events[3].SHA256 = first.Events[3].SHA256 // the genuine digest claimed
		onlyFail(t, Verify(ev, live(n, "nitrotpm-tampered")), "events replay to the signed PCR 15")
	})
	t.Run("the certificate's three hours", func(t *testing.T) {
		e := live(nonce, "nitrotpm")
		e.Now = nitroRecorded.Add(2 * time.Hour)
		if r := Verify(first, e); !r.OK() {
			t.Errorf("two hours later: %q", failedChecks(r))
		}
		e.Now = nitroRecorded.Add(3 * time.Hour)
		onlyFail(t, Verify(first, e), "has expired")
	})
	t.Run("changed document", func(t *testing.T) {
		_, doc, err := attest.ParseNitroDocument(first.Platform.Document)
		if err != nil {
			t.Fatal(err)
		}
		b := slices.Clone(first.Platform.Document)
		b[bytes.Index(b, doc.PCRs[4])] ^= 1
		mustFail(t, Verify(withDocument(first, b), live(nonce, "nitrotpm")), "signed by that certificate's key")
	})
	t.Run("receipts", func(t *testing.T) {
		second, _ := load(t, "nitrotpm-restart")
		exp := pinned
		exp.Now = time.Time{} // whenever this test runs: the document's own time counts
		answer, request := read("nitrotpm-answer.json"), read("aws-snp-receipt-request.json")
		for _, a := range []struct {
			what            string
			answer, request []byte
			ev, other       *attest.Evidence
		}{
			{"plain", answer, request, first, second},
			{"streamed", read("nitrotpm-stream-answer.json"), read("aws-snp-receipt-stream-request.json"), first, second},
			{"after a restart", read("nitrotpm-restart-answer.json"), request, second, first},
		} {
			if r := VerifyReceipt(a.answer, a.request, a.ev, exp); !r.OK() {
				t.Errorf("%s: %q", a.what, failedChecks(r))
			}
			onlyFail(t, VerifyReceipt(a.answer, a.request, a.other, exp), "another start")
		}
		second.Events[len(second.Events)-1] = first.Events[len(first.Events)-1]
		onlyFail(t, VerifyReceipt(answer, nil, second, exp), "events replay to the signed PCR 15")
	})
}
