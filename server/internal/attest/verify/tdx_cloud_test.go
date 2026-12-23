package verify

// Evidence and receipts recorded on a real Intel TDX machine: a c3-standard-4
// Confidential VM on Google Cloud (us-central1-a, Sapphire Rapids, Ubuntu
// 24.04), December 22, 2026, about 10:30 pm Pacific. The image was built on it
// with scripts/tie build --row qwen3-0.6b-q8_0 --form server --attest and ran
// in exact mode over https; tie verify --attest --fetch-certs --save wrote the
// files, Intel's collateral of that evening among them. "restart" is the
// server after the VM was rebooted, "tampered" the same image with one bit of
// the model flipped, "terminator" the server seen through a TLS terminator
// with a key of its own.

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// What Google's firmware and this Ubuntu image (kernel 7.0.0-1022-gcp)
// measured. RTMR1 holds the disk's partition table, which the first boot of a
// new VM enlarges: it has one value during the first boot and another after.
const (
	gcpMRTD      = "8fd75eca6224a7adfb22d3c65d41cd0e8ba0e5d9a67d97f084fafa9aa2c1eff61829137cfd58e7e3cdaa7602c58912c5"
	gcpRTMR0     = "11e3a24fc7cf970c5b238a795db6dc5ff79b706575c0a6b717d39f56925dffc22c8be2eeff278f37e3a2e6f70381ff38"
	gcpRTMR1     = "e8264474692183614cc18523145bbfd5953475211aba74bbd8a7e1f04e609396a60775e20f27aba51bbc1db60a4a8c0a"
	gcpRTMR1Next = "6ce1489b54c0c04e5bddb232f10e201db03eb8e5a11a52035972c8dae96cd3e11ac36969a2aacc420343b63691c571d9"
	gcpRTMR2     = "4713a81c9b66bdb4e15ff4e2524abbe20d4372982c32e4d920d582616f4ab891503ee8a375913e543dd80dd778ee1ef8"
)

func TestCloudTDX(t *testing.T) {
	read := func(name string) []byte { return must(os.ReadFile("testdata/gcp-tdx-" + name)) }
	var collateral TDXCollateral
	if err := json.Unmarshal(read("collateral.json"), &collateral); err != nil {
		t.Fatal(err)
	}
	exp := Expect{Manifest: read("BUILD.JSON"), Now: collateral.Fetched}
	exp.TDXMeasurements = []string{gcpMRTD}
	exp.TDXCollateral = &collateral
	exp.RTMRs = map[int]string{0: gcpRTMR0, 1: gcpRTMR1, 2: gcpRTMR2, 3: strings.Repeat("00", 48)}
	next := exp
	next.RTMRs = map[int]string{0: gcpRTMR0, 1: gcpRTMR1Next, 2: gcpRTMR2}

	first, nonce := load(t, "gcp-tdx")
	live := exp
	live.Nonce, live.TLSKey = nonce, tlsKey(t, "gcp-tdx")
	r := Verify(first, live)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	hasCheck(t, r, "ok", "TCB status: platform, TDX module and quoting enclave up to date")

	t.Run("without collateral", func(t *testing.T) {
		e := live
		e.TDXCollateral = nil
		r := Verify(first, e)
		if !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
		hasCheck(t, r, "warn", "TCB status NOT checked")
	})
	t.Run("pins", func(t *testing.T) { // live and with a receipt
		answer := read("answer.json")
		for _, c := range []struct {
			what  string
			mrtd  []string
			rtmrs map[int]string
			fails []string
		}{
			{"both", exp.TDXMeasurements, exp.RTMRs, nil},
			{"MRTD alone", exp.TDXMeasurements, nil, nil},
			{"nothing", nil, nil, nil}, // a warning
			{"RTMRs alone, all right", nil, exp.RTMRs, []string{"RTMRs pinned without the launch measurement (MRTD)"}},
			{"one RTMR alone, right", nil, map[int]string{2: gcpRTMR2}, []string{"--tdx-measurement " + gcpMRTD}},
			{"one RTMR alone, wrong", nil, map[int]string{2: gcpRTMR0}, []string{"RTMRs pinned without", "RTMR2 equals"}},
		} {
			for how, check := range map[string]func(Expect) *Result{
				"live":    func(e Expect) *Result { return Verify(first, e) },
				"receipt": func(e Expect) *Result { return VerifyReceipt(answer, nil, first, e) },
			} {
				e := live
				if how == "receipt" {
					e = exp
				}
				e.TDXMeasurements, e.RTMRs = c.mrtd, c.rtmrs
				got := failedChecks(check(e))
				if len(got) != len(c.fails) {
					t.Errorf("%s, %s: want %q, failed: %q", c.what, how, c.fails, got)
					continue
				}
				for i, w := range c.fails {
					if !strings.Contains(got[i], w) {
						t.Errorf("%s, %s: want %q, failed: %q", c.what, how, c.fails, got)
					}
				}
			}
		}
	})
	t.Run("another nonce", func(t *testing.T) {
		e := live
		e.Nonce = make([]byte, 32)
		mustFail(t, Verify(first, e), "REPORT_DATA starts with SHA-256(nonce)")
	})
	t.Run("a byte of MRTD", func(t *testing.T) {
		ev, _ := load(t, "gcp-tdx")
		ev.Platform.TDQuote[48+136] ^= 1
		mustFail(t, Verify(ev, live), "signed by the platform's quoting enclave")
	})
	t.Run("terminator", func(t *testing.T) {
		ev, nonce := load(t, "gcp-tdx-terminator")
		e := exp
		e.Nonce, e.TLSKey = nonce, tlsKey(t, "gcp-tdx-terminator")
		onlyFail(t, Verify(ev, e), "measured TLS key")
	})
	t.Run("tampered model", func(t *testing.T) {
		ev, nonce := load(t, "gcp-tdx-tampered")
		e := exp
		e.Nonce, e.TLSKey = nonce, tlsKey(t, "gcp-tdx-tampered")
		onlyFail(t, Verify(ev, e), "is the manifest's model")
		ev.Events[3].SHA256 = first.Events[3].SHA256 // the genuine digest claimed
		onlyFail(t, Verify(ev, e), "REPORT_DATA covers the measurements")
	})

	second, _ := load(t, "gcp-tdx-restart")
	t.Run("RTMR1 after the first boot", func(t *testing.T) {
		e := exp
		e.AnyNonce = true
		onlyFail(t, Verify(second, e), "RTMR1 equals the pinned value")
		e.RTMRs = next.RTMRs
		if r := Verify(second, e); !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
	})
	t.Run("receipts", func(t *testing.T) {
		answer, request := read("answer.json"), read("request.json")
		for _, a := range []struct {
			what            string
			answer, request []byte
			ev, other       *attest.Evidence
			exp, otherExp   Expect
		}{
			{"plain", answer, request, first, second, exp, next},
			{"streamed", read("stream-answer.json"), read("stream-request.json"), first, second, exp, next},
			{"after a restart", read("restart-answer.json"), request, second, first, next, exp},
		} {
			if r := VerifyReceipt(a.answer, a.request, a.ev, a.exp); !r.OK() {
				t.Errorf("%s: %q", a.what, failedChecks(r))
			}
			onlyFail(t, VerifyReceipt(a.answer, a.request, a.other, a.otherExp), "another start")
		}
		changed := strings.Replace(string(answer), `"max_tokens":120`, `"max_tokens":121`, 1)
		onlyFail(t, VerifyReceipt([]byte(changed), request, first, exp), "the receipt was changed")
		// years later the collateral is still that evening's; the platform's certificate has run out
		late := exp
		late.Now = time.Date(2060, 1, 1, 0, 0, 0, 0, time.UTC)
		mustFail(t, VerifyReceipt(answer, request, first, late), "chained to Intel's root")
	})
}
