package verify

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	pb "github.com/google/go-tdx-guest/proto/tdx"

	"llm-asm/server/internal/attest"
)

var errNoReport = errors.New("the driver answers 0x1a")

// Intel's word for the VM and NVIDIA's for its GPU, in one piece of evidence, with a made-up signer in place of each:
// what the server gives, what the check says of it, and that neither half passes with another's.
func TestTDXWithGPU(t *testing.T) {
	f, gpu := newFakeTDX(), newFakeGPU(t, "GH100 A01 GSP BROM")
	exp := f.expect()
	exp.nvidiaRoots, exp.NeedGPU = gpu.roots, true
	exp.RTMRs[1] = strings.Repeat("ef", 48)
	f.mutate = func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) { td.Rtmrs[1] = bytes.Repeat([]byte{0xef}, 48) }
	open := func(files string, ask func([]byte) (*attest.GPUReport, error)) (*attest.Device, error) {
		return attest.OpenTDX(f.quote, attest.Options{Files: snpFiles(t, files), Arch: "amd64", Mode: "exact", GPU: ask})
	}
	sign := func(nonce []byte) (*attest.GPUReport, error) { return gpu.report(nonce), nil }
	server := must(open("weights", sign))
	ask := func(d *attest.Device, nonce []byte) *attest.Evidence {
		t.Helper()
		return must(attest.ReadEvidence(must(json.Marshal(must(d.Evidence(nonce, nil))))))
	}
	ev := ask(server, exp.Nonce)
	r := Verify(ev, exp)
	if !r.OK() {
		t.Fatalf("failed: %q", failedChecks(r))
	}
	hasCheck(t, r, "ok", "REPORT_DATA covers the measurements")
	hasCheck(t, r, "ok", "GPU report made for this nonce and these measurements")
	hasCheck(t, r, "info", "Intel's for the VM, NVIDIA's for the GPU")
	hasCheck(t, r, "warn", "the kernel is pinned.  NVIDIA's driver is loaded from the VM's disk")
	for _, i := range []int{1, 2} {
		e := exp
		e.tdxPins.RTMRs = map[int]string{3 - i: exp.RTMRs[3-i]}
		hasCheck(t, Verify(ev, e), "warn", fmt.Sprintf("not pinned here: --rtmr %d=HEX", i))
	}

	without := *ev
	without.GPU = nil
	t.Run("the GPU's half cut out", func(t *testing.T) {
		mustFail(t, Verify(&without, exp), "GPU report present (--need-gpu)")
		e := exp
		e.NeedGPU = false
		onlyFail(t, Verify(&without, e), "or a GPU's report was taken out")
	})
	t.Run("cut out, and the engine takes no other GPU", func(t *testing.T) {
		e := exp
		e.NeedGPU, e.EngineSHA256 = false, hexSHA("engine")
		var m map[string]any
		if err := json.Unmarshal(exp.Manifest, &m); err != nil {
			t.Fatal(err)
		}
		for family, fails := range map[string]bool{"nvidia-cc": true, "nvidia-cc, for Hopper": true, "nvidia-linux": false} {
			m["gpu"] = map[string]any{"family": family, "program_sha256": e.EngineSHA256}
			e.Manifest = must(json.Marshal(m))
			r := Verify(&without, e) // (the server measured another manifest, so one check fails in any case)
			if got := hasLine(r, "FAIL", "one for a GPU in confidential mode alone"); got != fails {
				t.Errorf("%s: %v, %q", family, got, r.Checks)
			}
			if got := hasLine(r, "warn", "nothing here says that it is a genuine one"); got == fails {
				t.Errorf("%s: the warning: %v", family, got)
			}
		}
	})
	t.Run("another request's", func(t *testing.T) {
		e := *ev
		e.GPU = ask(server, []byte(strings.Repeat("m", 32))).GPU
		mustFail(t, Verify(&e, exp), "GPU report made for this nonce")
		mustFail(t, Verify(&e, exp), "REPORT_DATA starts with SHA-256(nonce) and the GPU's report")
		e = *ask(server, []byte(strings.Repeat("m", 32)))
		e.Nonce, e.GPU = hex.EncodeToString(exp.Nonce), ev.GPU
		onlyFail(t, Verify(&e, exp), "REPORT_DATA starts with")
	})
	t.Run("another start's", func(t *testing.T) { // the same files, another receipt key
		e := *ev
		e.GPU = ask(must(open("weights", sign)), exp.Nonce).GPU
		mustFail(t, Verify(&e, exp), "these measurements")
		mustFail(t, Verify(&e, exp), "REPORT_DATA starts with SHA-256(nonce) and the GPU's report")
	})
	t.Run("not NVIDIA's", func(t *testing.T) {
		e := exp
		e.nvidiaRoots = nil
		onlyFail(t, Verify(ev, e), "certified by NVIDIA for a GPU")
	})
	t.Run("a receipt", func(t *testing.T) {
		const request = `{"messages":[]}`
		e := exp
		e.Nonce = nil
		signed := server.SignReceipt([]byte(unsigned("weights", request)))
		if r := VerifyReceipt(signed, []byte(request), ev, e); !r.OK() {
			t.Fatalf("failed: %q", failedChecks(r))
		}
		mustFail(t, VerifyReceipt(signed, []byte(request), &without, e), "GPU report present")
	})
	t.Run("a GPU that gives none", func(t *testing.T) {
		if _, err := open("weights", func([]byte) (*attest.GPUReport, error) { return nil, errNoReport }); err == nil || !strings.Contains(err.Error(), "the GPU's report: "+errNoReport.Error()) {
			t.Error(err)
		}
	})
}
