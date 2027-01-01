package verify

import (
	"os"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

const (
	notThisMachines = "the GPU's report is this machine's: nothing that the machine had signed names it"
	andTheReport    = "SHA-256(nonce) and the GPU's report"
	takenOut        = "a GPU's report was taken out"
)

// boundForm is one kind of evidence that a server gives: from a machine with this GPU, and (nil) without one.
type boundForm struct {
	name  string
	exp   Expect // of it, with nvidiaRoots for ours
	from  func(t *testing.T, gpu *fakeGPU) *attest.Evidence
	needs bool // there is none of this form without a GPU
}

// checkBound: whoever passes evidence on has a genuine GPU of his own, and can have it sign for any request and any
// measurements. He can't put its report in, nor put it in place of the machine's, nor take that out, whoever
// asks and whenever: for a live server with --need-gpu and without, and for evidence that was saved.
func checkBound(t *testing.T, f boundForm) {
	ours, his := newFakeGPU(t, "GH100 A01 GSP BROM"), newFakeGPU(t, "GH100 A01 GSP BROM")
	exp := f.exp
	exp.nvidiaRoots = ours.roots.Clone()
	exp.nvidiaRoots.AddCert(pemBlocks(his.chain)[2])
	with := f.from(t, ours)
	forged := func(ev *attest.Evidence) *attest.GPUReport {
		return his.report(attest.GPUNonce(exp.Nonce, must(attest.Replay(make([]byte, 32), ev.Events))))
	}
	changed := func(ev *attest.Evidence, change func(*attest.Evidence)) *attest.Evidence {
		e := cloned(ev)
		change(e)
		return e
	}
	asked := map[string]Expect{}
	for _, need := range []bool{true, false} {
		e := exp
		e.NeedGPU = need
		asked[map[bool]string{true: "live, --need-gpu", false: "live"}[need]] = e
		e.AnyNonce, e.Nonce = true, nil
		asked[map[bool]string{true: "saved, --need-gpu", false: "saved"}[need]] = e
	}
	for how, e := range asked {
		t.Run(how, func(t *testing.T) {
			if r := Verify(with, e); !r.OK() || !hasLine(r, "ok", andTheReport) {
				t.Errorf("genuine: %q, %q", failedChecks(r), r.Checks)
			}
			onlyFail(t, Verify(changed(with, func(ev *attest.Evidence) { ev.GPU = forged(ev) }), e), andTheReport)
			onlyFail(t, Verify(changed(with, func(ev *attest.Evidence) { ev.GPU.Chain += ev.GPU.Chain }), e), andTheReport)
			onlyFail(t, Verify(changed(with, func(ev *attest.Evidence) { ev.GPU.Chain = strings.Replace(ev.GPU.Chain, "\n", "\r\n", 1) }), e), andTheReport)
			mustFail(t, Verify(changed(with, func(ev *attest.Evidence) { ev.GPU = nil }), e), takenOut)
			mustFail(t, Verify(changed(with, func(ev *attest.Evidence) { ev.GPU = &attest.GPUReport{} }), e), andTheReport)
			if f.needs {
				return
			}
			without := f.from(t, nil)
			if r := Verify(without, e); r.OK() == e.NeedGPU || hasLine(r, "ok", "GPU") {
				t.Errorf("a machine without a GPU: %q", r.Checks)
			} else if e.NeedGPU {
				onlyFail(t, r, "GPU report present (--need-gpu)")
			}
			onlyFail(t, Verify(changed(without, func(ev *attest.Evidence) { ev.GPU = forged(ev) }), e), notThisMachines)
		})
	}
}

func reportsOf(g *fakeGPU) func([]byte) (*attest.GPUReport, error) {
	if g == nil {
		return nil
	}
	return func(nonce []byte) (*attest.GPUReport, error) { return g.report(nonce), nil }
}

func TestGPUBoundToTDX(t *testing.T) {
	f := newFakeTDX()
	exp := f.expect()
	checkBound(t, boundForm{name: "tdx", exp: exp, from: func(t *testing.T, g *fakeGPU) *attest.Evidence {
		d := must(attest.OpenTDX(f.quote, attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact", GPU: reportsOf(g)}))
		return cloned(must(d.Evidence(exp.Nonce, nil)))
	}})
}

func TestGPUBoundToSNP(t *testing.T) {
	signer, roots := testSigner(t)
	f := &fakeSNP{signer: signer, certs: true}
	exp := Expect{Nonce: []byte(strings.Repeat("n", 32)), roots: roots, Manifest: []byte(snpManifest()), SNPMeasurements: []string{snpMeasurement},
		Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	checkBound(t, boundForm{name: "sev-snp", exp: exp, from: func(t *testing.T, g *fakeGPU) *attest.Evidence {
		d := must(attest.OpenSNP(f.quote, nil, attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact", GPU: reportsOf(g)}))
		return cloned(must(d.Evidence(exp.Nonce, nil)))
	}})
}

// The servers up to v0.9.3 had Google's TPM sign for the nonce alone, with a genuine report of the machine's own GPU
// beside it. Nobody can tell that from a report that somebody put in.
func TestGPUBoundToGoogle(t *testing.T) {
	g := newFakeGoogle(t)
	exp := g.expect()
	form := boundForm{name: "google-vtpm", exp: exp, needs: true, from: func(t *testing.T, gpu *fakeGPU) *attest.Evidence {
		g.gpu = gpu
		return cloned(g.evidence(t, exp.Nonce))
	}}
	checkBound(t, form)
	old := form.from(t, newFakeGPU(t, "GB20X A01 GSP BROM"))
	exp.nvidiaRoots = g.gpu.roots
	quoteOver(old, g.key, googleQuoted, attest.QualifyingData(exp.Nonce))
	onlyFail(t, Verify(old, exp), notThisMachines)
	onlyFail(t, Verify(old, exp), "A server up to v0.9.3 made this evidence, or somebody added the report")
}

// AWS's NitroTPM signs the nonce as it was sent, whatever it is, so it could be sent WithGPU for a nonce: a report has no
// place there at all, bound or not.
func TestNoGPUOnNitroTPM(t *testing.T) {
	ev, nonce := load(t, "nitrotpm")
	gpu := newFakeGPU(t, "GH100 A01 GSP BROM")
	exp := Expect{Nonce: nonce, Manifest: must(readTestdata("nitrotpm-BUILD.JSON")), PCRBases: recordedBases, PCRs: map[int]string{4: nitroPCR4, 7: nitroPCR7},
		Platforms: []string{"nitrotpm"}, Now: nitroRecorded, nvidiaRoots: gpu.roots, NeedGPU: true}
	onlyFail(t, Verify(ev, exp), "GPU report present (--need-gpu)")
	ev.GPU = gpu.report(attest.GPUNonce(nonce, must(attest.Replay(make([]byte, 32), ev.Events))))
	onlyFail(t, Verify(ev, exp), notThisMachines)
	if _, err := attest.OpenNitroTPM(nil, nil, attest.Options{PCR: 15, GPU: reportsOf(gpu)}); err == nil || !strings.Contains(err.Error(), "no place for a GPU's report") {
		t.Error(err)
	}
}

// What the two signed values are made of can't be sent as a nonce.
func TestWithGPUIsNoNonce(t *testing.T) {
	f := newFakeTDX()
	d := f.open(t, "weights")
	for n, fits := range map[int]bool{attest.MaxNonce: true, attest.MaxNonce + 1: false, 91: false} {
		if _, err := d.Evidence(make([]byte, n), nil); (err == nil) != fits {
			t.Errorf("a nonce of %d bytes: %v", n, err)
		}
	}
	a := &attest.GPUReport{Report: []byte("ab"), Chain: "c"}
	for _, b := range []*attest.GPUReport{{Report: []byte("ab"), Chain: "c", Session: []byte("d")}, {Report: []byte("a"), Chain: "bc"}, {Report: []byte("abc")}, {Report: []byte("ab"), Session: []byte("c")}, {}} {
		if string(a.Digest()) == string(b.Digest()) {
			t.Errorf("%+v has the digest of another report", b)
		}
	}
}

func readTestdata(name string) ([]byte, error) { return os.ReadFile("testdata/" + name) }
