package verify

// google-vtpm from the no-OS image with a GPU in confidential mode
// (x86/baremetal/platform/google.asm), made up like fakeGoogle's of the server. The image
// itself, under QEMU: image_gpucc_qemu_test.go.

import (
	"bytes"
	"crypto"
	"crypto/ecdsa"
	"crypto/rand"
	"crypto/sha256"
	"crypto/sha512"
	"encoding/hex"
	"errors"
	"slices"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

// session is what a GPU signs when a session is opened, laid out as SPDM's.
func (g *fakeGPU) session() []byte {
	b := append([]byte{0x10, 0x84, 0, 0}, make([]byte, 100)...)
	random := make([]byte, 128)
	rand.Read(random)
	b = append(append(append(b, 0x11, 0xe4, 0, 0, 0xff, 0xff, 0, 0), random...), make([]byte, 26)...)
	rand.Read(random)
	b = append(append(append(b, 0x11, 0x64, 4, 0, 1, 0, 0, 0), random...), make([]byte, 18)...)
	h := sha512.Sum384(b)
	r, s, err := ecdsa.Sign(rand.Reader, g.key, h[:])
	must(0, err)
	return append(append(b, r.FillBytes(make([]byte, 48))...), s.FillBytes(make([]byte, 48))...)
}

func (g *fakeGoogle) imageEvidence(t *testing.T, nonce, manifest, session []byte) *attest.Evidence {
	t.Helper()
	ev := g.evidence(t, nonce)
	ev.Kind, ev.Build, ev.Events = attest.KindBareMetal, manifest, nil
	for _, e := range []struct{ name, data string }{{"config", "mode=server\n"}, {"manifest", string(manifest)}, {"model", "weights"}, {"firmware", "firmware"}, {"gpu", string(session)}} {
		ev.Events = append(ev.Events, attest.Event{Name: e.name, SHA256: hexSHA(e.data)})
	}
	g.seal(t, ev)
	ev.GPU.Session = session
	return ev
}

func TestGoogleImage(t *testing.T) {
	g := newFakeGoogle(t)
	manifest := []byte(`{"model":{"sha256":"` + hexSHA("weights") + `"},"gpu":{"firmware":{"sha256":"` + hexSHA("firmware") + `"}}}`)
	exp := g.expect()
	exp.Manifest, exp.ConfigSHA256, exp.MachineID = manifest, hexSHA("mode=server\n"), "12/us-test1-a/34"
	exp.ImageDigests = booted(must(ParseEventLog(g.log)), crypto.SHA256)
	session := g.gpu.session()
	ev := g.imageEvidence(t, exp.Nonce, manifest, session)
	r := Verify(ev, exp)
	wantNone(t, r)
	for _, l := range [][2]string{
		{"warn", "does not protect against Google"},
		{"ok", "Google's firmware says AMD SEV"},
		{"ok", "events: config, manifest, model, firmware, gpu"},
		{"ok", "measurements start from zero"},
		{"ok", "boot image is the expected BOOTX64.EFI"},
		{"ok", "measured GPU firmware"},
		{"ok", "it signed the key exchange that is measured in the VM's PCR 15"},
		{"ok", "it names 12/us-test1-a/34"},
	} {
		if !hasLine(r, l[0], l[1]) {
			t.Errorf("no %s line with %q in %q", l[0], l[1], r.Checks)
		}
	}
	if hasLine(r, "warn", "Secure Boot") {
		t.Error("Secure Boot, where the image itself is compared")
	}
	change := func(c func(*attest.Evidence)) *attest.Evidence {
		e := cloned(ev)
		c(e)
		return e
	}
	const same = "the GPU that signed the report has the other end of this start's session"

	t.Run("parts of two machines or starts", func(t *testing.T) {
		// another start of the same machine, or of one that runs the same: all is genuine
		other := g.imageEvidence(t, exp.Nonce, manifest, g.gpu.session())
		wantNone(t, Verify(other, exp))
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.GPU.Session = other.GPU.Session }), exp), same)
		mustFail(t, Verify(change(func(e *attest.Evidence) { e.GPU = other.GPU }), exp), "GPU report made for this nonce and these measurements")
		// another genuine GPU answers for the report, or for the session
		second := newFakeGPU(t, "GB20X A01 GSP BROM")
		both := exp
		both.nvidiaRoots = g.gpu.roots.Clone()
		both.nvidiaRoots.AddCert(pemBlocks(second.chain)[2])
		value := must(attest.Replay(make([]byte, 32), ev.Events))
		onlyFail(t, Verify(change(func(e *attest.Evidence) {
			e.GPU = second.report(attest.GPUNonce(exp.Nonce, value))
			e.GPU.Session = session
		}), both), same)
		onlyFail(t, Verify(g.imageEvidence(t, exp.Nonce, manifest, second.session()), both), same)
		// another VM of Google's
		elsewhere := exp
		elsewhere.MachineID = "12/us-test1-a/35"
		onlyFail(t, Verify(ev, elsewhere), "the evidence is from the machine 12/us-test1-a/35")
	})
	t.Run("the session", func(t *testing.T) {
		onlyFail(t, Verify(change(func(e *attest.Evidence) { e.GPU.Session = nil }), exp), same)
		for _, at := range []int{0, 50, 106, len(session) - 300, len(session) - 97, len(session) - 1} {
			s := bytes.Clone(session)
			s[at] ^= 1
			onlyFail(t, Verify(change(func(e *attest.Evidence) { e.GPU.Session = s }), exp), same)
			onlyFail(t, Verify(g.imageEvidence(t, exp.Nonce, manifest, s), exp), same) // measured so
		}
		for _, s := range [][]byte{{}, session[:90], session[4:], append(session[:4:4], session[len(session)-96:]...)} {
			onlyFail(t, Verify(g.imageEvidence(t, exp.Nonce, manifest, s), exp), same)
		}
		// something else that the GPU signs: a report
		onlyFail(t, Verify(g.imageEvidence(t, exp.Nonce, manifest, g.gpu.report(exp.Nonce).Report), exp), same)
	})
	t.Run("the measurements", func(t *testing.T) {
		for _, c := range []func(*attest.Evidence){
			func(e *attest.Evidence) { e.Events = e.Events[:4] },
			func(e *attest.Evidence) { e.Events[3], e.Events[4] = e.Events[4], e.Events[3] },
			func(e *attest.Evidence) {
				e.Events = slices.Insert(e.Events, 4, attest.Event{Name: "draft", SHA256: hexSHA("x")})
			},
		} {
			mustFail(t, Verify(change(func(e *attest.Evidence) { c(e); s := e.GPU.Session; g.seal(t, e); e.GPU.Session = s }), exp), "events: ")
		}
		mustFail(t, Verify(change(func(e *attest.Evidence) {
			e.PCRBase = strings.Repeat("11", 32)
			s := e.GPU.Session
			g.seal(t, e)
			e.GPU.Session = s
		}), exp), "measurements start from zero")
		table := change(func(e *attest.Evidence) {
			e.Events = slices.Insert(e.Events, 4, attest.Event{Name: "ple", SHA256: hexSHA("table")})
			g.seal(t, e)
			e.GPU.Session = session
		})
		onlyFail(t, Verify(table, exp), "the build manifest names no PLE table")
		other := exp
		other.ConfigSHA256 = hexSHA("another")
		onlyFail(t, Verify(ev, other), "measured LLM.CFG is the expected one")
		other = exp
		other.ImageDigests = []string{strings.Repeat("5a", 32)}
		onlyFail(t, Verify(ev, other), "boot image is the expected BOOTX64.EFI")
	})
	t.Run("the key of HTTPS", func(t *testing.T) {
		with := func(at int, name string) *attest.Evidence {
			return change(func(e *attest.Evidence) {
				e.Events = slices.Insert(e.Events, at, attest.Event{Name: name, SHA256: hexSHA("key")})
				g.seal(t, e)
				e.GPU.Session = session
			})
		}
		ours := exp
		ours.TLSKey = hexSHA("key")
		r := Verify(with(4, "tls"), ours)
		wantNone(t, r)
		if !hasLine(r, "ok", "events: config, manifest, model, firmware, tls, gpu") {
			t.Errorf("%q", r.Checks)
		}
		theirs := exp
		theirs.TLSKey = hexSHA("another key")
		const line = "measured TLS key is the one this connection was made with"
		onlyFail(t, Verify(with(4, "tls"), theirs), line)
		onlyFail(t, Verify(ev, ours), line) // an image without HTTPS, and somebody who puts his own before it
		// nowhere else, not twice, and not said to be absent
		for _, at := range []int{0, 3, 5} {
			mustFail(t, Verify(with(at, "tls"), ours), "events: ")
		}
		twice := change(func(e *attest.Evidence) {
			e.Events = slices.Insert(e.Events, 4, attest.Event{Name: "tls", SHA256: hexSHA("key")}, attest.Event{Name: "tls", SHA256: hexSHA("key")})
			g.seal(t, e)
			e.GPU.Session = session
		})
		mustFail(t, Verify(twice, ours), "events: ")
		absent := with(4, "tls")
		absent.Events[4].Absent = true
		mustFail(t, Verify(absent, ours), "events: ")
		// the key under another name: the digest that is signed is no PLE table's
		mustFail(t, Verify(with(4, "ple"), ours), line)
		// the key swapped in what is served: PCR 15 is another
		swapped := with(4, "tls")
		swapped.Events[4].SHA256 = theirs.TLSKey
		mustFail(t, Verify(swapped, theirs), "events replay to the quoted PCR 15")
	})
	t.Run("a receipt", func(t *testing.T) {
		for64 := sha256.Sum256([]byte("a receipt"))
		signed := attest.ReceiptBinding(exp.Nonce, for64)
		e := change(func(e *attest.Evidence) { e.Receipt = hex.EncodeToString(for64[:]) })
		quoteOver(e, g.key, googleQuoted, signed)
		e.GPU = g.gpu.report(attest.GPUNonceOver(signed, must(attest.Replay(make([]byte, 32), e.Events))))
		e.GPU.Session = session
		with := exp
		with.Receipt = for64[:]
		wantNone(t, Verify(e, with))
		// the GPU's report has to be for the receipt too
		alone := cloned(e)
		alone.GPU = ev.GPU
		onlyFail(t, Verify(alone, with), "GPU report made for this nonce and receipt, and these measurements")
	})
	t.Run("the certificates that the image leaves out", func(t *testing.T) {
		e := change(func(e *attest.Evidence) { e.Platform.Chain = "" })
		mustFail(t, Verify(e, exp), "--fetch-certs gets them from Google")
		if err := FillGoogleCA(e, func(string) ([]byte, error) { return nil, errors.New("nobody there") }); err == nil || e.Platform.Chain != "" {
			t.Errorf("%v", err)
		}
		must(0, FillGoogleCA(e, g.fetch))
		wantNone(t, Verify(e, exp))
	})
}
