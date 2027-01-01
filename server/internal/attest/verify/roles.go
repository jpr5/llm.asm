package verify

// Which measurement is which, and what they were extended onto. The hardware signs a
// chain of digests. The names beside them, and the value that the chain starts from, are
// the word of whoever hands the evidence over, unless the server has measured them too
// (attest.StartEvent). In evidence without that, from a server older than it or from a
// no-OS image, a name counts only as far as the digests bear it out.

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"strings"

	"llm-asm/server/internal/attest"
)

// checkStart: the value that a server's measurements start from is zero, one the caller
// accepts, or one that the server has measured; size is its length. The replay is the caller's.
func checkStart(r *Result, ev *attest.Evidence, exp Expect, size int) {
	base, err := hex.DecodeString(ev.PCRBase)
	if err != nil || len(base) != size {
		r.add(false, "PCR %d base value given", ev.PCR)
		return
	}
	if n := len(ev.Events) - 1; n >= 0 && ev.Events[n].Name == attest.StartEvent {
		h := sha256.Sum256(attest.StartStatement(ev.Arch, ev.Mode, ev.PCR, ev.PCRBase, ev.Events[:n]))
		r.named = r.add(ev.Events[n].SHA256 == hex.EncodeToString(h[:]), "the server measured the names of its measurements and the value they start from")
		if !r.named {
			return
		}
	}
	switch {
	case bytes.Equal(base, make([]byte, size)):
		if ev.PCR != 0 { // else said already
			r.add(true, "measurements start from zero")
		}
	case r.named:
		r.add(true, "measurements start from the value that the server found in PCR %d, %s", ev.PCR, short(ev.PCRBase))
	case len(exp.PCRBases) > 0: // held to them already
	default:
		r.add(false, "measurements start from a known value: PCR %d had %s before them, and nothing signed says what that is. "+
			"The server is from before servers measured it: start one of a newer release, or give the value if you know it from the machine itself (--pcr-base)", ev.PCR, ev.PCRBase)
	}
}

// checkRoles, for evidence whose names nobody has measured: a file that changes the answers
// (a PLE table, a GPU's firmware) must not pass under the name of something that is only
// reported. The files that are always there are held to their places by the build manifest,
// which is among them. Those after them come in a fixed order, so one whose digest is known
// settles the names of the rest. A model without a PLE table (its arch in the manifest) has
// none that could be under another name: neither a server nor tie build takes one for it.
func checkRoles(r *Result, ev *attest.Evidence, m measuredManifest, exp Expect) {
	bare := ev.Kind == attest.KindBareMetal
	if bare && exp.ImageHTTPS != nil {
		has := slices.ContainsFunc(ev.Events, func(e attest.Event) bool { return e.Name == "tls" })
		r.add(has == *exp.ImageHTTPS, "a TLS key is measured if the expected image has HTTPS, and only then")
	}
	first := len(attest.RequiredEvents)
	if bare {
		first = len(attest.BareMetalEvents)
	}
	if len(ev.Events) <= first || ev.Events[len(ev.Events)-1].Name == attest.StartEvent { // measured, or that has failed
		return
	}
	noPLE := m.Model.Arch != "" && m.Model.Arch != "qwen35" // the engine's build for Qwen4, among others
	if noPLE && !bare {
		return
	}
	for _, e := range ev.Events[first:] {
		how := ""
		switch e.Name {
		case "firmware":
			if noPLE {
				return
			}
			continue // compared, or failed; the PLE table comes after it
		case attest.SteerEvent:
			continue // it is the digest of what the evidence says of the steering, or that has failed (checkSteering); the key of HTTPS comes after it
		case "ple":
			return // compared, or failed
		case "mtp", "draft", "kev":
			if exp.FileSHA256[e.Name] != "" { // compared, or failed
				return
			}
			how = "--" + e.Name + "-sha256"
		case "tls":
			if exp.TLSKey != "" || bare && exp.ImageHTTPS != nil {
				return
			}
			how = "--tls-key"
			if bare {
				how += ", --efi or --expect"
			}
		case attest.ReceiptEvent:
			// always the last one, and there since the release after the one that brought the PLE table
			if !strings.HasPrefix(strings.TrimPrefix(m.Engine.Version, "v"), "0.8.3") {
				return
			}
			how = "a server of a newer release"
		case attest.GPUSessionEvent:
			return // verifyGPU holds it to the GPU's signature
		default:
			how = "--tls-key"
		}
		r.add(false, "measurement %q, %s, is what it is called: nothing signed says so, and it could be a file that changes the answers (%s)", e.Name, short(e.SHA256), how)
		return
	}
}
