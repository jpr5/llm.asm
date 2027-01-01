package verify

// The manifest names the engine its reference answer was recorded with. Whether
// the measured one is held to it must not hang on what nobody signed: the
// evidence's arch and kind.

import (
	"crypto/sha256"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
)

func TestEngineComparedWhateverTheServerSays(t *testing.T) {
	build := func(platform string) []byte {
		return []byte(`{"model":{"sha256":"` + hexSHA("weights") + `"},"reference":{"platform":"` + platform + `","engine_sha256":"` + hexSHA("the engine of the manifest") + `"}}`)
	}
	files := func(man []byte) []attest.File { // the engine that runs is another one
		f, d := snpFiles(t, "weights"), sha256.Sum256(man)
		f[2].Digest = d[:]
		return f
	}
	nonce := []byte(strings.Repeat("n", 32))
	const same = "measured engine is the one the manifest's reference"

	signer, roots := testSigner(t)
	td := newFakeTDX()
	tdx := td.expect()
	man := build("linux/amd64")
	for name, c := range map[string]struct {
		d   *attest.Device
		exp Expect
	}{
		"sev-snp": {must(attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files(man), Arch: "amd64"})),
			Expect{roots: roots, SNPMeasurements: []string{snpMeasurement}, Now: awsRecorded}},
		"tdx": {must(attest.OpenTDX(td.quote, attest.Options{Files: files(man), Arch: "amd64"})), tdx},
	} {
		t.Run(name, func(t *testing.T) {
			c.exp.Nonce, c.exp.Manifest = nonce, man
			ev := must(c.d.Evidence(nonce, man))
			onlyFail(t, Verify(ev, c.exp), same)
			for _, arch := range []string{"arm64", ""} { // there are no such machines
				ev.Arch = arch
				mustFail(t, Verify(ev, c.exp), same)
				mustFail(t, Verify(ev, c.exp), "the server measured the names")
			}
			ev.Arch, ev.Kind = "amd64", attest.KindBareMetal
			mustFail(t, Verify(ev, c.exp), map[string]string{"sev-snp": `evidence of kind "baremetal"`, "tdx": "events: engine, server, "}[name])
		})
	}

	// NitroTPM is on both architectures and signs neither; the server measures it
	m := &nitrotest.TPM{Signer: nitroSigner(t), Now: nitroNow}
	man = build("linux/arm64")
	exp := Expect{Nonce: nonce, nitroRoots: m.Signer.Roots(), Manifest: man, Now: nitroNow, Platforms: []string{"nitrotpm"}}
	ev := nitroEvidence(t, openNitro(t, m, files(man)), nonce, man)
	onlyFail(t, Verify(ev, exp), same)
	ev.Arch = "amd64"
	mustFail(t, Verify(ev, exp), "the server measured the names")
	mustFail(t, Verify(ev, exp), "which nobody signed (--engine-sha256)")
	ev.Arch = "arm64"
	other := exp
	other.Manifest = build("linux/amd64")
	r := Verify(nitroEvidence(t, openNitro(t, m, files(other.Manifest)), nonce, other.Manifest), other)
	wantNone(t, r)
	hasCheck(t, r, "warn", "measured engine NOT compared: the manifest's is for linux/amd64, this machine is linux/arm64")
	// recorded from a server that only said it
	old, oldNonce := load(t, "nitrotpm")
	oldExp := Expect{Nonce: oldNonce, Platforms: []string{"nitrotpm"}, Now: nitroRecorded}
	wantNone(t, Verify(old, oldExp))
	old.Arch = "amd64"
	onlyFail(t, Verify(old, oldExp), "which nobody signed (--engine-sha256)")
	oldExp.EngineSHA256 = old.Events[0].SHA256
	wantNone(t, Verify(old, oldExp))
	exp.EngineSHA256 = hexSHA("the engine of the manifest")
	onlyFail(t, Verify(ev, exp), "measured engine is the expected one")
	exp.EngineSHA256 = hexSHA("engine")
	if r := Verify(ev, exp); !r.OK() {
		t.Fatalf("%q", failedChecks(r))
	}
}

// A kind nobody knows, on Azure's recording.
func TestUnknownKind(t *testing.T) {
	ev, nonce := load(t, "azure-snp-tls")
	ev.Kind = "something"
	onlyFail(t, Verify(ev, Expect{Nonce: nonce, Now: recordedTLS, PCRBases: recordedBases}), `evidence of kind "something"`)
}

// A GPU container's engine is the GPU program that its manifest names, not the CPU engine of the reference answer.
func TestEngineOfAGPUContainer(t *testing.T) {
	td, nonce := newFakeTDX(), []byte(strings.Repeat("n", 32))
	pinned := ""
	check := func(program string) *Result {
		man := []byte(`{"model":{"sha256":"` + hexSHA("weights") + `"},"gpu":{"family":"nvidia-linux","program_sha256":"` + hexSHA(program) + `"},` +
			`"reference":{"platform":"linux/amd64","engine_sha256":"` + hexSHA("the CPU's engine") + `"}}`)
		files, d := snpFiles(t, "weights"), sha256.Sum256(man)
		files[2].Digest = d[:]
		exp := td.expect()
		exp.Nonce, exp.Manifest, exp.EngineSHA256 = nonce, man, pinned
		return Verify(must(must(attest.OpenTDX(td.quote, attest.Options{Files: files, Arch: "amd64"})).Evidence(nonce, man)), exp)
	}
	r := check("engine") // (what snpFiles has measured as the engine)
	wantNone(t, r)
	hasCheck(t, r, "ok", "measured engine is the manifest's program for the GPU")
	hasCheck(t, r, "warn", "the model runs on a GPU, and nothing here says that it is a genuine one")
	onlyFail(t, check("another program"), "measured engine is the manifest's program for the GPU")

	// the engine pinned: the CPU maker's proof covers the GPU no more than before
	pinned = hexSHA("engine")
	r = check("engine")
	wantNone(t, r)
	hasCheck(t, r, "ok", "measured engine is the expected one")
	hasCheck(t, r, "warn", "the model runs on a GPU, and nothing here says that it is a genuine one")
}
