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
			ev.Arch = "arm64" // there are no such machines
			onlyFail(t, Verify(ev, c.exp), same)
			ev.Arch = ""
			onlyFail(t, Verify(ev, c.exp), same)
			ev.Arch, ev.Kind = "amd64", attest.KindBareMetal
			mustFail(t, Verify(ev, c.exp), map[string]string{"sev-snp": `evidence of kind "baremetal"`, "tdx": "events: engine, server, "}[name])
		})
	}

	// NitroTPM is on both architectures and signs neither
	m := &nitrotest.TPM{Signer: nitroSigner(t), Now: nitroNow}
	man = build("linux/arm64")
	exp := Expect{Nonce: nonce, nitroRoots: m.Signer.Roots(), Manifest: man, Now: nitroNow, Platforms: []string{"nitrotpm"}}
	ev := nitroEvidence(t, openNitro(t, m, files(man)), nonce, man)
	onlyFail(t, Verify(ev, exp), same)
	ev.Arch = "amd64"
	r := Verify(ev, exp)
	hasCheck(t, r, "warn", "measured engine NOT compared: the manifest's is for linux/arm64, and the server says it is linux/amd64")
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
	onlyFail(t, Verify(ev, Expect{Nonce: nonce, Now: recordedTLS}), `evidence of kind "something"`)
}
