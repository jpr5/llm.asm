package verify

import (
	"crypto/sha256"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// An image with a program that its builder compiled doesn't pass for the release's.
func TestOwnProgramsAreSaid(t *testing.T) {
	signer, roots := testSigner(t)
	mine := hexSHA("mine")
	for _, c := range []struct{ version, own, want string }{
		{"1.2.3+own", `"engine linux/amd64":"` + mine + `"`, "the engine (linux/amd64) is NOT release 1.2.3's: whoever built this put in a program of their own, sha256 " + mine},
		{"1.2.3", `"engine linux/amd64":"` + mine + `"`, "the engine (linux/amd64) is NOT release 1.2.3's"}, // before versions had the mark
		{"1.2.3+own", `"server-attest linux/amd64":"` + mine + `"`, "the server (linux/amd64) is NOT release 1.2.3's"},
		{"1.2.3+own", `"boot-attest linux/amd64":"` + mine + `"`, "the boot file, engine and server in one (linux/amd64), is NOT release 1.2.3's"},
		{"1.2.3+own", `"boot-gpu-nvidia-ga10x linux/amd64":"` + mine + `"`, "the boot file, engine and server in one (linux/amd64), is NOT release 1.2.3's"},
		{"1.2.3+own", ``, "a program in this image is NOT release 1.2.3's, and the build manifest doesn't say which"},
		{"1.2.3", ``, ""},
	} {
		build := `{"engine":{"version":"` + c.version + `","revision":"abc","own":{` + c.own + `}},"model":{"sha256":"` + hexSHA("weights") + `"}}`
		files := snpFiles(t, "weights")
		sum := sha256.Sum256([]byte(build))
		files[2].Digest = sum[:]
		d, err := attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files, Arch: "amd64", Mode: "exact"})
		if err != nil {
			t.Fatal(err)
		}
		ev, err := d.Evidence([]byte("whoever asked, whenever, 32 byte"), []byte(build))
		if err != nil {
			t.Fatal(err)
		}
		exp := Expect{roots: roots, Manifest: []byte(build), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
		receipt := d.SignReceipt([]byte(strings.Replace(unsigned("weights", "{}"), "1.2.3", c.version, 1)))
		r := VerifyReceipt(receipt, []byte("{}"), ev, exp)
		if !r.OK() {
			t.Fatalf("%s: %q", c.own, failedChecks(r))
		}
		var said []string
		for _, x := range r.Checks {
			if strings.Contains(x.What, "is NOT release") {
				if said = append(said, x.What); x.Status != "warn" {
					t.Errorf("%s: %s", x.Status, x.What)
				}
			}
		}
		if len(said) != map[bool]int{true: 1}[c.want != ""] || c.want != "" && !strings.HasPrefix(said[0], c.want) {
			t.Errorf("%s, %s: said %q, want %q", c.version, c.own, said, c.want)
		}
	}
}
