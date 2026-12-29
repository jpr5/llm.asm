package verify

import (
	"encoding/json"
	"slices"
	"strings"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/steer"
)

// What steers a model never passes unsaid: not a file that nobody expected, not another file, strength or layers than the
// measured ones, and not a server that should be steered and isn't. The same for receipts.
func TestSteering(t *testing.T) {
	signer, roots := testSigner(t)
	build := `{"engine":{"version":"1.2.3","revision":"abc"},"model":{"sha256":"` + hexSHA("weights") + `"}}`
	info := steer.Info{SHA256: hexSHA("file"), Content: hexSHA("vectors"), Alpha: "1.5", Layers: "3,4"}
	start := func(steered bool) (*attest.Device, *attest.Evidence) {
		files := snpFiles(t, "weights")
		if steered {
			files = slices.Insert(files, 4, attest.File{Name: attest.SteerEvent, Path: "none.gguf", Digest: info.Digest()})
		}
		d, err := attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files, Arch: "amd64", Mode: "exact"})
		if err != nil {
			t.Fatal(err)
		}
		ev, err := d.Evidence([]byte("whoever asked, whenever, 32 byte"), []byte(build))
		if err != nil {
			t.Fatal(err)
		}
		if steered {
			i := info
			ev.Steering = &i
		}
		return d, ev
	}
	exp := Expect{roots: roots, Nonce: []byte("whoever asked, whenever, 32 byte"), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
	fails := func(what string, r *Result, says string) {
		t.Helper()
		for _, f := range failedChecks(r) {
			if strings.Contains(f, says) {
				return
			}
		}
		t.Errorf("%s: want a failed check with %q, failed: %q", what, says, failedChecks(r))
	}
	// what the fixture fails in by itself has nothing to do with steering
	steerFails := func(r *Result) (out []string) {
		for _, f := range failedChecks(r) {
			if strings.Contains(strings.ToLower(f), "steer") {
				out = append(out, f)
			}
		}
		return out
	}
	right := exp
	right.SteerSHA256, right.SteerAlpha = strings.ToUpper(info.SHA256), "1.5"

	_, plain := start(false)
	if f := steerFails(Verify(plain, exp)); f != nil {
		t.Errorf("not steered, and nothing expected: %q", f)
	}
	fails("not steered, and it should be", Verify(plain, right), "this server measured no steering")
	plain.Steering = &info
	fails("said and not measured", Verify(plain, right), "no measurement does")

	d, ev := start(true)
	if f := steerFails(Verify(ev, right)); f != nil {
		t.Errorf("the expected steering: %q", f)
	}
	fails("nobody expected it", Verify(ev, exp), "add --steer FILE; if you only know its SHA-256, --steer-sha256 "+info.SHA256+"")
	other := right
	other.SteerSHA256 = hexSHA("another")
	fails("another file expected", Verify(ev, other), "steered by the expected file")
	other = right
	other.SteerAlpha = "1"
	fails("another strength expected", Verify(ev, other), "strength is the expected one")
	other.SteerAlpha = ""
	hasCheck(t, Verify(ev, other), "warn", "is NOT compared with anything")

	for what, change := range map[string]func(i *steer.Info){
		"file": func(i *steer.Info) { i.SHA256 = hexSHA("another") }, "content": func(i *steer.Info) { i.Content = hexSHA("another") },
		"alpha": func(i *steer.Info) { i.Alpha = "1.25" }, "layers": func(i *steer.Info) { i.Layers = "3,5" },
	} {
		_, ev := start(true)
		change(ev.Steering)
		fails("the evidence names another "+what, Verify(ev, right), "measured steering is the one named")
	}
	_, silent := start(true)
	silent.Steering = nil
	fails("measured and not said", Verify(silent, right), "the evidence doesn't say by what")

	receipt := func(i *steer.Info) *Result {
		raw := unsigned("weights", "{}")
		if i != nil {
			b, _ := json.Marshal(i)
			raw = strings.Replace(raw, `"engine":{`, `"steering":`+string(b)+`,"engine":{`, 1)
		}
		return VerifyReceipt(d.SignReceipt([]byte(raw)), []byte("{}"), ev, right)
	}
	if f := steerFails(receipt(&info)); f != nil {
		t.Errorf("the steered model's receipt: %q", f)
	}
	fails("a receipt without it", receipt(nil), "it says nothing of steering")
	swapped := info
	swapped.Alpha = "2"
	fails("a receipt with another", receipt(&swapped), "what steered its model is what was measured")
}
