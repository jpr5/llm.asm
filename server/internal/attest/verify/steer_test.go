package verify

import (
	"encoding/hex"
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
			ev.Steering = must(json.Marshal(info))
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
	right.Steer = []SteerFile{{strings.ToUpper(info.SHA256), "1.5"}}

	_, plain := start(false)
	if f := steerFails(Verify(plain, exp)); f != nil {
		t.Errorf("not steered, and nothing expected: %q", f)
	}
	fails("not steered, and it should be", Verify(plain, right), "this server measured no steering")
	plain.Steering = must(json.Marshal(info))
	fails("said and not measured", Verify(plain, right), "no measurement does")

	d, ev := start(true)
	if f := steerFails(Verify(ev, right)); f != nil {
		t.Errorf("the expected steering: %q", f)
	}
	fails("nobody expected it", Verify(ev, exp), "add --steer FILE; if you only know its SHA-256, --steer-sha256 "+info.SHA256+"")
	other := right
	other.Steer = []SteerFile{{hexSHA("another"), "1.5"}}
	fails("another file expected", Verify(ev, other), "steered by the expected file")
	other = right
	other.Steer = []SteerFile{{info.SHA256, "1"}}
	fails("another strength expected", Verify(ev, other), "strength is the expected one")
	other.Steer = []SteerFile{{info.SHA256, ""}}
	hasCheck(t, Verify(ev, other), "warn", "is NOT compared with anything")

	for what, change := range map[string]func(i *steer.Info){
		"file": func(i *steer.Info) { i.SHA256 = hexSHA("another") }, "content": func(i *steer.Info) { i.Content = hexSHA("another") },
		"alpha": func(i *steer.Info) { i.Alpha = "1.25" }, "layers": func(i *steer.Info) { i.Layers = "3,5" },
	} {
		_, ev := start(true)
		i := info
		change(&i)
		ev.Steering = must(json.Marshal(i))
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

// Where requests choose: every file that they can choose has to be named for the server, and for an answer the one that it used.
func TestSteeringFiles(t *testing.T) {
	signer, roots := testSigner(t)
	build := `{"engine":{"version":"1.2.3","revision":"abc"},"model":{"sha256":"` + hexSHA("weights") + `"}}`
	one := func(n string) steer.Info {
		return steer.Info{SHA256: hexSHA(n), Content: hexSHA(n + " vectors"), Alpha: "1.5", Layers: "3,4"}
	}
	full := steer.List{Default: "none", Files: []steer.Named{{Name: "a", Info: one("a")}, {Name: "b", Info: one("b")}}}
	start := func(l steer.List) (*attest.Device, *attest.Evidence) {
		files := slices.Insert(snpFiles(t, "weights"), 4, attest.File{Name: attest.SteerEvent, Path: "none", Digest: l.Digest()})
		d, err := attest.OpenSNP((&fakeSNP{signer: signer, certs: true}).quote, nil, attest.Options{Files: files, Arch: "amd64", Mode: "exact"})
		if err != nil {
			t.Fatal(err)
		}
		ev, err := d.Evidence([]byte("whoever asked, whenever, 32 byte"), []byte(build))
		if err != nil {
			t.Fatal(err)
		}
		ev.SteeringFiles = must(json.Marshal(l))
		return d, ev
	}
	expect := func(names ...string) Expect {
		e := Expect{roots: roots, Nonce: []byte("whoever asked, whenever, 32 byte"), SNPMeasurements: []string{snpMeasurement}, Now: time.Date(2026, 12, 9, 0, 0, 0, 0, time.UTC)}
		for _, n := range names {
			e.Steer = append(e.Steer, SteerFile{SHA256: hexSHA(n), Alpha: "1.5"})
		}
		return e
	}
	check := func(what string, r *Result, says ...string) { // the failed checks that speak of steering, one for each of says
		t.Helper()
		var failed []string
		for _, f := range failedChecks(r) {
			if strings.Contains(strings.ToLower(f), "steer") {
				failed = append(failed, f)
			}
		}
		ok := len(failed) == len(says)
		for i := range says {
			ok = ok && strings.Contains(failed[i], says[i])
		}
		if !ok {
			t.Errorf("%s: failed %q, want %q", what, failed, says)
		}
	}
	d, ev := start(full)
	check("both named", Verify(ev, expect("a", "b")))
	check("in another order", Verify(ev, expect("b", "a")))
	check("one not named", Verify(ev, expect("a")), `can choose to be STEERED by "b"`)
	check("none named", Verify(ev, expect()), `STEERED by "a"`, `STEERED by "b"`)
	check("one that isn't loaded", Verify(ev, expect("a", "b", "c")), "the expected steering file")
	alpha := expect("a", "b")
	alpha.Steer = alpha.Steer[:1]
	alpha.ExpectAlpha("1")
	alpha.Steer = append(alpha.Steer, SteerFile{SHA256: hexSHA("b")})
	check("a strength", Verify(ev, alpha), "each request says how strongly")
	byDefault := full
	byDefault.Default = "b"
	_, ev2 := start(byDefault)
	hasCheck(t, Verify(ev2, expect("a", "b")), "warn", `a request that doesn't choose is steered by "b"`)
	for what, change := range map[string]func(l *steer.List){
		"default": func(l *steer.List) { l.Default = "a" }, "limit": func(l *steer.List) { l.Max = "9" }, "a file less": func(l *steer.List) { l.Files = l.Files[:1] },
		"a file": func(l *steer.List) { l.Files[1].SHA256 = hexSHA("a") }, "a strength": func(l *steer.List) { l.Files[1].Alpha = "1" },
	} {
		_, ev := start(full)
		l := full
		l.Files = slices.Clone(l.Files)
		change(&l)
		ev.SteeringFiles = must(json.Marshal(l))
		check("the evidence has another "+what, Verify(ev, expect("a", "b")), "measured list of steering files is the one named")
	}
	_, both := start(full)
	both.Steering = must(json.Marshal(one("a")))
	check("one for all and a choice", Verify(both, expect("a", "b")), "says that one file steers every request, and that each request chooses")
	_, silent := start(full)
	bad := *silent
	bad.SteeringFiles = []byte(`{"files": 1}`)
	check("what can't be read", Verify(&bad, expect("a", "b")), "can be read")
	silent.SteeringFiles = nil
	check("measured and not said", Verify(silent, expect("a", "b")), "doesn't say by what")

	list := hex.EncodeToString(full.Digest())
	receipt := func(members string) []byte {
		return d.SignReceipt([]byte(strings.Replace(unsigned("weights", "{}"), `"engine":{`, members+`"engine":{`, 1)))
	}
	said := func(i steer.Info) string { b, _ := json.Marshal(i); return `"steering":` + string(b) + `,` }
	of := `"steering_list":"` + list + `",`
	mild := one("a")
	mild.Alpha = "0.5"
	mildly := expect("a")
	mildly.ExpectAlpha("0.5")
	for _, c := range []struct {
		what, members string
		exp           Expect
		says          []string
	}{
		{"steered by the one that is named", said(one("a")) + of, expect("a"), nil},
		{"both named", said(one("a")) + of, expect("b", "a"), nil},
		{"by the other one", said(one("a")) + of, expect("b"), []string{`STEERED by "a"`}},
		{"nobody expected it", said(one("a")) + of, expect(), []string{`STEERED by "a"`}},
		{"not steered", `"steering":"none",` + of, expect(), nil},
		{"not steered, and it should be", `"steering":"none",` + of, expect("a"), []string{"it wasn't steered at all"}},
		{"at the strength that was asked for", said(mild) + of, mildly, nil},
		{"at another strength", said(mild) + of, expect("a"), []string{"strength is the expected one"}},
		{"it says nothing", "", expect("a"), []string{"it says nothing of steering"}},
		{"it says nothing of the list", said(one("a")), expect("a"), []string{"what steered its model is what was measured"}},
		{"none, of no list", `"steering":"none",`, expect(), []string{"doesn't say of which"}},
		{"of another list", said(one("a")) + `"steering_list":"` + hexSHA("x") + `",`, expect("a"), []string{"the measured ones"}},
		{"a list and no choice", of, expect(), []string{"it says nothing of steering"}},
		{"a file that isn't loaded", said(one("c")) + of, expect("c"), []string{"is one of them"}},
	} {
		check("a receipt: "+c.what, VerifyReceipt(receipt(c.members), []byte("{}"), ev, c.exp), c.says...)
	}
	hasCheck(t, VerifyReceipt(receipt(said(one("a"))+of), []byte("{}"), ev, expect("a")), "info", `not used for this answer: "b"`)
	if r := VerifyReceipt(receipt(`"steering":"b",`+of), []byte("{}"), ev, expect("b")); r.OK() {
		t.Error("a receipt that names no file by its hash passes")
	}
}
