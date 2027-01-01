package verify

import (
	"bytes"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"llm-asm/server/internal/attest"
)

// Every part of genuine evidence and of genuine answers, taken out, filled in or changed, one at a time: the verdict has to
// turn. What may change without that is in unsignedParts, and nothing else. So a field that somebody adds later and that no
// check looks at is found here, also one that nobody has thought of.

// unsignedParts: of which samples, a pattern of "path: what was done to it", what the verdict then says about it ("" where it
// shows nothing of it at all), and why that may be. One that fits nothing any more is an error.
var unsignedParts = []struct{ of, part, says, why string }{
	{".*", `events\[\w+\]\.path: .*`, "by the server's word)", "where a file lay is shown as the server's word, and decides nothing"},
	{".*", `(ak|ak\.cert|quote|event_log|platform\.(document|report|vlek|vcek|chain|td_quote|hcl_report|user_data|user_data_error)): filled in.*`, "", "what the evidence of another platform has: not read on this one"},
	{".*", `pcrs: one more`, "", "a register that the signature doesn't cover: not read"},
	{".*", `mode: .*`, "", "the server's word on its settings: in no verdict"},
	{".*", `note: .*`, "", "a remark for whoever reads the evidence: tie verify neither reads nor shows it"},
	{"(aws-snp|gcp-).*", `pcr: .*`, "", "this platform has no such register"},
	{"(aws-snp|gcp-|azure-).*", `arch: .*`, "", "not read: the hardware of a confidential VM is x86-64"},
	{"nitrotpm-bm.*", `arch: .*`, "", "for the name of the boot file in a sentence"},
	{"[\\w-]+", `build: .*`, "the given manifest", "the caller gave a manifest: that one counts, and this one isn't read"},
	{"[\\w-]+-bm.*", `event_log, beside the registers that count: .*`, "", "what the firmware wrote about other registers"},
	{"(gcp|nitrotpm)-bm.*", `event_log, the text beside a digest: .*`, "", "the digests replay to the signed register, and Events has the names"},
	{"azure-tdx", `platform\.hcl_report: .*`, "", "the check that covers it fails with every recording from Azure on Intel, so also with a changed one"},
	{"gcp-(tdx|bm)|azure-tdx", `platform\.td_quote, past its certificates: .*`, "", "zeros up to the size of the buffer"},
	{"azure-.*", `platform\.hcl_report, beside what is signed: .*`, "", "its header, and zeros up to the size of the register"},
	{"azure-.*", `platform\.user_data: emptied`, "", "what the report has counts; this copy is compared only if it's there"},
	{"azure-.*", `ak\.cert: .*`, "", "Azure's certificate for the key: the processor's report covers the key itself"},
	{"azure-.*", `ak\.handle: .*`, "", "where the key lay in the TPM: not read"},
	{"azure-.*", `ak\.public, its description: .*|ak\.public: one byte more`, "description in the evidence, which nobody signed", "the key's description; the key itself is covered"},
	{"(azure|gcp)-.*", `platform\.chain: .*`, "", "AMD's roots are the verifier's own"},
	{".*", `platform\.report: one byte more`, "", "past the end of the report"},
	{".*", `quote\.signature: one byte more`, "", "past the end of the signature"},
	{"google.*", `gpu\.chain: given twice`, "", "the same certificates again"},

	{"aws.*", `choices.*`, "the words themselves are NOT covered", "a receipt of a release up to v0.8.6"},
	{"nitro.*", `choices(\[0\])?: taken out`, "there is none here to compare it with", "a receipt without its answer"},
	{".*", `(id|model|object|created|usage.*|choices\[0\]\.(index|message\.role)): .*`, "what else stands in the answer", "the server's own, beside the receipt"},
	{".*", `(choices|receipt): with an unknown member before it`, "what else stands in the answer", "the same"},
	{"aws.*", `receipt\.signature\.\w+: with an unknown member before it`, "", "nothing reads it"},
}

type sample struct {
	name  string
	check func(change func(*attest.Evidence)) *Result
	ev    func() *attest.Evidence
	only  string // the part of the evidence that this check reads: a pattern of paths
}

func evidenceSamples(t *testing.T) []sample {
	read := func(name string) []byte { return must(os.ReadFile("testdata/" + name)) }
	collateral := func(name string) (c *TDXCollateral) {
		if err := json.Unmarshal(read(name+"-collateral.json"), &c); err != nil {
			t.Fatal(err)
		}
		return c
	}
	var out []sample
	add := func(name string, exp Expect) {
		what := name
		if exp.Manifest == nil {
			what += ", with its own manifest"
		}
		out = append(out, sample{what, func(change func(*attest.Evidence)) *Result {
			ev, nonce := load(t, name)
			e := exp
			e.Nonce = nonce
			if change != nil {
				change(ev)
			}
			return Verify(ev, e)
		}, func() *attest.Evidence { ev, _ := load(t, name); return ev }, ""})
	}
	for _, c := range clouds {
		add(c.name+"-snp", Expect{Manifest: cloudManifest(t, c.name), SNPMeasurements: []string{c.measurement}, Now: c.recorded, TLSKey: tlsKey(t, c.name+"-snp")})
	}
	add("azure-snp-receipt", Expect{Manifest: read("azure-snp-receipt-BUILD.JSON"), PCRBases: recordedBases, SNPMeasurements: []string{azureMeasurement},
		Now: time.Date(2026, 12, 23, 4, 50, 0, 0, time.UTC), TLSKey: tlsKey(t, "azure-snp-receipt")})
	bm := bmExpect(t, nil)
	add("azure-bm", bm)
	tdx := Expect{Manifest: read("gcp-tdx-BUILD.JSON"), TLSKey: tlsKey(t, "gcp-tdx")}
	tdx.TDXMeasurements, tdx.TDXCollateral = []string{gcpMRTD}, collateral("gcp-tdx")
	tdx.RTMRs = map[int]string{0: gcpRTMR0, 1: gcpRTMR1, 2: gcpRTMR2, 3: strings.Repeat("00", 48)}
	tdx.Now = tdx.TDXCollateral.Fetched
	add("gcp-tdx", tdx)
	tbm := Expect{Manifest: read("gcp-bm-BUILD.JSON"), ImageDigests: []string{gcpBMImage}, ConfigSHA256: hexSHA(string(read("gcp-bm-LLM.CFG")))}
	tbm.TDXCollateral = collateral("gcp-bm")
	tbm.Now = tbm.TDXCollateral.Fetched
	add("gcp-bm", tbm)
	add("nitrotpm", Expect{Manifest: read("nitrotpm-BUILD.JSON"), PCRBases: recordedBases, PCRs: map[int]string{4: nitroPCR4, 7: nitroPCR7},
		Platforms: []string{"nitrotpm"}, Now: nitroRecorded, TLSKey: tlsKey(t, "nitrotpm")})
	add("nitrotpm-bm", Expect{Manifest: read("nitrotpm-bm-BUILD.JSON"), Now: time.Date(2026, 12, 24, 4, 21, 0, 0, time.UTC), Platforms: []string{"nitrotpm"},
		ImageDigests: []string{nitroBMImage}, ConfigSHA256: hexSHA(string(read("nitrotpm-bm-LLM.CFG")))})

	// nobody gave a manifest: the one in the evidence counts, and has to be the measured one
	add("aws-snp", Expect{SNPMeasurements: []string{awsMeasurement}, Now: awsRecorded, TLSKey: tlsKey(t, "aws-snp")})
	add("nitrotpm-bm", Expect{Now: time.Date(2026, 12, 24, 4, 21, 0, 0, time.UTC), Platforms: []string{"nitrotpm"},
		ImageDigests: []string{nitroBMImage}, ConfigSHA256: hexSHA(string(read("nitrotpm-bm-LLM.CFG")))})
	// Azure on Intel: one check fails with every recording (azure_tdx_test.go), so what counts is that another one does
	atdx := Expect{Manifest: read("azure-tdx-BUILD.JSON"), PCRBases: recordedBases, Platforms: []string{"azure-tdx"}, TLSKey: tlsKey(t, "azure-tdx")}
	atdx.TDXMeasurements, atdx.TDXCollateral = []string{azureMRTD}, collateral("azure-tdx")
	atdx.Now = atdx.TDXCollateral.Fetched
	add("azure-tdx", atdx)

	// a GPU in confidential mode, in the evidence of the no-OS image on Google Cloud, and the GPU's part of the verdict
	card := func() *attest.Evidence {
		ev := new(attest.Evidence)
		if err := json.Unmarshal(read("google-g4-noos-gpu.json"), ev); err != nil {
			t.Fatal(err)
		}
		return ev
	}
	out = append(out, sample{"google-g4-noos-gpu", func(change func(*attest.Evidence)) *Result {
		ev, r := card(), &Result{}
		nonce := must(hex.DecodeString(ev.Nonce))
		if change != nil {
			change(ev)
		}
		verifyGPU(r, ev, Expect{Nonce: nonce, Now: time.Date(2026, 12, 25, 18, 0, 0, 0, time.UTC)})
		return r
	}, card, `gpu\..*|events\[\w+\]\.sha256|events\[\w+\]`})

	// the CPU maker's word and the GPU's in one, by made-up signers (tdx_gpu_test.go)
	fake, gpu := newFakeTDX(), newFakeGPU(t, "GH100 A01 GSP BROM")
	both := fake.expect()
	both.nvidiaRoots, both.NeedGPU = gpu.roots, true
	server := must(attest.OpenTDX(fake.quote, attest.Options{Files: snpFiles(t, "weights"), Arch: "amd64", Mode: "exact",
		GPU: func(nonce []byte) (*attest.GPUReport, error) { return gpu.report(nonce), nil }}))
	raw := must(json.Marshal(must(server.Evidence(both.Nonce, both.Manifest))))
	made := func() *attest.Evidence { return must(attest.ReadEvidence(raw)) }
	out = append(out, sample{"made-tdx-gpu", func(change func(*attest.Evidence)) *Result {
		ev := made()
		if change != nil {
			change(ev)
		}
		return Verify(ev, both)
	}, made, `nonce|gpu.*|events\[\w+\]\.sha256|events\[\w+\]`}) // (the rest of Intel's half: gcp-tdx above)
	return out
}

type change struct {
	path, what string
	do         func(*attest.Evidence)
}

// at follows steps, which are fields and indexes, into evidence.
func at(ev *attest.Evidence, steps []any) reflect.Value {
	v := reflect.ValueOf(ev).Elem()
	for _, s := range steps {
		if v.Kind() == reflect.Pointer {
			v = v.Elem()
		}
		if i, ok := s.(int); ok {
			v = v.Index(i)
		} else {
			v = v.FieldByName(s.(string))
		}
	}
	return v
}

// changedStrings of what a string holds: a digit of hex, a letter of PEM or text in several places, half of it, nothing.
func changedStrings(s string) map[string]string {
	if s == "" {
		return map[string]string{"filled in": "x", "filled in with a digest": strings.Repeat("ab", 32)}
	}
	out := map[string]string{"emptied": "", "cut in half": s[:len(s)/2], "given twice": s + s}
	for i := range 5 {
		b, k := []byte(s), i*(len(s)-1)/4
		if b[k] == '0' {
			b[k] = '1'
		} else {
			b[k] = '0'
		}
		if string(b) != s {
			out[fmt.Sprintf("byte %d", k)] = string(b)
		}
	}
	return out
}

func changedBytes(b []byte) map[string][]byte {
	if len(b) == 0 {
		return map[string][]byte{"filled in": []byte("x"), "filled in with zeros": make([]byte, 64)}
	}
	out := map[string][]byte{"emptied": nil, "cut in half": b[:len(b)/2], "one byte less": b[:len(b)-1], "one byte more": append(slices.Clone(b), 1)}
	const places = 32
	for i := range places {
		c, k := slices.Clone(b), i*(len(b)-1)/(places-1)
		c[k] ^= 1
		out[fmt.Sprintf("byte %d", k)] = c
	}
	return out
}

// region says that a change of a long value is in a part of it that isn't what the check is about.
func region(ev *attest.Evidence, path string, was, is []byte) string {
	if len(was) == 0 || len(is) == 0 {
		return ""
	}
	switch path {
	case "event_log":
		alg, counts := uint16(algSHA384), []uint32{4, 15}
		switch ev.Platform.Type {
		case attest.PlatformAzureSNP, attest.PlatformAzureTDX:
			alg = algSHA256
		case attest.PlatformTDX:
			counts = []uint32{2, 4} // RTMR1 and RTMR3, as the log numbers them
		case attest.PlatformNitroTPM:
			counts = []uint32{4} // Events are held to PCR 15 themselves
		}
		of := func(b []byte) (l []LogEvent, err error) {
			all, err := attest.ParseEventLogOf(b, alg)
			for _, e := range all {
				if slices.Contains(counts, e.PCR) && e.Type != 3 { // (EV_NO_ACTION: a remark, in no register)
					l = append(l, e)
				}
			}
			return l, err
		}
		a, err := of(was)
		b, err2 := of(is)
		if err == nil && err2 == nil && reflect.DeepEqual(a, b) {
			return ", beside the registers that count"
		}
		for _, l := range [][]LogEvent{a, b} {
			for i := range l {
				l[i].Data = nil
			}
		}
		if err == nil && err2 == nil && reflect.DeepEqual(a, b) {
			return ", the text beside a digest"
		}
	case "ak.public": // a TPMT_PUBLIC of an RSA key: its attributes, its scheme and its size stand before the exponent and the modulus
		if len(was) == len(is) && len(is) > 18 && bytes.Equal(was[:2], is[:2]) && bytes.Equal(was[18:], is[18:]) {
			return ", its description"
		}
	case "platform.td_quote":
		if end := bytes.LastIndex(was, []byte("-----END CERTIFICATE-----")) + 25; end > 25 && len(is) >= end && bytes.Equal(was[:end], is[:end]) {
			return ", past its certificates"
		}
	case "platform.hcl_report":
		a, err := attest.ParseHCLReport(was)
		b, err2 := attest.ParseHCLReport(is)
		if err == nil && err2 == nil && bytes.Equal(a.HWReport, b.HWReport) && bytes.Equal(a.RuntimeData, b.RuntimeData) && a.ReportType == b.ReportType {
			return ", beside what is signed"
		}
	}
	return ""
}

// changesOf walks through everything that the type has, so also through what this evidence leaves empty.
func changesOf(ev *attest.Evidence) (out []change) {
	var walk func(v reflect.Value, steps []any, path string)
	add := func(path, what string, steps []any, do func(v reflect.Value)) {
		steps = slices.Clone(steps)
		out = append(out, change{path, what, func(ev *attest.Evidence) { do(at(ev, steps)) }})
	}
	walk = func(v reflect.Value, steps []any, path string) {
		switch v.Kind() {
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Type().Field(i)
				name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
				walk(v.Field(i), append(slices.Clone(steps), f.Name), strings.TrimPrefix(path+"."+name, "."))
			}
		case reflect.Pointer:
			if v.IsNil() {
				add(path, "filled in", steps, func(v reflect.Value) { v.Set(reflect.New(v.Type().Elem())) })
				return
			}
			add(path, "taken out", steps, func(v reflect.Value) { v.SetZero() })
			walk(v.Elem(), steps, path)
		case reflect.String:
			for what, s := range changedStrings(v.String()) {
				add(path, what, steps, func(v reflect.Value) { v.SetString(s) })
			}
		case reflect.Bool:
			add(path, "turned", steps, func(v reflect.Value) { v.SetBool(!v.Bool()) })
		case reflect.Int:
			add(path, "one more", steps, func(v reflect.Value) { v.SetInt(v.Int() + 1) })
			add(path, "another", steps, func(v reflect.Value) { v.SetInt(7) })
		case reflect.Map:
			for _, k := range v.MapKeys() {
				p := path + "." + k.String()
				add(p, "taken out", steps, func(v reflect.Value) { v.SetMapIndex(k, reflect.Value{}) })
				for what, s := range changedStrings(v.MapIndex(k).String()) {
					add(p, what, steps, func(v reflect.Value) { v.SetMapIndex(k, reflect.ValueOf(s)) })
				}
			}
			add(path, "one more", steps, func(v reflect.Value) {
				if v.IsNil() {
					v.Set(reflect.MakeMap(v.Type()))
				}
				v.SetMapIndex(reflect.ValueOf("9"), reflect.ValueOf("ab"))
			})
		case reflect.Slice:
			if v.Type().Elem().Kind() == reflect.Uint8 {
				for what, b := range changedBytes(v.Bytes()) {
					add(path+region(ev, path, v.Bytes(), b), what, steps, func(v reflect.Value) { v.SetBytes(b) })
				}
				return
			}
			for i := range v.Len() {
				p := fmt.Sprintf("%s[%d]", path, i)
				if e := v.Index(i); e.Kind() == reflect.Struct && e.FieldByName("Name").IsValid() {
					p = fmt.Sprintf("%s[%s]", path, e.FieldByName("Name"))
				}
				add(p, "taken out", steps, func(v reflect.Value) { v.Set(reflect.AppendSlice(v.Slice3(0, i, i), v.Slice(i+1, v.Len()))) })
				add(p, "twice", steps, func(v reflect.Value) { v.Set(reflect.Append(v.Slice3(0, v.Len(), v.Len()), v.Index(i))) })
				if i > 0 {
					add(p, "before its neighbour", steps, func(v reflect.Value) {
						a, b := reflect.ValueOf(v.Index(i-1).Interface()), reflect.ValueOf(v.Index(i).Interface())
						v.Index(i - 1).Set(b)
						v.Index(i).Set(a)
					})
				}
				walk(v.Index(i), append(slices.Clone(steps), i), p)
			}
			if v.Len() == 0 {
				add(path, "filled in", steps, func(v reflect.Value) { v.Set(reflect.MakeSlice(v.Type(), 1, 1)) })
			}
		default:
			out = append(out, change{path, "a type that this test can't change: " + v.Kind().String(), func(*attest.Evidence) {}})
		}
	}
	walk(reflect.ValueOf(ev).Elem(), nil, "")
	return out
}

// verdicts gives the verdict after each change.
func verdicts[C any](changes []C, one func(C) *Result) []*Result {
	got := make([]*Result, len(changes))
	var wg sync.WaitGroup
	next := make(chan int)
	for range runtime.GOMAXPROCS(0) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := range next {
				got[i] = one(changes[i])
			}
		}()
	}
	for i := range changes {
		next <- i
	}
	close(next)
	wg.Wait()
	return got
}

// TestEveryFieldCounts also plants its own mistakes: verdicts that forget a check must not get through it.
func TestEveryFieldCounts(t *testing.T) {
	used := make([]bool, len(unsignedParts))
	excused := func(sample, part string, r *Result) bool {
		for i, u := range unsignedParts {
			if regexp.MustCompile("^(?:"+u.of+")$").MatchString(sample) && regexp.MustCompile("^(?:"+u.part+")$").MatchString(part) &&
				(u.says == "" || slices.ContainsFunc(r.Checks, func(c Check) bool { return strings.Contains(c.What, u.says) })) {
				used[i] = true
				return true
			}
		}
		return false
	}
	report := func(t *testing.T, lines map[string][]string) {
		var paths []string
		for p := range lines {
			paths = append(paths, p)
		}
		sort.Strings(paths)
		for _, p := range paths {
			t.Errorf("%s: the verdict stays the same with it %s", p, strings.Join(lines[p], ", "))
		}
	}
	// look: the changes that no check of the genuine one's verdict minds and nothing excuses; as if the checks that say lost weren't there
	look := func(sample string, parts []string, got []*Result, genuine []string, lost string) map[string][]string {
		lines := map[string][]string{}
		for i, r := range got {
			turned := slices.ContainsFunc(failedChecks(r), func(f string) bool {
				return !slices.Contains(genuine, f) && (lost == "" || !regexp.MustCompile(lost).MatchString(f))
			})
			if !turned && !excused(sample, parts[i], r) {
				path, what, _ := strings.Cut(parts[i], ": ")
				lines[path] = append(lines[path], what)
			}
		}
		return lines
	}
	missed := map[string]bool{} // each has to be missed in some sample; in others a second check sees the same change
	planted := func(sample string, parts []string, got []*Result, genuine []string, checks ...string) {
		for _, lost := range checks {
			missed[lost] = missed[lost] || len(look(sample, parts, got, genuine, lost)) > 0
		}
	}
	for _, s := range evidenceSamples(t) {
		t.Run(s.name, func(t *testing.T) {
			genuine := failedChecks(s.check(nil))
			if want := map[bool]int{true: 1}[s.name == "azure-tdx"]; len(genuine) != want {
				t.Fatalf("the genuine one fails: %q", genuine)
			}
			var changes []change
			var parts []string
			for _, c := range changesOf(s.ev()) {
				if s.only == "" || regexp.MustCompile("^(?:"+s.only+")$").MatchString(c.path) {
					changes, parts = append(changes, c), append(parts, c.path+": "+c.what)
				}
			}
			if len(changes) < 100 {
				t.Fatalf("only %d changes", len(changes))
			}
			got := verdicts(changes, func(c change) *Result { return s.check(c.do) })
			report(t, look(s.name, parts, got, genuine, ""))
			planted(s.name, parts, got, genuine, "nonce", "replay|covers the measurements|events are the measurements|GPU report signed", "manifest is|this start's session")
		})
	}
	for _, a := range answerSamples(t) {
		t.Run(a.name, func(t *testing.T) {
			if r := a.check(a.answer); !r.OK() {
				t.Fatalf("the genuine one fails: %q", failedChecks(r))
			}
			changes := jsonChanges(t, a.answer)
			var parts []string
			for _, c := range changes {
				parts = append(parts, c.path+": "+c.what)
			}
			got := verdicts(changes, func(c jsonChange) *Result { return a.check(c.answer) })
			report(t, look(a.name, parts, got, nil, ""))
			planted(a.name, parts, got, nil, "signature is its key's", "answer's text", "given request|evidence for this receipt")
		})
	}
	for lost, found := range missed {
		if !found {
			t.Errorf("planted: a verdict without the checks that say %q got through", lost)
		}
	}
	for i, u := range unsignedParts {
		if !used[i] {
			t.Errorf("unsignedParts: nothing fits %q of %s any more: take it out", u.part, u.of)
		}
	}
}

// ---- answers with their receipts, changed in their text, so that the order and the blanks of the rest stay

type answerSample struct {
	name   string
	answer []byte
	check  func(answer []byte) *Result
}

func answerSamples(t *testing.T) (out []answerSample) {
	read := func(name string) []byte { return must(os.ReadFile("testdata/" + name)) }
	add := func(name, answer, request string, exp Expect) {
		ev, _ := load(t, name)
		req := read(request)
		out = append(out, answerSample{strings.TrimSuffix(answer, "-answer.json") + " answer", read(answer),
			func(b []byte) *Result { return VerifyReceipt(b, req, ev, exp) }})
	}
	aws := Expect{Manifest: read("aws-snp-receipt-BUILD.JSON"), SNPMeasurements: []string{awsMeasurement}, Now: time.Date(2026, 12, 23, 4, 2, 0, 0, time.UTC)}
	add("aws-snp-receipt", "aws-snp-receipt-answer.json", "aws-snp-receipt-request.json", aws)
	add("aws-snp-receipt", "aws-snp-receipt-stream-answer.json", "aws-snp-receipt-stream-request.json", aws)
	image := Expect{Manifest: read("nitrotpm-bm-BUILD.JSON"), Platforms: []string{"nitrotpm"}, ImageDigests: []string{nitroBMImage}, ConfigSHA256: hexSHA(string(read("nitrotpm-bm-LLM.CFG")))}
	add("nitrotpm-bm-capital", "nitrotpm-bm-capital-answer.json", "nitrotpm-bm-capital-request.json", image)
	add("nitrotpm-bm-sampled", "nitrotpm-bm-sampled-answer.json", "nitrotpm-bm-sampled-request.json", image)
	return out
}

type jsonChange struct {
	path, what string
	answer     []byte
}

// jsonChanges: each member and element of the answer taken out, each value changed, and a member put in beside each.
func jsonChanges(t *testing.T, raw []byte) (out []jsonChange) {
	put := func(path, what string, from, to int, with string) {
		out = append(out, jsonChange{path, what, slices.Concat(raw[:from], []byte(with), raw[to:])})
	}
	i := 0
	blanks := func() {
		for i < len(raw) && strings.IndexByte(" \t\r\n", raw[i]) >= 0 {
			i++
		}
	}
	text := func() string {
		from := i
		for i++; raw[i] != '"'; i++ {
			if raw[i] == '\\' {
				i++
			}
		}
		i++
		return string(raw[from:i])
	}
	var value func(path string)
	list := func(path string, closing byte, named bool) {
		i++
		for n := 0; ; n++ {
			blanks()
			if raw[i] == closing {
				i++
				return
			}
			from, p := i, fmt.Sprintf("%s[%d]", path, n)
			if named {
				name := text()
				p = strings.TrimPrefix(path+"."+strings.Trim(name, `"`), ".")
				blanks()
				i++ // :
				blanks()
			}
			value(p)
			blanks()
			to := i
			if raw[i] == ',' {
				i++
				put(p, "taken out", from, i, "")
			} else {
				k := from - 1
				for raw[k] != ',' && raw[k] != '{' && raw[k] != '[' {
					k--
				}
				if raw[k] != ',' {
					k++
				}
				put(p, "taken out", k, to, "")
			}
			if named {
				put(p, "with an unknown member before it", from, from, `"new_member":1,`)
			} else {
				put(p, "twice", from, from, string(raw[from:to])+",")
			}
		}
	}
	value = func(path string) {
		from := i
		switch c := raw[i]; {
		case c == '{':
			list(path, '}', true)
		case c == '[':
			list(path, ']', false)
			put(path, "with one more", i-1, i-1, map[bool]string{true: "1", false: ",1"}[i-from == 2])
		case c == '"':
			s := text()
			put(path, "emptied", from, i, `""`)
			put(path, "null", from, i, "null")
			for _, k := range []int{1, len(s) / 2, len(s) - 2} {
				if k > 0 && k < len(s)-1 && s[k] != '\\' && s[k-1] != '\\' && s[k] < 0x80 {
					other := "0"
					if s[k] == '0' {
						other = "1"
					}
					put(path, fmt.Sprintf("letter %d", k), from+k, from+k+1, other)
				}
			}
		default:
			for i < len(raw) && strings.IndexByte(",]} \t\r\n", raw[i]) < 0 {
				i++
			}
			for _, w := range []string{"null", "true", "false", "7", string(raw[from:i]) + "1"} {
				if w != string(raw[from:i]) && !strings.HasSuffix(w, "e1") && !strings.HasSuffix(w, "l1") {
					put(path, "made "+w, from, i, w)
				}
			}
		}
	}
	if raw[0] == '{' { // a streamed answer is one object a line, after "data: "
		value("")
		return out
	}
	rows := bytes.Count(raw, []byte("\ndata: ")) + 1
	for n := 0; i < len(raw); {
		blanks()
		if !bytes.HasPrefix(raw[i:], []byte("data: ")) {
			break
		}
		from := i
		if i += 6; raw[i] != '{' {
			for i < len(raw) && raw[i] != '\n' {
				i++
			}
			put("stream end", "taken out", from, i, "")
			continue
		}
		which := "stream line"
		if bytes.Contains(raw[i:i+bytes.IndexByte(raw[i:], '\n')], []byte(`"receipt":`)) {
			which = "stream receipt"
		}
		if value(which); which != "stream receipt" || rows > 0 {
			put(which, "taken out", from, i, "")
			put(which, "twice", from, from, string(raw[from:i])+"\n\n")
		}
		n++
	}
	if len(out) < 40 {
		t.Fatalf("only %d changes of %s", len(out), base64.StdEncoding.EncodeToString(raw[:min(60, len(raw))]))
	}
	return out
}
