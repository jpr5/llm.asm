package verify

import (
	"bytes"
	"crypto/x509"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"math/big"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-sev-guest/abi"
	"google.golang.org/protobuf/proto"

	"llm-asm/server/internal/attest"
)

// Genuine proofs of every cloud and genuine answers, changed at random: nothing may stop the program or take long, and a
// verdict that stays good is only allowed where TestEveryFieldCounts says why (unsignedParts), and for the same words.

// spliced: b with a piece of it overwritten, taken out, put in, cut off, or said twice.
func spliced(b []byte, op uint8, at, n uint32, with []byte) []byte {
	i := int(at) % (len(b) + 1)
	j := min(len(b), i+int(n%4096))
	switch op % 6 {
	case 0:
		c := slices.Clone(b)
		copy(c[i:], with)
		return c
	case 1:
		return slices.Concat(b[:i], with, b[i:])
	case 2:
		return slices.Concat(b[:i], with, b[j:])
	case 3:
		return slices.Clone(b[:i])
	case 4:
		return slices.Concat(b[:j], b[i:])
	}
	if i == len(b) {
		return append(slices.Clone(b), 0)
	}
	c := slices.Clone(b)
	c[i] ^= byte(1 << (n % 8))
	return c
}

type leaf struct {
	path  string
	steps []any
	key   string // of a map
}

// leaves: every text and every bytes value that this evidence has.
func leaves(ev *attest.Evidence) (out []leaf) {
	var walk func(v reflect.Value, steps []any, path string)
	walk = func(v reflect.Value, steps []any, path string) {
		switch v.Kind() {
		case reflect.Struct:
			for i := range v.NumField() {
				f := v.Type().Field(i)
				name, _, _ := strings.Cut(f.Tag.Get("json"), ",")
				walk(v.Field(i), append(slices.Clone(steps), f.Name), strings.TrimPrefix(path+"."+name, "."))
			}
		case reflect.Pointer:
			if !v.IsNil() {
				walk(v.Elem(), steps, path)
			}
		case reflect.String:
			out = append(out, leaf{path, steps, ""})
		case reflect.Map:
			for _, k := range v.MapKeys() {
				out = append(out, leaf{path + "." + k.String(), steps, k.String()})
			}
		case reflect.Slice:
			if v.Type().Elem().Kind() == reflect.Uint8 {
				out = append(out, leaf{path, steps, ""})
				return
			}
			for i := range v.Len() {
				p := fmt.Sprintf("%s[%d]", path, i)
				if e := v.Index(i); e.Kind() == reflect.Struct && e.FieldByName("Name").IsValid() {
					p = fmt.Sprintf("%s[%s]", path, e.FieldByName("Name"))
				}
				walk(v.Index(i), append(slices.Clone(steps), i), p)
			}
		}
	}
	walk(reflect.ValueOf(ev).Elem(), nil, "")
	slices.SortFunc(out, func(a, b leaf) int { return strings.Compare(a.path, b.path) })
	return out
}

// certificates in PEM, whatever stands between them and however their lines are broken; nil: none
func certificates(b []byte) (out [][]byte) {
	for p, rest := pem.Decode(b); p != nil; p, rest = pem.Decode(rest) {
		out = append(out, p.Bytes)
	}
	return out
}

// sameReport: AMD's report says the same in both. Its signature is checked over what was read of it, and the verdict goes by nothing else.
func sameReport(was, is []byte) bool {
	a, err := abi.ReportToProto(was)
	b, err2 := abi.ReportToProto(is)
	return err == nil && err2 == nil && len(was) == len(is) && proto.Equal(a, b)
}

// sameSaid: written in another way, the part says the same: what was read of it is what its signature is checked over, and what counts.
func sameSaid(path string, was, is []byte) bool {
	switch path {
	case "platform.report":
		return sameReport(was, is)
	case "platform.hcl_report":
		a, err := attest.ParseHCLReport(was)
		b, err2 := attest.ParseHCLReport(is)
		return err == nil && err2 == nil && sameReport(a.HWReport, b.HWReport) && bytes.Equal(a.RuntimeData, b.RuntimeData) && a.ReportType == b.ReportType
	case "ak.public": // an RSA key's modulus is a number, with or without zeros before it
		n := func(b []byte) *big.Int {
			if len(b) < 24 || len(b) < 24+int(b[22])<<8+int(b[23]) {
				return new(big.Int)
			}
			return new(big.Int).SetBytes(b[24 : 24+int(b[22])<<8+int(b[23])])
		}
		return n(was).Sign() > 0 && n(was).Cmp(n(is)) == 0 && bytes.Equal(was[:22], is[:22])
	case "platform.document":
		a, _, err := attest.ParseNitroDocument(was)
		b, _, err2 := attest.ParseNitroDocument(is)
		return err == nil && err2 == nil && bytes.Equal(a.Protected, b.Protected) && bytes.Equal(a.Payload, b.Payload) && bytes.Equal(a.Signature, b.Signature)
	case "gpu.chain": // the one that signs is the first; of the others only those on its way to NVIDIA's root count, wherever they stand
		a, b := pemBlocks(string(was)), pemBlocks(string(is))
		return len(b) > 0 && a[0].Equal(b[0]) && !slices.ContainsFunc(a, func(c *x509.Certificate) bool { return !slices.ContainsFunc(b, c.Equal) })
	}
	certs := certificates(was)
	return certs != nil && reflect.DeepEqual(certs, certificates(is))
}

// mayStay: unsignedParts has this change of this sample's part. A change is named as TestEveryFieldCounts names it, or "changed".
func mayStay(sample, path string, was, is []byte) bool {
	var whats []string
	switch {
	case len(was) == 0:
		whats = []string{"filled in"}
	case len(is) == 0:
		whats = []string{"emptied"}
	case bytes.Equal(is, slices.Concat(was, was)):
		whats = []string{"given twice"}
	case bytes.HasPrefix(is, was):
		whats = []string{"one byte more"}
	case len(is) == len(was):
		for i := range is {
			if is[i] != was[i] && len(whats) < 9 {
				whats = append(whats, fmt.Sprintf("byte %d", i))
			}
		}
	default:
		whats = []string{"changed"}
	}
	return !slices.ContainsFunc(whats, func(what string) bool {
		return !slices.ContainsFunc(unsignedParts, func(u struct{ of, part, says, why string }) bool {
			return regexp.MustCompile("^(?:"+u.of+")$").MatchString(sample) && regexp.MustCompile("^(?:"+u.part+")$").MatchString(path+": "+what)
		})
	})
}

// inTime stops the program with every goroutine's place when a verdict takes longer.
func inTime() (stop func()) {
	t := time.AfterFunc(20*time.Second, func() { panic("no verdict after 20 seconds") })
	return func() { t.Stop() }
}

var fuzzOnce = sync.OnceValue(func() *struct {
	evidence []sample
	leaves   [][]leaf
	genuine  [][]string
	answers  []answerSample
} {
	return new(struct {
		evidence []sample
		leaves   [][]leaf
		genuine  [][]string
		answers  []answerSample
	})
})

func fuzzSamples(t *testing.T) (ev []sample, l [][]leaf, genuine [][]string, answers []answerSample) {
	s := fuzzOnce()
	if s.evidence == nil {
		s.answers = answerSamples(t)
		for _, x := range evidenceSamples(t) {
			var here []leaf
			for _, p := range leaves(x.ev()) {
				if x.only == "" || regexp.MustCompile("^(?:"+x.only+")$").MatchString(p.path) {
					here = append(here, p)
				}
			}
			s.leaves, s.genuine = append(s.leaves, here), append(s.genuine, failedChecks(x.check(nil)))
			s.evidence = append(s.evidence, x)
		}
	}
	return s.evidence, s.leaves, s.genuine, s.answers
}

func FuzzEvidence(f *testing.F) {
	for s := range uint8(12) {
		for op := range uint8(6) {
			f.Add(s, uint16(s)*7+uint16(op), op, uint32(op)*97, uint32(3), []byte("\x00\xff"))
		}
	}
	f.Fuzz(func(t *testing.T, which uint8, field uint16, op uint8, at_, n uint32, with []byte) {
		samples, all, genuine, _ := fuzzSamples(t)
		w := int(which) % len(samples)
		s, l := samples[w], all[w][int(field)%len(all[w])]
		var was, is []byte
		defer inTime()()
		r := s.check(func(ev *attest.Evidence) {
			v := at(ev, l.steps)
			switch v.Kind() {
			case reflect.String:
				was = []byte(v.String())
				is = spliced(was, op, at_, n, with)
				v.SetString(string(is))
			case reflect.Map:
				was = []byte(v.MapIndex(reflect.ValueOf(l.key)).String())
				is = spliced(was, op, at_, n, with)
				v.SetMapIndex(reflect.ValueOf(l.key), reflect.ValueOf(string(is)))
			default:
				was = slices.Clone(v.Bytes())
				is = spliced(was, op, at_, n, with)
				v.SetBytes(is)
			}
		})
		if bytes.Equal(was, is) || sameSaid(l.path, was, is) || strings.EqualFold(strings.TrimSpace(string(was)), strings.TrimSpace(string(is))) && len(was) < 200 { // (hex)
			return
		}
		if slices.ContainsFunc(failedChecks(r), func(x string) bool { return !slices.Contains(genuine[w], x) }) {
			return
		}
		path := l.path + region(s.ev(), l.path, was, is)
		if !mayStay(s.name, path, was, is) {
			k := 0
			for k < min(len(is), len(was)) && is[k] == was[k] {
				k++
			}
			t.Errorf("%s: the verdict stays the same with another %s: from byte %d of %d %.40q, not %.40q", s.name, path, k, len(was), is[k:], was[k:])
		}
	})
}

// FuzzEvidenceText: whatever a server answers as its evidence, with every platform's expectations.
func FuzzEvidenceText(f *testing.F) {
	for _, p := range []string{"aws-snp", "azure-snp", "azure-bm", "azure-tdx", "gcp-tdx", "gcp-bm", "nitrotpm", "nitrotpm-bm"} {
		f.Add(uint8(0), must(os.ReadFile("testdata/"+p+"-evidence.json")))
	}
	f.Add(uint8(12), must(os.ReadFile("testdata/google-g4-noos-gpu.json")))
	f.Fuzz(func(t *testing.T, which uint8, raw []byte) {
		ev := new(attest.Evidence)
		if json.Unmarshal(raw, ev) != nil {
			return
		}
		samples, _, _, _ := fuzzSamples(t)
		defer inTime()()
		samples[int(which)%len(samples)].check(func(e *attest.Evidence) { *e = *ev })
		VerifyReceipt(raw, raw, ev, Expect{})
	})
}

// words is what a program that reads the answer shows of it: the text and the calls of every choice, whole or streamed.
func words(answer []byte) string {
	type message struct {
		Content, Refusal json.RawMessage
		ToolCalls        json.RawMessage `json:"tool_calls"`
	}
	var out strings.Builder
	one := func(b []byte) {
		var a struct {
			Choices []struct {
				Message, Delta message
			}
		}
		if json.Unmarshal(b, &a) != nil {
			return
		}
		for _, c := range a.Choices {
			for _, m := range []message{c.Message, c.Delta} {
				for _, x := range []json.RawMessage{m.Content, m.Refusal, m.ToolCalls} {
					var v any
					json.Unmarshal(x, &v)
					if s, ok := v.(string); ok {
						out.WriteString(s)
					} else if v != nil {
						b, _ := json.Marshal(v)
						out.Write(b)
					}
				}
			}
		}
	}
	if t := bytes.TrimSpace(answer); len(t) > 0 && t[0] == '{' {
		one(t)
		return out.String()
	}
	for _, l := range bytes.Split(answer, []byte("\n")) {
		if d, ok := bytes.CutPrefix(bytes.TrimSpace(l), []byte("data:")); ok {
			one(d)
		}
	}
	return out.String()
}

func FuzzReceiptedAnswer(f *testing.F) {
	for s := range uint8(4) {
		for op := range uint8(6) {
			f.Add(s, op, uint32(op)*131+uint32(s), uint32(9), []byte(`"content":"x",`))
		}
	}
	f.Add(uint8(0), uint8(1), uint32(1), uint32(0), []byte(`"Choices":[{"message":{"content":"x"}}],`))
	f.Add(uint8(1), uint8(1), uint32(0), uint32(0), []byte("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"))
	f.Fuzz(func(t *testing.T, which, op uint8, at_, n uint32, with []byte) {
		_, _, _, answers := fuzzSamples(t)
		a := answers[int(which)%len(answers)]
		b := spliced(a.answer, op, at_, n, with)
		defer inTime()()
		if r := a.check(b); r.OK() {
			if slices.ContainsFunc(r.Checks, func(c Check) bool { return strings.Contains(c.What, "the words themselves are NOT covered") }) {
				return // (a receipt of a release up to v0.8.6, and the verdict says so)
			}
			if was, is := words(a.answer), words(b); was != is && is != "" {
				t.Errorf("%s: accepted, and it says %q, not %q", a.name, is, was)
			}
		}
	})
}

// FuzzPlatformParts: what the parts of a proof are, taken alone.
func FuzzPlatformParts(f *testing.F) {
	files, _ := filepath.Glob("testdata/*-evidence.json")
	for _, p := range files {
		ev := new(attest.Evidence)
		if json.Unmarshal(must(os.ReadFile(p)), ev) == nil && ev.Platform != nil {
			for _, b := range [][]byte{ev.Platform.Document, ev.Platform.HCLReport, ev.EventLog, ev.Platform.TDQuote} {
				if len(b) > 0 && len(b) < 60000 {
					f.Add(b)
				}
			}
		}
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		defer inTime()()
		if s, _, err := attest.ParseNitroDocument(b); err == nil {
			s.Algorithm()
			s.Signed()
		}
		attest.ParseHCLReport(b)
		for _, alg := range []uint16{algSHA256, algSHA384} {
			attest.ParseEventLogOf(b, alg)
		}
		ParseImageExpect(b)
		ReadDecisions(b)
	})
}

func FuzzTDXCollateral(f *testing.F) {
	f.Add(must(os.ReadFile("testdata/gcp-tdx-collateral.json")))
	f.Add(must(os.ReadFile("testdata/azure-tdx-collateral.json")))
	f.Fuzz(func(t *testing.T, b []byte) {
		c := new(TDXCollateral)
		if json.Unmarshal(b, c) != nil {
			return
		}
		ev, nonce := load(t, "gcp-tdx")
		defer inTime()()
		exp := Expect{Nonce: nonce, Now: c.Fetched}
		exp.TDXMeasurements, exp.TDXCollateral = []string{gcpMRTD}, c
		Verify(ev, exp)
	})
}
