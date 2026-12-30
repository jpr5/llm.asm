package verify

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
	"testing"

	"llm-asm/server/internal/attest"
)

// What a program could read another way than the server wrote it is refused or has another fingerprint; the time and
// the blanks make no difference.
func TestReadDecisions(t *testing.T) {
	const one = `{"choice":"yes","id":"q1","index":0,"logprobs":{"no":-2,"yes":-1},"ms":6.5,"option_mass":0.5,"probabilities":{"no":0.25,"yes":0.75},"tokens":{"no":1,"yes":1}}`
	const answer = `{"created":1,"decisions":[` + one + `],"id":"decide-0","receipt":{"spec":"replay-receipt/0"}}`
	h := sha256.Sum256([]byte("[" + strings.Replace(one, `"ms":6.5,`, "", 1) + "]"))
	want := Decisions{1, hex.EncodeToString(h[:])}
	for _, c := range []struct{ what, old, new, err string }{
		{"as it came", "", "", ""},
		{"another time", "6.5", "1e3", ""},
		{"blanks", `,"ms"`, " ,\n \"ms\" ", ""},
		{"the time first", `{"choice"`, `{"ms":1,"choice"`, `"ms" is there twice`},
		{"a text for the time", "6.5", `"no, no"`, "no number"},
		{"another choice", `"choice":"yes"`, `"choice":"no"`, "changed"},
		{"a second choice", `"choice":"yes"`, `"choice":"yes","Choice":"no"`, "twice"},
		{"a member more", `"id":"q1"`, `"id":"q1","why":"because"`, "changed"},
		{"another number", "-2", "-2.0", "changed"},
		{"two probabilities", `"no":0.25`, `"no":0.25,"no":0.5`, "changed"},
		{"another name", `"decisions"`, `"Decisions"`, "not under decisions"},
		{"twice", `"created":1`, `"decisions":[]`, "twice"},
		{"a chat's answer beside it", `"created":1`, `"choices":[]`, "does not cover"},
		{"no list", `[` + one + `]`, one, "no list"},
		{"none", one, "", "changed"},
	} {
		raw := strings.Replace(answer, c.old, c.new, 1)
		d, err := ReadDecisions([]byte(raw))
		switch {
		case c.err == "" || c.err == "changed":
			if err != nil || d == nil || (*d == want) != (c.err == "") {
				t.Errorf("%s: %+v %v", c.what, d, err)
			}
		case err == nil || !strings.Contains(err.Error(), c.err):
			t.Errorf("%s: %+v %v, want %q", c.what, d, err, c.err)
		}
	}
	for _, none := range []string{`{"spec":"replay-receipt/0","decisions":1}`, `{"receipt":{}}`} {
		if d, err := ReadDecisions([]byte(none)); d != nil || err != nil {
			t.Errorf("%s: %+v %v", none, d, err)
		}
	}
	// through checkFacts, as tie verify --receipt calls it
	for _, c := range []struct{ route, answer, fail string }{
		{"/v1/decide", answer, ""},
		{"/v1/decide", strings.Replace(answer, `"choice":"yes"`, `"choice":"no"`, 1), "the answer's decisions"},
		{"/v1/rerank", answer, "doesn't know"},
		{"/v1/decide", `{"choices":[{"index":0,"message":{"role":"assistant","content":"no"},"finish_reason":"stop"}],"receipt":{}}`, "the answer's decisions"},
		{"", answer, "the answer's text"},
	} {
		signed := `{"model":{"sha256":"m"},"route":"` + c.route + `","output":{"text_sha256":"t","decisions":1,"decisions_sha256":"` + want.SHA256 + `"}}`
		r := &Result{}
		checkFacts(r, []byte(c.answer), []byte(signed), nil, &attest.Evidence{Events: []attest.Event{{Name: "model", SHA256: "m"}}}, Expect{})
		if c.fail == "" && !r.OK() {
			t.Errorf("failed: %q", failedChecks(r))
		} else if c.fail != "" {
			onlyFail(t, r, c.fail)
		}
	}
}
