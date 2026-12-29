package main

import (
	"strings"
	"testing"
	"time"
)

// ends fails the test when f takes minutes: the file or the server that it reads can be anybody's.
func ends(t *testing.T, what string, f func()) {
	t.Helper()
	done := make(chan bool)
	go func() { f(); close(done) }()
	select {
	case <-done:
	case <-time.After(20 * time.Second):
		t.Fatalf("%s: no end", what)
	}
}

// An answer that was changed isn't the one that the receipt is for, however the change is dressed up.
func TestReplayChangedAnswer(t *testing.T) {
	const request = `{"messages":[],"receipt":true}`
	const calls = `"tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{}"}}]`
	s, dir := newReplayServer(t), t.TempDir()
	req, receipt := write(t, dir, "request.json", request), receiptFor(request)
	one := func(message, more string) string {
		return `{"index":0,"message":{"role":"assistant",` + message + `},"logprobs":null,"finish_reason":"length"` + more + `}`
	}
	answer := func(choices string) string { return `{"choices":[` + choices + `],"receipt":` + receipt + `}` }
	const rhine, rhone = `"content":"The Rhine"`, `"content":"The Rhone"`
	s.answer = answer(one(rhine, ""))
	for _, c := range []struct{ what, file, want string }{
		{"as it came", s.answer, "and the same text\n"},
		{"a nameless field", answer(one(rhine+`,"":"x"`, "")), `NO MATCH: message."": `},
		{"the text, and a field called text", answer(one(rhone+`,"text":"The Rhine"`, "")), "NO MATCH: text: "},
		{"the same, and a nameless one", answer(one(rhone+`,"text":"The Rhine","":"x"`, "")), "NO MATCH: text: "},
		{"calls, and a nameless field", answer(one(rhine+`,"":"x",`+calls, "")), "NO MATCH: "},
		{"calls", answer(one(rhine+`,`+calls, "")), "NO MATCH: tool_calls: "},
		{"a field called text", answer(one(rhine+`,"text":"The Rhone"`, "")), `NO MATCH: message."text": `},
		{"a field with the end's name", answer(one(rhine+`,"finish_reason":"length"`, "")), "NO MATCH: finish_reason: "},
		{"a text beside the message", answer(one(rhine, `,"text":"The Rhone"`)), "NO MATCH: choices[0].text: "},
		{"a second message, in capitals", answer(one(rhine, `,"Message":{"content":"The Rhone"}`)), "NO MATCH: choices[0].Message: "},
		{"dressed as a chunk", answer(one(rhone, `,"delta":{}`)), "NO MATCH: text: "},
		{"a chunk before it", answer(`{"delta":{"content":"The Rhone"}},` + one(rhine, "")), "NO MATCH: "},
		{"a chunk behind it", answer(one(rhine, "") + `,{"delta":{"content":"The Rhone"}}`), "NO MATCH: choices[1]: "},
		{"no object", answer(`"The Rhone"`), "NO MATCH: choices[0]: "},
		{"no object before it", answer(`"The Rhone",` + one(rhine, "")), "NO MATCH: choices[0]: "},
		{"no list", `{"choices":` + one(rhone, "") + `,"receipt":` + receipt + `}`, "NO MATCH: text: "},
		{"no message", answer(`{"text":"The Rhone","finish_reason":"length"}`), "NO MATCH: message: "},
	} {
		code, out := replayed(t, "", write(t, dir, "answer.json", c.file), req, "--url", s.URL)
		if code != 0 == (c.what == "as it came") || !strings.Contains(out, c.want) {
			t.Errorf("%s: exit %d, want %q:\n%s", c.what, code, c.want, out)
		}
	}
	// the answer's fields among the receipt's
	spread := strings.TrimSuffix(receipt, "}") + `,"Choices":[` + one(rhone, "") + `]}`
	if code, out := replayed(t, "", write(t, dir, "answer.json", spread), req, "--url", s.URL); code != 2 || !strings.Contains(out, `the answer is under "Choices"`) {
		t.Errorf("under another name: exit %d\n%s", code, out)
	}
	// what isn't asked for again is said
	probs := strings.Replace(s.answer, `"logprobs":null`, `"logprobs":{"content":[]}`, 1)
	if code, out := replayed(t, "", write(t, dir, "answer.json", probs), req, "--url", s.URL); code != 0 || !strings.Contains(out, "note: the log-probabilities in ") {
		t.Errorf("log-probabilities: exit %d\n%s", code, out)
	}
}

// A receipt, or a server's answer, with a number of millions of digits.
func TestReplayLongNumber(t *testing.T) {
	digits := strings.Repeat("7", 16<<20)
	read := func(s string) any {
		v, err := readJSON([]byte(s))
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
	ends(t, "a long number", func() {
		if a, b := read(digits), read(digits); !equal(a, b) || equal(a, read(digits+"7")) || equal(a, read("7")) || equal(read("7"), a) || equal(a, "7") || equal(a, read("7.0")) {
			t.Error("compared wrongly")
		}
	})
}
