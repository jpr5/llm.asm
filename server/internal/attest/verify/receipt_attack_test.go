package verify

import (
	"bytes"
	"fmt"
	"strings"
	"testing"
	"time"
)

// An answer with a great many names has to be looked through in the time it takes to read it.
func TestReceiptManyNames(t *testing.T) {
	var b bytes.Buffer
	b.WriteString(`{"choices":[]`)
	for i := range 600_000 {
		fmt.Fprintf(&b, `,"%x":0`, i)
	}
	b.WriteString("}")
	done := make(chan error)
	go func() { _, _, err := readAnswer(b.Bytes()); done <- err }()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("no end")
	}
}

// Every answer that a program could show another way than it was made for is refused, or has another fingerprint.
func TestReceiptAnswerReadOneWay(t *testing.T) {
	const message = `"message":{"role":"assistant","content":"The Rhine"}`
	for _, c := range []struct{ raw, want string }{
		{`{"choices":[{"index":0,` + message + `,"logprobs":null,"finish_reason":"stop"}]}`, ""},
		{`{"choices":[{"index":0,` + message + `,"text":"The Rhone","finish_reason":"stop"}]}`, `has "text" beside the message`},
		{`{"choices":[{"index":0,` + message + `,"delta":{},"finish_reason":"stop"}]}`, `has "delta" beside the message`},
		{`{"choices":{"index":0,` + message + `,"finish_reason":"stop"}}`, "no list"},
	} {
		if a, held, err := readAnswer([]byte(c.raw)); (err == nil) != (c.want == "") || err != nil && !strings.Contains(err.Error(), c.want) || err == nil && (!held || a.text != "The Rhine") {
			t.Errorf("%s: %+v %v %v", c.raw, a, held, err)
		}
	}
	call := func(name, args string) string {
		return `{"id":"call_1","type":"function","function":{"name":"` + name + `","arguments":"` + args + `"}}`
	}
	two, err := callsFingerprint([]byte("[" + call("f", "{}") + "," + call("g", "{}") + "]"))
	if err != nil {
		t.Fatal(err)
	}
	for _, one := range []string{call("f", `{}\u0000g\u0000{}`), call(`f\u0000{}\u0000g`, "{}")} {
		if h, err := callsFingerprint([]byte("[" + one + "]")); err == nil || h == two {
			t.Errorf("%s: %s %v", one, h, err)
		}
	}
}
