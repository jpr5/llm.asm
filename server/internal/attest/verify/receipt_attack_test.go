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
	go func() { _, _, _, err := answerText(b.Bytes()); done <- err }()
	select {
	case err := <-done:
		if err != nil {
			t.Error(err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("no end")
	}
}

// folded and strings.EqualFold agree, letters with three forms among them.
func TestFolded(t *testing.T) {
	for _, p := range [][2]string{{"choices", "Choices"}, {"choices", "choiceſ"}, {"key", "\u212aey"}, {"σ", "ς"}, {"a", "b"}, {"choices", "choice"}, {"", ""}} {
		if (folded(p[0]) == folded(p[1])) != strings.EqualFold(p[0], p[1]) {
			t.Errorf("%q and %q", p[0], p[1])
		}
	}
	for _, raw := range []string{`{"text":1,"Text":2}`, "{\"k\":1,\"\u212a\":2}", `{"a":1,"a":2}`} {
		if _, err := members([]byte(raw)); err == nil {
			t.Errorf("taken: %s", raw)
		}
	}
}
