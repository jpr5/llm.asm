//go:build noreceipts

package main

import (
	"fmt"
	"net/http"
	"strings"
	"testing"
)

func init() { leftOut = true }

// A server without the module refuses a request that asks for a receipt, and says why; the same request without that is answered.
func TestNoReceipts(t *testing.T) {
	_, ts := newTestServer(t, newFake("x"), nil)
	for body, want := range map[string]int{`{"messages":[{"role":"user","content":"a"}]}`: http.StatusOK, `{"messages":[{"role":"user","content":"a"}],"receipt":false}`: http.StatusOK,
		`{"messages":[{"role":"user","content":"a"}],"receipt":true}`: http.StatusBadRequest} {
		r, answer := post(t, ts, body)
		if r.StatusCode != want || want != http.StatusOK && !strings.Contains(fmt.Sprint(answer["error"]), "built without receipts") {
			t.Errorf("%s: %d %v", body, r.StatusCode, answer)
		}
	}
}
