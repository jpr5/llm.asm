//go:build nometrics

package main

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func init() { leftOut = true }

// Write: for the tests that look at the numbers; they don't run without the module
func (*Metrics) Write(io.Writer) {}

// A server without the module answers requests as ever, and /metrics with a 404 that says why.
func TestNoMetrics(t *testing.T) {
	s, ts := newTestServer(t, newFake("x"), nil)
	if r, _ := post(t, ts, `{"messages":[{"role":"user","content":"a"}]}`); r.StatusCode != http.StatusOK {
		t.Errorf("a request: %d", r.StatusCode)
	}
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, httptest.NewRequest("GET", "/metrics", nil))
	if w.Code != http.StatusNotFound || !strings.Contains(w.Body.String(), "built without metrics") {
		t.Errorf("/metrics: %d %s", w.Code, w.Body)
	}
}
