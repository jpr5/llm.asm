//go:build gpu

package main

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// What only the CPU engines have stops a GPU container's server before it reads the model.
func TestGPUServerRefuses(t *testing.T) {
	for name, want := range map[string]error{"TIE_KEV_HEAD": errNoKev, "TIE_DRAFT_MODEL_PATH": errNoDraft} {
		t.Run(name, func(t *testing.T) {
			t.Setenv(name, "")
			if _, _, err := parseConfig(nil, io.Discard); err != nil {
				t.Errorf("empty: %v", err)
			}
			t.Setenv(name, "/model/x")
			if _, _, err := parseConfig(nil, io.Discard); !errors.Is(err, want) || !strings.Contains(err.Error(), name) {
				t.Errorf("got %v", err)
			}
		})
	}
}

// /v1/systemone answers as on every server without a Kev model.
func TestGPUServerHasNoKev(t *testing.T) {
	s, _ := newTestServer(t, newFake("Hi"), nil)
	r := httptest.NewRequest(http.MethodPost, "/v1/systemone", strings.NewReader(`{"state":"a"}`))
	r.Header.Set("x-typesafe-request-id", "mine")
	w := httptest.NewRecorder()
	s.Handler().ServeHTTP(w, r)
	if w.Code != http.StatusNotFound || !strings.Contains(w.Body.String(), "no Kev head") || w.Header().Get("x-typesafe-request-id") != "mine" {
		t.Fatal(w.Code, w.Header(), w.Body.String())
	}
}
