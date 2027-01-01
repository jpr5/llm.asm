//go:build !nodecide

package main

// The part of POST /v1/systemone that every server with decide has: without a Kev model it answers 404.
// systemone.go has the rest. A GPU container's server is built without it (-tags gpu): the
// GPU engines read GGUF files, and a Kev model is an .asmbin with its head beside it.

import (
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
)

// errNoKev: a setting of the CPU engines, given to a GPU container's server.
var errNoKev = errors.New("TIE_KEV_HEAD (-kev-head) is for the CPU images: a GPU container runs no Kev model")

// systemOneRequest is what parseSystemOne reads: it takes the request apart itself, in its order.
type systemOneRequest struct {
	State     json.RawMessage `json:"state"`
	Model     string          `json:"model"`
	Questions json.RawMessage `json:"questions"`
	Logits    bool            `json:"logits"`
}

func (s *Server) kevFail(w http.ResponseWriter, r *http.Request, status int, code, detail string) {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		info.errCode = code
	}
	s.metrics.Request(status)
	if status == http.StatusServiceUnavailable || status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", s.retryAfter(r))
	}
	writeJSON(w, status, map[string]any{"detail": detail})
}

func (s *Server) handleSystemOne(w http.ResponseWriter, r *http.Request) {
	rid := r.Header.Get("x-typesafe-request-id")
	if rid == "" || len(rid) > 128 || strings.ContainsAny(rid, "\r\n") {
		var b [16]byte
		_, _ = rand.Read(b[:])
		rid = hex.EncodeToString(b[:])
	}
	w.Header().Set("x-typesafe-request-id", rid)
	if s.kev == nil {
		s.kevFail(w, r, http.StatusNotFound, "no_kev_head", "this server has no Kev head loaded (start it with -kev-head)")
		return
	}
	s.answerSystemOne(w, r)
}

func (s *Server) loadingKev(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.kevFail(w, r, http.StatusServiceUnavailable, "engine_unavailable", "the engine is not ready")
}

func (s *Server) busyKev(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.kevFail(w, r, http.StatusServiceUnavailable, "server_busy", "too many requests being read; retry later")
}
