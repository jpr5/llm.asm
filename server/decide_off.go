//go:build nodecide

package main

// A server without the module that answers questions about a text (-tags nodecide; make DECIDE=0): /v1/decide and /v1/systemone are
// refused, and a Kev head stops the start.

import (
	"errors"
	"net/http"
)

const decideBuilt = false

const noDecide = "this server was built without decide (make DECIDE=1)"

var errNoKev = errors.New("TIE_KEV_HEAD (-kev-head) is set, and " + noDecide)

func (s *Server) handleDecide(w http.ResponseWriter, r *http.Request) {
	s.fail(w, r, &apiError{http.StatusNotFound, "invalid_request_error", "not_supported", "", noDecide})
}

func (s *Server) handleSystemOne(w http.ResponseWriter, r *http.Request) { s.handleDecide(w, r) }

func (s *Server) busyKev(w http.ResponseWriter, r *http.Request) { s.busyAPI(w, r) }

func (s *Server) loadingKev(w http.ResponseWriter, r *http.Request) { s.loadingAPI(w, r) }
