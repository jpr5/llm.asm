//go:build nometrics

package main

// A server without the module that counts what it does: nothing is counted, and GET /metrics says so.

import "net/http"

type Metrics struct{}

func NewMetrics() *Metrics           { return nil }
func (*Metrics) Request(int)         {}
func (*Metrics) Generation(*Done)    {}
func (*Metrics) Decision(*Done, int) {}
func (*Metrics) SlotJoin()           {}
func (*Metrics) Step(float64)        {}
func (*Metrics) SlotWait(float64)    {}
func (*Metrics) drafts(*SpecStats)   {}
func (*Server) gauges(Engine)        {}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	s.fail(w, r, &apiError{http.StatusNotFound, "invalid_request_error", "not_found", "", "this server was built without metrics (make METRICS=1)"})
}
