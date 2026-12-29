package main

import (
	"strings"
	"testing"
	"time"
)

// slowScraper is a client that takes its time for /metrics.
type slowScraper struct {
	strings.Builder
	started, goOn chan struct{}
}

func (s *slowScraper) Write(b []byte) (int, error) {
	if s.started != nil {
		close(s.started)
		<-s.goOn
		s.started = nil
	}
	return s.Builder.Write(b)
}

// Whoever reads /metrics slowly holds up no request: they all count something there.
func TestMetricsSlowReaderHoldsNobody(t *testing.T) {
	m := NewMetrics()
	zero := func() int { return 0 }
	m.InFlight, m.QueueDepth = zero, zero
	m.EngineUp, m.Restarts = func() bool { return true }, func() uint64 { return 0 }
	c := &slowScraper{started: make(chan struct{}), goOn: make(chan struct{})}
	started, read := c.started, make(chan struct{})
	go func() { m.Write(c); close(read) }()
	<-started
	counted := make(chan struct{})
	go func() {
		m.Request(200)
		m.Step(0.01)
		m.Generation(&Done{Stop: stopEOS, NGen: 2, DecodeNS: 1})
		close(counted)
	}()
	select {
	case <-counted:
	case <-time.After(5 * time.Second):
		t.Error("requests wait for a client that reads /metrics slowly")
	}
	close(c.goOn)
	<-read
	if !strings.Contains(c.String(), "asmllm_slot_wait_seconds_count 0\n") {
		t.Errorf("not the whole text: %q", c.String())
	}
}
