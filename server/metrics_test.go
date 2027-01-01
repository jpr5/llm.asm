//go:build !nometrics

package main

import (
	"bytes"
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

func TestMetricsModelCheck(t *testing.T) {
	m := NewMetrics()
	m.ModelCheck = "verified"
	m.InFlight = func() int { return 0 }
	m.QueueDepth = func() int { return 0 }
	m.EngineUp = func() bool { return true }
	m.Restarts = func() uint64 { return 0 }
	var b bytes.Buffer
	m.Write(&b)
	if !strings.Contains(b.String(), `asmllm_model_check{state="verified"} 1`) {
		t.Fatalf("metrics:\n%s", b.String())
	}
}

func TestPromptModeMetric(t *testing.T) {
	m := NewMetrics()
	m.InFlight, m.QueueDepth = func() int { return 0 }, func() int { return 0 }
	m.EngineUp, m.Restarts = func() bool { return true }, func() uint64 { return 0 }
	var b strings.Builder
	m.Write(&b)
	if strings.Contains(b.String(), "asmllm_prompt_mode") {
		t.Fatal("prompt mode shown without one")
	}
	m.PromptMode = "fast-prompt"
	b.Reset()
	m.Write(&b)
	if !strings.Contains(b.String(), "asmllm_prompt_mode{mode=\"fast-prompt\"} 1\n") {
		t.Fatalf("no prompt mode line:\n%s", b.String())
	}
	if strings.Contains(b.String(), "asmllm_exact_arithmetic") {
		t.Fatal("an exact arithmetic version outside exact mode")
	}
	m.PromptMode = "exact"
	b.Reset()
	m.Write(&b)
	if !strings.Contains(b.String(), "asmllm_exact_arithmetic{version=\""+arithmeticVersion()+"\"} 1\n") {
		t.Fatalf("no exact arithmetic line:\n%s", b.String())
	}
}
