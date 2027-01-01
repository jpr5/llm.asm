package main

// A request's time. Waiting in line and working are counted apart, so that a long line doesn't eat
// the time of the answer (TIE_QUEUE_TIMEOUT, then TIE_REQUEST_TIMEOUT). With QueueTimeout 0 they are counted
// together: TIE_REQUEST_TIMEOUT as the operator set it.

import (
	"context"
	"sync"
	"time"
)

// clock is a context whose deadline moves when its request gets the engine (working). Its error is
// context.DeadlineExceeded when its time is over, also when it was ended for somebody else (Queue.yield).
type clock struct {
	context.Context // the request's: its values, and its end
	mu              sync.Mutex
	done            chan struct{}
	err             error
	timer           *time.Timer
	work            time.Duration // from working on; 0: the time runs on
	first           time.Duration // what the wait may take
}

// requestTime is the context for a request that is about to wait in line; the caller calls stop.
func (s *Server) requestTime(ctx context.Context) (c *clock, stop func()) {
	first, work := s.cfg.QueueTimeout, s.cfg.RequestTimeout
	if first <= 0 {
		first, work = s.cfg.RequestTimeout, 0
	}
	c = &clock{Context: ctx, done: make(chan struct{}), work: work, first: first}
	c.timer = time.AfterFunc(first, c.over)
	unhook := context.AfterFunc(ctx, func() { c.end(ctx.Err()) })
	return c, func() {
		unhook()
		c.timer.Stop()
		c.end(context.Canceled)
	}
}

// working: the request has the engine.
func (c *clock) working() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err == nil && c.work > 0 {
		c.timer.Reset(c.work)
	}
}

func (c *clock) over() { c.end(context.DeadlineExceeded) }

func (c *clock) end(err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.err == nil {
		c.err = err
		close(c.done)
	}
}

func (c *clock) Done() <-chan struct{} { return c.done }

func (c *clock) Err() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.err
}

// Deadline: none that a caller could count on.
func (c *clock) Deadline() (time.Time, bool) { return time.Time{}, false }
