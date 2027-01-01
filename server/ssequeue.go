package main

import (
	"errors"
	"sync"
)

// Bounds on what a streaming answer may keep in memory while its client
// reads slower than the engine writes. Past them the request is cancelled
// as if the client had gone: the engine is never made to wait on a socket.
// What all of them keep together is the answers' budget (budget.go).
const sseMaxQueued = 16 << 20 // one request

var errClientTooSlow = errors.New("client reads too slowly")

// sseQueue decouples the producer (the engine callback) from the writes to
// the client. push never blocks; a single goroutine writes queued chunks in
// order, batching what has piled up into one write and one flush.
type sseQueue struct {
	ans    *answer // whose memory the chunks are
	mu     sync.Mutex
	cond   *sync.Cond
	bufs   [][]byte
	queued int
	closed bool
	err    error // first write failure, or errClientTooSlow
	done   chan struct{}
}

func newSSEQueue(ans *answer, write func([]byte) error) *sseQueue {
	q := &sseQueue{ans: ans, done: make(chan struct{})}
	q.cond = sync.NewCond(&q.mu)
	go q.run(write)
	return q
}

func (q *sseQueue) run(write func([]byte) error) {
	defer close(q.done)
	for {
		q.mu.Lock()
		for len(q.bufs) == 0 && !q.closed && q.err == nil {
			q.cond.Wait()
		}
		if q.err != nil || len(q.bufs) == 0 {
			q.mu.Unlock()
			return
		}
		bufs, n := q.bufs, q.queued
		q.bufs, q.queued = nil, 0
		q.mu.Unlock()
		var batch []byte
		if len(bufs) == 1 {
			batch = bufs[0]
		} else {
			batch = make([]byte, 0, n)
			for _, b := range bufs {
				batch = append(batch, b...)
			}
			bufs = nil // the batch has them now
		}
		err := write(batch) // bounded by TIE_WRITE_TIMEOUT per write
		q.ans.give(n)
		if err != nil {
			q.mu.Lock()
			if q.err == nil {
				q.err = err
			}
			q.dropLocked()
			q.mu.Unlock()
			return
		}
	}
}

// dropLocked forgets what is still queued (the writer has stopped).
func (q *sseQueue) dropLocked() {
	q.ans.give(q.queued)
	q.bufs, q.queued = nil, 0
}

// push queues b. It fails once a write has failed, or when the client has
// fallen too far behind; the caller then stops the engine.
func (q *sseQueue) push(b []byte) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.err != nil {
		return q.err
	}
	if q.closed {
		return errors.New("sse queue closed")
	}
	if q.queued+len(b) > sseMaxQueued || q.ans.take(len(b)) != nil {
		q.err = errClientTooSlow
		q.dropLocked()
		q.cond.Broadcast()
		return q.err
	}
	q.bufs = append(q.bufs, b)
	q.queued += len(b)
	q.cond.Broadcast()
	return nil
}

// close waits until everything queued is written (or writing failed) and
// returns the first failure. Safe to call more than once.
func (q *sseQueue) close() error {
	q.mu.Lock()
	q.closed = true
	q.cond.Broadcast()
	q.mu.Unlock()
	<-q.done
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.err
}

// failure reports the first write failure (or errClientTooSlow), if any.
func (q *sseQueue) failure() error {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.err
}
