//go:build linux && amd64

package main

import (
	"fmt"
	"strings"
	"time"

	"llm-asm/server/internal/gpucc/worker"
)

// timed is the card with a clock on each call of the engine's.
type timed struct {
	g worker.GPU
	n [8]int
	t [8]time.Duration
}

var callNames = [8]string{"alloc", "send", "fetch", "copy", "submit", "wait", "arm", "turn"}

func (t *timed) since(i int, at time.Time) { t.n[i]++; t.t[i] += time.Since(at) }

func (t *timed) String() string {
	var s []string
	for i, n := range t.n {
		if n > 0 {
			s = append(s, fmt.Sprintf("%s %d in %v", callNames[i], n, t.t[i].Round(time.Microsecond)))
		}
	}
	return strings.Join(s, ", ")
}

func (t *timed) Alloc(n uint64) (uint64, error) { defer t.since(0, time.Now()); return t.g.Alloc(n) }
func (t *timed) Send(va uint64, b []byte) error { defer t.since(1, time.Now()); return t.g.Send(va, b) }
func (t *timed) Fetch(b []byte, va uint64) error {
	defer t.since(2, time.Now())
	return t.g.Fetch(b, va)
}
func (t *timed) Copy(dst, src, n uint64) error {
	defer t.since(3, time.Now())
	return t.g.Copy(dst, src, n)
}
func (t *timed) Submit(va uint64, dwords int) error {
	defer t.since(4, time.Now())
	return t.g.Submit(va, dwords)
}
func (t *timed) Wait(va, v uint64, back []worker.Back) error {
	defer t.since(5, time.Now())
	return t.g.Wait(va, v, back)
}
func (t *timed) Arm(pb []byte, state uint64, n int, done uint64) error {
	defer t.since(6, time.Now())
	return t.g.Arm(pb, state, n, done)
}
func (t *timed) Turn(b []byte) (bool, error) { defer t.since(7, time.Now()); return t.g.Turn(b) }
