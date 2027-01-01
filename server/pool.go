package main

// Pool: several engine workers (or slots of one, SlotView) behind one
// Engine. Each request goes to an idle worker that is ready, on the engine
// with the fewest busy slots; the Queue in front admits at most as many
// requests as there are ready workers, so a request finds one unless a
// worker went down just then: then it waits for one to be given back.

import (
	"context"
	"encoding/binary"
	"sync"
	"time"
)

type poolWorker interface {
	Engine
	Restarts() uint64
}

type Pool struct {
	ws    []poolWorker
	owner []any // the engine each worker runs on (slots of one engine share it)
	mu    sync.Mutex
	busy  []bool
	keeps []*[32]byte // whose prompt each slot read last; nil: nobody's
	marks [][]uint64  // and what it was (promptMarks)
	used  []uint64    // when that was, in requests
	count uint64
	wake  chan struct{} // closed (and replaced) when a worker is given back
}

func NewPool(ws []poolWorker) *Pool {
	p := &Pool{ws: ws, owner: make([]any, len(ws)), busy: make([]bool, len(ws)),
		keeps: make([]*[32]byte, len(ws)), marks: make([][]uint64, len(ws)), used: make([]uint64, len(ws)), wake: make(chan struct{})}
	for i, w := range ws {
		p.owner[i] = w
		if o, ok := w.(interface{ Owner() any }); ok {
			p.owner[i] = o.Owner()
		}
	}
	return p
}

// Slots is the number of requests the pool runs at once when every worker
// is up with all its slots.
func (p *Pool) Slots() int { return len(p.ws) }

// Capacity is the number of requests the pool can run now: the workers (or
// slots) that are ready. An engine that reports fewer slots than configured
// counts only those. With none ready it is Slots, so that requests are
// admitted and fail at once instead of waiting for an engine to come back.
func (p *Pool) Capacity() int {
	if n := p.Up(); n > 0 {
		return n
	}
	return len(p.ws)
}

// SlotsBusy is the number of requests running in the engines: what each
// engine reports, or for workers that report nothing, the ones taken.
func (p *Pool) SlotsBusy() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	n := 0
	seen := map[any]bool{}
	for i, o := range p.owner {
		if b, ok := o.(interface{ SlotsBusy() int }); ok {
			if !seen[o] {
				seen[o] = true
				n += b.SlotsBusy()
			}
		} else if p.busy[i] {
			n++
		}
	}
	return n
}

// UseMetrics passes m to the workers that record slot metrics.
func (p *Pool) UseMetrics(m *Metrics) {
	for _, w := range p.ws {
		if u, ok := w.(interface{ UseMetrics(*Metrics) }); ok {
			u.UseMetrics(m)
		}
	}
}

// OnChange registers f to be called whenever a worker's readiness changes.
func (p *Pool) OnChange(f func()) {
	for _, w := range p.ws {
		if n, ok := w.(interface{ OnChange(func()) }); ok {
			n.OnChange(f)
		}
	}
}

// markStep: a prompt's marks are this many bytes of it apart.
const markStep = 64

// promptMarks says where two prompts part, without their text: a hash of all that comes before
// each markStep bytes of the segments. Only the choice of a slot goes by it: what an engine
// uses again it compares itself. (The hash is FNV-1a, 64 bits.)
func promptMarks(segs []Segment) []uint64 {
	h := uint64(14695981039346656037)
	var marks []uint64
	n := 0
	add := func(b []byte) {
		for len(b) > 0 {
			k := min(len(b), markStep-n)
			for _, c := range b[:k] {
				h = (h ^ uint64(c)) * 1099511628211
			}
			b = b[k:]
			if n += k; n == markStep {
				marks, n = append(marks, h), 0
			}
		}
	}
	for _, s := range segs {
		if s.Kind != segTokens {
			add(s.Text)
			continue
		}
		var ids []byte
		for _, id := range s.Tokens {
			ids = binary.LittleEndian.AppendUint32(ids, id)
		}
		add(ids)
	}
	return marks
}

// markTail: a chat's next prompt repeats the last one but for its very end, where the template
// had the answer begin.
const markTail = 2

// goesOn is how much of slot k's prompt the owner's new one repeats, in marks and one, or 0: it is
// somebody else's, or the new one doesn't go on from it. Two chats that begin with the same
// instructions don't: the slot is worth more to the chat it has, as long as there is another one.
func (p *Pool) goesOn(k int, owner *[32]byte, marks []uint64) int {
	if owner == nil || p.keeps[k] == nil || *p.keeps[k] != *owner {
		return 0
	}
	had, n := p.marks[k], 0
	for n < min(len(had), len(marks)) && had[n] == marks[n] {
		n++
	}
	if len(had)-n > markTail || n == 0 && len(marks) > 0 {
		return 0
	}
	return 1 + n
}

// take marks an idle, ready worker busy and returns its index: the one whose
// last prompt the owner's new one goes on from (keep.go), if there is an owner and it is idle; else one on the
// engine with the fewest busy slots, so that requests spread over the
// engines before they share one, and there the one that nobody has used for the longest
// time, whose prompt is the least missed. While every ready worker is busy it waits
// (until ctx ends); with none ready it fails.
func (p *Pool) take(ctx context.Context, owner *[32]byte, segs []Segment) (int, error) {
	var marks []uint64
	if owner != nil {
		marks = promptMarks(withoutOutline(segs)) // (the next message's prompt goes on where this one ends)
	}
	load := map[any]int{}
	for {
		p.mu.Lock()
		clear(load)
		for i, b := range p.busy {
			if b {
				load[p.owner[i]]++
			}
		}
		up, best := false, -1
		for i, w := range p.ws {
			if w.Ready() {
				up = true
				if !p.busy[i] && (best < 0 || p.better(i, best, owner, marks, load)) {
					best = i
				}
			}
		}
		if best >= 0 {
			p.busy[best] = true
			p.count++
			p.keeps[best], p.marks[best], p.used[best] = owner, marks, p.count
			p.mu.Unlock()
			return best, nil
		}
		wake := p.wake
		p.mu.Unlock()
		if !up {
			return -1, errEngineUnavailable
		}
		select {
		case <-wake:
		case <-ctx.Done():
			return -1, ctx.Err()
		case <-time.After(100 * time.Millisecond): // readiness can change without a give
		}
	}
}

// better: slot i suits the owner's request better than slot j; p.mu held.
func (p *Pool) better(i, j int, owner *[32]byte, marks []uint64, load map[any]int) bool {
	if a, b := p.goesOn(i, owner, marks), p.goesOn(j, owner, marks); a != b {
		return a > b
	}
	if a, b := load[p.owner[i]], load[p.owner[j]]; a != b {
		return a < b
	}
	if (p.keeps[i] == nil) != (p.keeps[j] == nil) {
		return p.keeps[i] == nil
	}
	return p.keeps[i] != nil && p.used[i] < p.used[j]
}

func (p *Pool) give(i int) {
	p.mu.Lock()
	p.busy[i] = false
	close(p.wake)
	p.wake = make(chan struct{})
	p.mu.Unlock()
}

func (p *Pool) Generate(ctx context.Context, req *GenRequest, onToken func(uint32, []byte) error) (*Done, error) {
	owner := req.Owner
	if p.Info().Features&readyKeepsPrompt == 0 { // nothing is kept: no slot is better for it than another
		owner = nil
	}
	i, err := p.take(ctx, owner, req.Segments)
	if err != nil {
		return nil, err
	}
	defer p.give(i)
	return p.ws[i].Generate(ctx, req, onToken)
}

func (p *Pool) Score(ctx context.Context, req *ScoreRequest) ([]Scored, *Done, error) {
	i, err := p.take(ctx, nil, nil)
	if err != nil {
		return nil, nil, err
	}
	defer p.give(i)
	return p.ws[i].Score(ctx, req)
}

func (p *Pool) Point(ctx context.Context, req *PointRequest) ([]Hidden, *Done, error) {
	i, err := p.take(ctx, nil, nil)
	if err != nil {
		return nil, nil, err
	}
	defer p.give(i)
	return p.ws[i].Point(ctx, req)
}

// Ready: at least one worker can take a request.
func (p *Pool) Ready() bool { return p.Up() > 0 }

// Up is the number of workers that are running and have loaded the model.
func (p *Pool) Up() int {
	n := 0
	for _, w := range p.ws {
		if w.Ready() {
			n++
		}
	}
	return n
}

// Info of a ready worker (all load the same model with the same settings).
func (p *Pool) Info() ReadyInfo {
	for _, w := range p.ws {
		if w.Ready() {
			return w.Info()
		}
	}
	for _, w := range p.ws { // all down: of one that has been ready
		if i := w.Info(); i.Vocab != 0 {
			return i
		}
	}
	return p.ws[0].Info()
}

func (p *Pool) Restarts() uint64 {
	var n uint64
	for _, w := range p.ws {
		n += w.Restarts()
	}
	return n
}
