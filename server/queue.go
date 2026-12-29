package main

import (
	"container/list"
	"context"
	"errors"
	"slices"
	"sync"
	"time"
)

var (
	errQueueFull = errors.New("queue full")
	// errOverShare: others wait, and this client has more in work than they do.
	errOverShare = errors.New("over this client's share of the queue")
	// errTooLong: the wait would end with a timeout, as far as can be told.
	errTooLong = errors.New("the wait would be too long")
)

// Queue admits up to slots requests to the engines at a time (one per
// worker or slot) and keeps at most max waiting requests.
// With a capacity function the number admitted follows it: the slots the
// running engines report, which can be fewer than configured.
//
// Clients take turns (who: client.go). The next request to run is of the client with the
// fewest running; among those, of the one whose turn it is; and a client's own run in the
// order they came. When the queue is full, a client that has fewer requests in work than
// another takes the place of that one's newest waiting request. One client alone, or all
// behind one address, sees a plain queue: first come, first served, and full is full.
type Queue struct {
	mu       sync.Mutex
	busy     int
	slots    int
	capacity func() int // nil: slots
	max      int
	waiters  list.List // of *waiter, oldest first
	clients  map[string]*share
	turn     uint64 // of the request that ran last

	runs  []*running
	each  float64 // seconds that a request has the engine: the recent ones count more
	timed int     // how many have been timed

	signAfter, signEvery, yieldAfter time.Duration // line.go's
}

// running is a request that has the engine.
type running struct {
	who     string
	since   time.Time
	stop    func() // ends it as when its time is over; nil: it can't be ended
	stopped bool
}

// share is what one client has in the queue.
type share struct {
	running, waiting int
	turn             uint64 // of its next request: a client that comes back doesn't pass those that waited
}

type waiter struct {
	ch  chan struct{} // closed when it runs, or has to go
	who string
	err error // why it has to go
	out bool  // no longer in the queue
}

func NewQueue(max int) *Queue { return NewQueueSlots(max, 1) }

// NewQueueSlots: a queue in front of slots workers.
func NewQueueSlots(waiting, slots int) *Queue {
	return &Queue{max: waiting, slots: max(1, slots), clients: map[string]*share{}, signAfter: signAfter, signEvery: signEvery, yieldAfter: yieldAfter}
}

// limit is the number of requests that may run; q.mu held.
func (q *Queue) limit() int {
	if q.capacity != nil {
		return max(1, q.capacity())
	}
	return q.slots
}

// Acquire is AcquireFor for a client without a name.
func (q *Queue) Acquire(ctx context.Context) (func(), error) { return q.AcquireFor(ctx, "") }

// AcquireFor blocks until the caller owns the engine, the queue is full (errQueueFull,
// immediately), another client needs the place more (errOverShare, at once or while it
// waits) or ctx ends (ctx.Err()). On success the caller must call the returned release
// exactly once.
func (q *Queue) AcquireFor(ctx context.Context, who string) (func(), error) {
	return q.AcquireSign(ctx, who, nil)
}

// AcquireSign is AcquireFor that calls sign while the request waits, after signAfter and then
// every signEvery; its error ends the waiting.
func (q *Queue) AcquireSign(ctx context.Context, who string, sign func() error) (func(), error) {
	q.mu.Lock()
	if q.busy < q.limit() && q.waiters.Len() == 0 {
		q.run(q.share(who))
		q.mu.Unlock()
		return q.start(ctx, who), nil
	}
	if q.waiters.Len() >= q.max && !q.makeRoom(who) {
		err := errQueueFull
		if q.most(who) {
			err = errOverShare
		}
		q.mu.Unlock()
		return nil, err
	}
	if c, ok := ctx.(*clock); ok && q.timed >= timedLeast && q.expected(who) > time.Duration(tooLong*float64(c.first)) {
		q.mu.Unlock()
		return nil, errTooLong
	}
	w := &waiter{ch: make(chan struct{}), who: who}
	e := q.waiters.PushBack(w)
	q.share(who).waiting++
	q.mu.Unlock()
	var signs *time.Timer
	var tick <-chan time.Time
	if sign != nil {
		signs = time.NewTimer(q.signAfter)
		defer signs.Stop()
		tick = signs.C
	}
	turn := time.NewTimer(q.yieldNext())
	defer turn.Stop()
	var gone error // sign's
	for gone == nil {
		select {
		case <-w.ch:
			if w.err != nil {
				return nil, w.err
			}
			return q.start(ctx, who), nil
		case <-tick:
			gone = sign()
			signs.Reset(q.signEvery)
		case <-turn.C:
			q.yield(who)
			turn.Reset(q.yieldNext())
		case <-ctx.Done():
			gone = ctx.Err()
		}
	}
	q.mu.Lock()
	if w.out && w.err == nil { // handed over just as it left: pass it on
		q.mu.Unlock()
		q.release(who)
	} else {
		if !w.out {
			q.leave(e)
			q.forget()
		}
		q.mu.Unlock()
	}
	return nil, gone
}

// share is the client's, made when it has none; q.mu held.
func (q *Queue) share(who string) *share {
	s := q.clients[who]
	if s == nil {
		s = &share{}
		q.clients[who] = s
	}
	if s.running+s.waiting == 0 {
		s.turn = max(s.turn, q.turn)
	}
	return s
}

// run counts one more running request of the client; q.mu held.
func (q *Queue) run(s *share) {
	q.busy++
	s.running++
	q.turn = max(q.turn, s.turn)
	s.turn++
	q.forget()
}

// forget drops clients that have nothing here and whose turn has come round; q.mu held. When
// nobody waits, no turn counts any more. Nor do they once maxRemembered clients have come.
func (q *Queue) forget() {
	all := q.waiters.Len() == 0 || len(q.clients) > maxRemembered
	for who, s := range q.clients {
		if s.running+s.waiting == 0 && (all || s.turn <= q.turn) {
			delete(q.clients, who)
		}
	}
}

const maxRemembered = 1024

// leave takes a waiter out of the queue; q.mu held.
func (q *Queue) leave(e *list.Element) *waiter {
	w := q.waiters.Remove(e).(*waiter)
	w.out = true
	q.clients[w.who].waiting--
	return w
}

// makeRoom sends the newest waiting request of the client away that has the most in work,
// if it has at least two more than who: then both are closer afterwards; q.mu held.
func (q *Queue) makeRoom(who string) bool {
	have := 0
	if s := q.clients[who]; s != nil {
		have = s.running + s.waiting
	}
	var victim *list.Element
	most := have + 1
	for e := q.waiters.Back(); e != nil; e = e.Prev() {
		if s := q.clients[e.Value.(*waiter).who]; s.running+s.waiting > most {
			victim, most = e, s.running+s.waiting
		}
	}
	if victim == nil {
		return false
	}
	w := q.leave(victim)
	w.err = errOverShare
	close(w.ch)
	return true
}

// most: others are here, and none has more in work than who; q.mu held.
func (q *Queue) most(who string) bool {
	mine := q.clients[who]
	if mine == nil {
		return false
	}
	others := false
	for c, s := range q.clients {
		if n := s.running + s.waiting; c != who && n > 0 {
			if n >= mine.running+mine.waiting {
				return false
			}
			others = true
		}
	}
	return others
}

// expected is how long the client's next request would wait, by the time that the last ones had the engine;
// 0: nothing is known. q.mu held. Clients take turns, so of another client only as many are in front as
// this one then has waiting.
func (q *Queue) expected(who string) time.Duration {
	if q.timed == 0 {
		return 0
	}
	line := map[string]int{}
	for e := q.waiters.Front(); e != nil; e = e.Next() {
		line[e.Value.(*waiter).who]++
	}
	mine := line[who] + 1
	front := mine
	for c, n := range line {
		if c != who {
			front += min(n, mine)
		}
	}
	return time.Duration(q.each * float64(front) / float64(q.limit()) * float64(time.Second))
}

// Expected is what somebody who is sent away is told: how long the wait would have been.
func (q *Queue) Expected(who string) time.Duration {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.expected(who)
}

// start notes that the caller's request, which has been counted (run), begins to work, and is what it
// hands the engine back with.
func (q *Queue) start(ctx context.Context, who string) func() {
	r := &running{who: who, since: time.Now()}
	if c, ok := ctx.(*clock); ok {
		c.working()
		r.stop = c.over
	}
	q.mu.Lock()
	q.runs = append(q.runs, r)
	q.mu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			q.mu.Lock()
			q.runs = slices.Delete(q.runs, slices.Index(q.runs, r), slices.Index(q.runs, r)+1)
			q.timed++ // the mean of the first ones, then the newest counts an eighth
			q.each += (time.Since(r.since).Seconds() - q.each) / float64(min(q.timed, 8))
			q.mu.Unlock()
			q.release(who)
		})
	}
}

// yieldNext is when to look again whether somebody has to make room.
func (q *Queue) yieldNext() time.Duration {
	if q.yieldAfter <= 0 {
		return 24 * time.Hour
	}
	return max(q.yieldAfter/60, time.Millisecond)
}

// yield: who waits. When everything that runs is one other client's, the longest of it has had yieldAfter,
// and nobody has been stopped for this client yet, it ends as when its time is over: an answer that
// names no length keeps what it has. So one client with long answers can't keep the others out for
// longer than they'd wait. Clients that run one request each are never stopped for a third.
func (q *Queue) yield(who string) {
	q.mu.Lock()
	var old *running
	stopped, waiting := 0, map[string]bool{}
	ok := q.yieldAfter > 0 && q.busy >= q.limit()
	for _, r := range q.runs {
		if r.who == who || r.who != q.runs[0].who {
			ok = false
		}
		if r.stopped {
			stopped++
		} else if r.stop != nil && (old == nil || r.since.Before(old.since)) {
			old = r
		}
	}
	for e := q.waiters.Front(); e != nil; e = e.Next() {
		if c := e.Value.(*waiter).who; q.clients[c].running == 0 {
			waiting[c] = true
		}
	}
	if !ok || old == nil || stopped >= len(waiting) || time.Since(old.since) < q.yieldAfter {
		q.mu.Unlock()
		return
	}
	old.stopped = true
	q.mu.Unlock()
	old.stop()
}

func (q *Queue) release(who string) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.busy--
	q.clients[who].running--
	q.grant()
	q.forget()
}

// grant admits waiters while there is room; q.mu held.
func (q *Queue) grant() {
	for q.busy < q.limit() && q.waiters.Len() > 0 {
		next := q.waiters.Front()
		best := q.clients[next.Value.(*waiter).who]
		for e := next.Next(); e != nil; e = e.Next() {
			s := q.clients[e.Value.(*waiter).who]
			if s.running < best.running || s.running == best.running && s.turn < best.turn {
				next, best = e, s
			}
		}
		w := q.leave(next)
		q.run(best)
		close(w.ch)
	}
}

// Kick admits waiters after the capacity grew (an engine became ready).
func (q *Queue) Kick() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.grant()
}

// Depth is the number of waiting requests; InFlight the number running.
func (q *Queue) Depth() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.waiters.Len()
}

func (q *Queue) InFlight() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.busy
}
