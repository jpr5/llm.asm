package main

// One budget for the memory that answers take. What an answer keeps is reserved here before
// it is kept, and given back when the client has it: the tokens and log-probabilities of an
// answer that goes out in one piece, the vectors of /v1/embeddings, what a stream has ready
// and its client hasn't read. The engine is free again long before a slow client has its
// answer, so the engine's slots alone don't bound that.
//
// One answer gets a part of it, and so does one client (client.go), so that neither an
// answer without end nor one client that reads slowly takes all of it from the others.

import (
	"errors"
	"net/http"
	"sync"
)

const (
	// answerStep is what every answer has from the start, so that an ordinary one never
	// fails for want of memory after the engine has worked on it.
	answerStep = 64 << 10
	// The whole, unless ANSWER_MEMORY says otherwise. The largest request for embeddings,
	// 2048 inputs of 4096 values, keeps 32 MiB; a chat of 8192 tokens with 20 alternatives
	// each about 15 MiB.
	defaultAnswerMemory = 256 << 20
	leastAnswerMemory   = 1 << 20
	oneAnswerMemory     = 64 << 20
)

var (
	errAnswerTooLarge = errors.New("the answer needs more memory than one answer may have")
	errAnswersFull    = errors.New("no memory left for this answer")
)

var (
	apiAnswerTooLarge = badRequest("", "answer_too_large",
		"the answer needs more memory than one answer may have here (ANSWER_MEMORY): ask for less in one request")
	apiAnswersFull = &apiError{http.StatusServiceUnavailable, "server_error", "server_busy", "",
		"other answers are still being read by their clients; retry later"}
)

// answerMemory is the budget when the setting isn't given: defaultAnswerMemory, or an eighth
// of the container's memory (half of the Go heap's soft limit) where that is less.
func answerMemory(files []string) int64 {
	if c := cgroupMemLimit(files); c > 0 {
		return min(defaultAnswerMemory, max(c/8, 16<<20))
	}
	return defaultAnswerMemory
}

type answerBudget struct {
	mu                  sync.Mutex
	total, each, client int64
	held                int64
	by                  map[string]int64
}

func newAnswerBudget(total int64) *answerBudget {
	each := max(total/4, min(total, oneAnswerMemory))
	return &answerBudget{total: total, each: each, client: max(total/2, each), by: map[string]int64{}}
}

// answer is one answer's part. used is what it keeps, held what is reserved for it.
type answer struct {
	b          *answerBudget
	who        string
	used, held int64
	closed     bool
}

// open reserves an answer's first step; nil: there is no room.
func (b *answerBudget) open(who string) *answer {
	a := &answer{b: b, who: who}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.room(who, answerStep) {
		return nil
	}
	a.hold(answerStep)
	return a
}

// room: n more bytes fit; b.mu held.
func (b *answerBudget) room(who string, n int64) bool {
	return b.held+n <= b.total && b.by[who]+n <= b.client
}

// hold changes what is reserved by n; a.b.mu held.
func (a *answer) hold(n int64) {
	a.held += n
	a.b.held += n
	if a.b.by[a.who] += n; a.b.by[a.who] == 0 {
		delete(a.b.by, a.who)
	}
}

// reserve makes sure that n more bytes can be taken; a.b.mu held.
func (a *answer) reserve(n int64) error {
	switch {
	case a.closed:
		return errors.New("the answer has ended")
	case a.used+n > a.b.each:
		return errAnswerTooLarge
	case a.used+n <= a.held:
		return nil
	}
	more := (a.used+n+answerStep-1)/answerStep*answerStep - a.held
	if !a.b.room(a.who, more) {
		return errAnswersFull
	}
	a.hold(more)
	return nil
}

// expect reserves n bytes that will be taken, before the engine works for them.
func (a *answer) expect(n int) error {
	a.b.mu.Lock()
	defer a.b.mu.Unlock()
	return a.reserve(int64(n))
}

// take reserves n bytes before they are kept; after an error they must not be.
func (a *answer) take(n int) error {
	a.b.mu.Lock()
	defer a.b.mu.Unlock()
	if err := a.reserve(int64(n)); err != nil {
		return err
	}
	a.used += int64(n)
	return nil
}

// give hands back n bytes that are no longer kept.
func (a *answer) give(n int) {
	a.b.mu.Lock()
	defer a.b.mu.Unlock()
	if a.closed {
		return
	}
	a.used -= int64(n)
	if keep := max(1, (a.used+answerStep-1)/answerStep) * answerStep; keep < a.held {
		a.hold(keep - a.held)
	}
}

// close hands back all of it: the client has the answer, or won't get it.
func (a *answer) close() {
	a.b.mu.Lock()
	defer a.b.mu.Unlock()
	if !a.closed {
		a.closed = true
		a.hold(-a.held)
	}
}
