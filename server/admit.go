package main

// Admission before a body is read. A request body is read, checked and
// decoded only while the request holds one of a fixed number of places; the
// place is handed back once the request has been parsed and goes to the
// engine queue (or fails). Without a place the request waits for one, its body
// unread, for placeWait at most and in a line as long as the engines' queue; beyond
// that it is answered 503. Together with the shape limits below this bounds the
// memory that requests not yet admitted can take, whatever the number of
// connections.

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"
	"unicode/utf8"
)

type admitKey struct{}

// admit runs next while the request holds a place; busy answers when there
// is none.
func (s *Server) admit(next, busy http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		p := s.pending.take(r.Context(), s.clientOf(r).turn())
		if p == nil {
			busy(w, r)
			return
		}
		defer p.free()
		connOf(r).working()
		next(w, r.WithContext(context.WithValue(r.Context(), admitKey{}, p)))
	}
}

// whenReady lets a request in once the engine has said which model it runs.  Until then
// nothing of it is read: the prompt's template, the tokens and the limits are the model's.
func (s *Server) whenReady(next, loading http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !s.eng.Ready() && !s.draining.Load() {
			loading(w, r)
			return
		}
		next(w, r)
	}
}

func (s *Server) loadingAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.fail(w, r, s.engineFailure(r.Context(), errEngineUnavailable))
}

// admitted hands the request's place back; called once its body is parsed.
func admitted(r *http.Request) {
	if p, ok := r.Context().Value(admitKey{}).(*place); ok {
		p.free()
	}
}

// places are those that admit gives out. When none is left, a client that holds fewer
// than another gets one of that one's (client.go): the newest whose body is still on its
// way. Its request is answered 429, and the place changes hands once it has let go.
type places struct {
	mu      sync.Mutex
	max     int
	held    []*place // oldest first
	waiting []*place // for a place, oldest first; at most line
	line    int
}

type place struct {
	p       *places
	who     string
	gone    chan struct{} // closed when the request has let go of it
	freed   bool
	lost    bool          // to another client
	reading func()        // stops the reading of the body; nil when it isn't being read
	got     chan struct{} // of one that waits: closed when it has the place
}

// handover is how long a request waits for a place that was taken for it.
const handover = 2 * time.Second

// placeWait is how long a request waits for a place when all are taken: bodies are read in
// moments, and one that comes slowly has bodyGrace.
var placeWait = 10 * time.Second // (a variable so tests can replace it)

func newPlaces(n, line int) *places { return &places{max: n, line: line} }

func (ps *places) len() int {
	ps.mu.Lock()
	defer ps.mu.Unlock()
	return len(ps.held)
}

// take -> a place, or nil.
func (ps *places) take(ctx context.Context, who string) *place {
	n := &place{p: ps, who: who, gone: make(chan struct{})}
	ps.mu.Lock()
	if len(ps.held) < ps.max && len(ps.waiting) == 0 {
		ps.held = append(ps.held, n)
		ps.mu.Unlock()
		return n
	}
	holds, at := counts{}, -1
	var reading []int // the ones whose body is on its way
	var whos []string
	for i, p := range ps.held {
		holds.add(p.who, 1)
		if p.reading != nil {
			reading, whos = append(reading, i), append(whos, p.who)
		}
	}
	if i := makesRoom(func(l string) int { return int(holds[l]) }, who, whos); i >= 0 {
		at = reading[i]
	}
	if at < 0 {
		if len(ps.waiting) >= ps.line {
			ps.mu.Unlock()
			return nil
		}
		n.got = make(chan struct{})
		ps.waiting = append(ps.waiting, n)
		ps.mu.Unlock()
		t := time.NewTimer(placeWait)
		defer t.Stop()
		select {
		case <-n.got:
			return n
		case <-ctx.Done():
		case <-t.C:
		}
		n.free() // (also one that it has just got)
		return nil
	}
	old := ps.held[at]
	ps.held = append(append(ps.held[:at:at], ps.held[at+1:]...), n)
	old.lost = true
	old.reading()
	old.reading = nil
	ps.mu.Unlock()
	t := time.NewTimer(handover)
	defer t.Stop()
	select {
	case <-old.gone:
		return n
	case <-ctx.Done():
	case <-t.C:
	}
	n.free()
	return nil
}

func (p *place) free() {
	p.p.mu.Lock()
	defer p.p.mu.Unlock()
	if p.freed {
		return
	}
	p.freed, p.reading = true, nil
	if i := slices.Index(p.p.held, p); i >= 0 {
		p.p.held = slices.Delete(p.p.held, i, i+1)
	}
	if i := slices.Index(p.p.waiting, p); i >= 0 {
		p.p.waiting = slices.Delete(p.p.waiting, i, i+1)
	}
	for len(p.p.held) < p.p.max && len(p.p.waiting) > 0 {
		next := p.p.waiting[0]
		p.p.waiting = slices.Delete(p.p.waiting, 0, 1)
		p.p.held = append(p.p.held, next)
		close(next.got)
	}
	close(p.gone)
}

// read marks that the body is being read, which stop ends; read(nil): no longer.
func (p *place) read(stop func()) {
	if p == nil {
		return
	}
	p.p.mu.Lock()
	defer p.p.mu.Unlock()
	if !p.freed && !p.lost {
		p.reading = stop
	}
}

func (p *place) isLost() bool {
	if p == nil {
		return false
	}
	p.p.mu.Lock()
	defer p.p.mu.Unlock()
	return p.lost
}

func (s *Server) busyAPI(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Connection", "close")
	s.fail(w, r, &apiError{http.StatusServiceUnavailable, "server_error", "server_busy", "", "too many requests being read; retry later"})
}

// pendingLimit: places for requests being read and parsed. Default: as many
// as the engines run at once, and pendingBodies.
func pendingLimit(c Config) int {
	if c.MaxPending > 0 {
		return c.MaxPending
	}
	return max(1, c.Workers*c.Slots) + pendingBodies
}

// ------------------------------------------------------------ body shape --

// jsonLimits bound what a body may make the decoder build: nesting depth,
// objects plus arrays, values (strings, including keys, numbers and
// literals), and elements of one array unless they are all numbers (token
// ids, a schema's lists; not where built says). Decoding costs at most a small multiple of these, so a body of many
// tiny elements is refused before anything is built from it.
type jsonLimits struct {
	depth, containers, values, elements, members int
	// built: down to this depth the decoder makes something of every element and member, whatever it is, and most of
	// that is far larger than its text. There an element of an array counts as an object does, whatever it is,
	// and an object has at most so many members. 0: for lists of token ids.
	built int
}

// builtDepth: a chat's messages are at 2, their parts and calls at 4 (as a decision's options are); a schema's lists,
// which are kept as they are, begin deeper.
const builtDepth = 4

const maxJSONDepth = 64

// bodyLimits scales with the body size; at 1 MiB: 21845 objects and arrays, 262144 values, as many elements in an array
// of anything but numbers as objects, 32768 members of an object that is decoded.  A message is one object, or three with a
// list of parts, and three tokens or more: as many as fill a context of 65,536 tokens (limits.go) are fewer than that, but
// for lists of parts of nine tokens and less.  What such an object costs in memory sets the limit (TestBodies).
func bodyLimits(maxBody int64) jsonLimits {
	containers := int(max(8192, maxBody/48))
	return jsonLimits{depth: maxJSONDepth, containers: containers,
		values: int(max(16384, maxBody/4)), elements: containers, members: int(max(4096, maxBody/32))}
}

type shapeError struct{ msg string }

func (e *shapeError) Error() string { return e.msg }

// checkShape scans b without building anything. It only counts; syntax is
// left to the decoder that runs after it.
func checkShape(b []byte, lim jsonLimits) error {
	type level struct {
		array   bool
		n       int  // elements so far (arrays)
		numbers bool // every element so far a number
	}
	var stack [maxJSONDepth + 1]level
	depth, containers, values := 0, 0, 0
	// element counts a new value at the current level
	element := func(number, container bool) error {
		if depth == 0 {
			return nil
		}
		l := &stack[depth]
		if !l.array {
			if l.n++; l.n > 2*lim.members && depth <= lim.built { // (names and values)
				return &shapeError{fmt.Sprintf("an object has more than %d members", lim.members)}
			}
			return nil
		}
		if !container && depth <= lim.built {
			if containers++; containers > lim.containers {
				return &shapeError{fmt.Sprintf("more than %d JSON objects, arrays and elements of arrays", lim.containers)}
			}
		}
		l.n++
		l.numbers = l.numbers && number
		if l.n > lim.elements && !l.numbers {
			return &shapeError{fmt.Sprintf("an array holds more than %d elements", lim.elements)}
		}
		return nil
	}
	for i := 0; i < len(b); i++ {
		switch c := b[i]; c {
		case ' ', '\t', '\n', '\r', ',', ':':
			continue
		case '{', '[':
			if err := element(false, true); err != nil {
				return err
			}
			depth++
			containers++
			if depth > lim.depth || depth > maxJSONDepth {
				return &shapeError{fmt.Sprintf("JSON nested deeper than %d levels", lim.depth)}
			}
			if containers > lim.containers {
				return &shapeError{fmt.Sprintf("more than %d JSON objects and arrays", lim.containers)}
			}
			stack[depth] = level{array: c == '[', numbers: true}
			continue
		case '}', ']':
			if depth > 0 {
				depth--
			}
			continue
		case '"':
			for i++; i < len(b) && b[i] != '"'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
			if err := element(false, false); err != nil {
				return err
			}
		default: // number or literal: up to the next delimiter
			number := c == '-' || (c >= '0' && c <= '9')
			for i+1 < len(b) && !jsonDelim(b[i+1]) {
				i++
			}
			if err := element(number, false); err != nil {
				return err
			}
		}
		values++
		if values > lim.values {
			return &shapeError{fmt.Sprintf("more than %d JSON values", lim.values)}
		}
	}
	return nil
}

// arrayLen: the number of elements of the JSON array b, counted without
// decoding it; -1 when b is not an array.
func arrayLen(b []byte) int {
	i := 0
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	if i == len(b) || b[i] != '[' {
		return -1
	}
	depth, n, empty := 0, 0, true
	for ; i < len(b); i++ {
		switch c := b[i]; c {
		case '"':
			for i++; i < len(b) && b[i] != '"'; i++ {
				if b[i] == '\\' {
					i++
				}
			}
			empty = false
		case '{', '[':
			depth++
			if depth > 1 {
				empty = false
			}
		case '}', ']':
			depth--
			if depth == 0 {
				if !empty {
					n++
				}
				return n
			}
		case ',':
			if depth == 1 {
				n++
			}
		case ' ', '\t', '\n', '\r':
		default:
			empty = false
		}
	}
	return n
}

func jsonDelim(c byte) bool {
	switch c {
	case ' ', '\t', '\n', '\r', ',', ':', '{', '}', '[', ']', '"':
		return true
	}
	return false
}

// A body being read holds one of the few places, so it has to keep coming:
// bodyGrace, and from then on bodyRate bytes a second on average. The whole
// request has newHTTPServer's ReadTimeout.
var (
	bodyGrace = 10 * time.Second
	bodyRate  = 64 << 10
)

// errOthersWait: this client has more in work than others who wait.
var errOthersWait = &apiError{http.StatusTooManyRequests, "invalid_request_error", "rate_limited", "", "other clients are waiting, and this one has more requests in work than they have; retry later"}

// errNotUTF8: JSON is UTF-8 (RFC 8259).  A text whose bytes aren't would be answered as another one.
var errNotUTF8 = errors.New("the request body is not UTF-8")

var errBodyTooSlow = &apiError{http.StatusRequestTimeout, "invalid_request_error", "body_too_slow", "", "the request body came too slowly"}

// readBody reads the whole body, at most bodyMost (an *http.MaxBytesError
// beyond), and checks that it is UTF-8 (errNotUTF8) and its shape (a *shapeError). A body that comes too slowly
// is an os.ErrDeadlineExceeded.
func (s *Server) readBody(w http.ResponseWriter, r *http.Request) ([]byte, error) {
	limit := s.bodyMost()
	body := http.MaxBytesReader(w, r.Body, limit)
	n := int64(512)
	if r.ContentLength > 0 && r.ContentLength <= limit {
		n = r.ContentLength + 1 // +1: the read that sees EOF needs no growth
	}
	b := make([]byte, 0, n)
	start, rc := time.Now(), http.NewResponseController(w)
	p, _ := r.Context().Value(admitKey{}).(*place)
	p.read(func() { _ = rc.SetReadDeadline(time.Unix(1, 0)) })
	defer p.read(nil)
	for {
		// The server clears the deadline itself once it has seen the body's end.
		_ = rc.SetReadDeadline(start.Add(min(readTimeout, bodyGrace+time.Duration(len(b))*time.Second/time.Duration(bodyRate))))
		if p.isLost() { // (asked after the deadline is set: the one that ends the reading stays)
			return nil, errOverShare
		}
		if len(b) == cap(b) {
			b = append(b, 0)[:len(b)]
		}
		m, err := body.Read(b[len(b):cap(b)])
		b = b[:len(b)+m]
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil && p.isLost() {
			return nil, errOverShare
		}
		if err != nil {
			return nil, err
		}
	}
	if p.read(nil); p.isLost() { // just now: its connection can't be read any more
		return nil, errOverShare
	}
	if !utf8.Valid(b) { // (Go's decoder would put U+FFFD in its place, without a word)
		return nil, errNotUTF8
	}
	lim := bodyLimits(limit)
	if r.URL.Path == "/v1/systemone" {
		lim.values /= 2 // (each is kept by itself there, an object's with their names)
	}
	if r.URL.Path != "/v1/embeddings" {
		lim.built = builtDepth
	}
	if err := checkShape(b, lim); err != nil {
		return nil, err
	}
	return b, nil
}
