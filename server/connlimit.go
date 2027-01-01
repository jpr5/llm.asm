package main

// A limit on open connections. Each costs memory (its goroutine, buffers and
// TLS state) before it has sent anything, so without a limit one client that
// only opens connections takes the memory the model needs. At the limit a new
// connection takes the place of the one that has waited longest without a request in
// work: a connection that never sent one, sends its headers slowly, or is kept
// open for the next. If there is none, it takes the place of one whose answers are ready
// and whose client has taken nothing of them for a while (stalled). Requests in work are
// bounded on their own (admit.go, queue.go), so a new client gets in while somebody else
// holds all the rest.

import (
	"bytes"
	"container/list"
	"context"
	"crypto/tls"
	"log/slog"
	"net"
	"net/http"
	"slices"
	"sync"
	"time"
)

type limitListener struct {
	net.Listener
	max   int
	mu    sync.Mutex
	conns map[*limitConn]struct{}
	h2    int       // of them those that may speak HTTP/2
	heads list.List // of them those whose handshake or request's head isn't all there, by when it began
}

// maxHeads connections may be in the middle of a handshake or of a request's head.  With one more the one that began first is
// closed.  A client that means it is through in moments, and what the others have sent is kept until then.
const maxHeads = 512

// comes: a handshake or a head begins on c.
func (l *limitListener) comes(c *limitConn) {
	l.mu.Lock()
	var out *limitConn
	if _, open := l.conns[c]; open && c.head == nil && !c.h2 {
		if c.head = l.heads.PushBack(c); l.heads.Len() > maxHeads {
			out = l.heads.Front().Value.(*limitConn)
		}
	}
	l.mu.Unlock()
	if out != nil {
		out.Close()
	}
}

// came: all of it is there, or no more of it comes; l.mu held.
func (l *limitListener) came(c *limitConn) {
	if c.head != nil {
		l.heads.Remove(c.head)
		c.head = nil
	}
}

// watch makes hs tell when a connection's next head begins.
func (l *limitListener) watch(hs *http.Server) {
	hs.ConnState = func(nc net.Conn, state http.ConnState) {
		if t, ok := nc.(*tls.Conn); ok {
			nc = t.NetConn()
		}
		if c, ok := nc.(*limitConn); ok && state == http.StateActive {
			l.comes(c)
		}
	}
}

// maxHTTP2 connections speak HTTP/2 at a time, and the next ones HTTP/1.1, which every client can too: they agree on it in the
// handshake.  On one connection HTTP/2 has up to maxStreams requests open, and until its client takes the answers the server
// keeps all of them, each with its head.  That needs no token, so it can't be many times the number of connections.
const maxHTTP2 = 16

// protocols makes conf offer HTTP/2 to maxHTTP2 connections at a time.
func (l *limitListener) protocols(conf *tls.Config) {
	plain := conf.Clone()
	plain.NextProtos = []string{"http/1.1"}
	conf.GetConfigForClient = func(hello *tls.ClientHelloInfo) (*tls.Config, error) {
		c, ok := hello.Conn.(*limitConn)
		if !ok || !slices.Contains(hello.SupportedProtos, "h2") {
			return nil, nil
		}
		l.mu.Lock()
		defer l.mu.Unlock()
		if _, open := l.conns[c]; !open || l.h2 >= maxHTTP2 {
			return plain, nil
		}
		if !c.h2 {
			c.h2 = true
			l.h2++
			l.came(c) // (from here on its requests are what counts)
		}
		return nil, nil
	}
}

// gone: c isn't open any more; l.mu held.
func (l *limitListener) gone(c *limitConn) {
	if _, open := l.conns[c]; open && c.h2 {
		l.h2--
	}
	l.came(c)
	delete(l.conns, c)
}

type limitConn struct {
	net.Conn
	l     *limitListener
	work  int           // requests in work on it (HTTP/2: several): their body is read, they wait or the engine has them
	out   int           // requests whose answer is ready, or needs no engine
	h2    bool          // it may speak HTTP/2 (maxHTTP2)
	head  *list.Element // in heads
	since time.Time     // of its last request's end, or of its start; with out: also of the last piece the client took
	once  sync.Once
}

func limitConns(ln net.Listener, max int) net.Listener {
	return &limitListener{Listener: ln, max: max, conns: map[*limitConn]struct{}{}}
}

func (l *limitListener) Accept() (net.Conn, error) {
	for {
		nc, err := l.Listener.Accept()
		if err != nil {
			return nil, err
		}
		c := &limitConn{Conn: nc, l: l, since: time.Now()}
		var out *limitConn
		l.mu.Lock()
		full := len(l.conns) >= l.max
		if full {
			for o := range l.conns {
				if o.work > 0 || o.out > 0 && time.Since(o.since) < stalled {
					continue
				}
				if out == nil || (o.out == 0) != (out.out == 0) && o.out == 0 || (o.out == 0) == (out.out == 0) && o.since.Before(out.since) {
					out = o
				}
			}
			if out != nil {
				l.gone(out)
			}
		}
		if !full || out != nil {
			l.conns[c] = struct{}{}
		}
		l.mu.Unlock()
		if full && out == nil { // all of them have a request in work, or a client that reads
			nc.Close()
			continue
		}
		if full {
			out.Close()
		}
		l.comes(c)
		return c, nil
	}
}

func (c *limitConn) Close() error {
	c.once.Do(func() {
		c.l.mu.Lock()
		c.l.gone(c)
		c.l.mu.Unlock()
	})
	return c.Conn.Close()
}

type connKey struct{}

// connContext (http.Server.ConnContext) lets useConn find the connection.
func connContext(ctx context.Context, c net.Conn) context.Context {
	if t, ok := c.(*tls.Conn); ok {
		c = t.NetConn()
	}
	if lc, ok := c.(*limitConn); ok {
		return context.WithValue(ctx, connKey{}, lc)
	}
	return ctx
}

// stalled: a client that has taken nothing of its answer for so long may lose its connection
// to a new client, when there is no other place.
const stalled = 2 * time.Second

// connUse is one request on its connection; nil: a listener without a limit.
type connUse struct {
	c      *limitConn
	inWork bool
}

// useConn counts the request as one that is being answered, until end.
func useConn(r *http.Request) *connUse {
	c, ok := r.Context().Value(connKey{}).(*limitConn)
	if !ok {
		return nil
	}
	c.l.mu.Lock()
	defer c.l.mu.Unlock()
	c.out++
	c.since = time.Now()
	c.l.came(c)
	return &connUse{c: c}
}

// connOf is the request's, from logRequests.
func connOf(r *http.Request) *connUse {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		return info.use
	}
	return nil
}

// working: from now on the request is in work, and its connection isn't one that goes.
func (u *connUse) working() { u.set(true) }

// answering: it is no longer.
func (u *connUse) answering() { u.set(false) }

func (u *connUse) set(inWork bool) {
	if u == nil {
		return
	}
	u.c.l.mu.Lock()
	defer u.c.l.mu.Unlock()
	if u.inWork == inWork {
		return
	}
	u.inWork = inWork
	d := 1
	if !inWork {
		d = -1
	}
	u.c.work += d
	u.c.out -= d
	u.c.since = time.Now()
}

// wrote: the client took a piece of the answer.
func (u *connUse) wrote() {
	if u == nil {
		return
	}
	u.c.l.mu.Lock()
	u.c.since = time.Now()
	u.c.l.mu.Unlock()
}

func (u *connUse) end() {
	if u == nil {
		return
	}
	u.answering()
	u.c.l.mu.Lock()
	u.c.out--
	u.c.since = time.Now()
	u.c.l.mu.Unlock()
}

// engineDone is release, after which the request only has its answer to write.
func engineDone(r *http.Request, release func()) func() {
	return func() {
		release()
		connOf(r).answering()
	}
}

// outputs bounds the answers that are being written by the routes that need no engine, which
// have no queue in front of them. An ordinary client has its answer at once and holds no
// place; the limits are for clients that ask again and again and don't read.
type outputs struct {
	mu sync.Mutex
	n  int
	by counts
}

const (
	maxOutputs       = 256
	maxClientOutputs = 64
)

// take -> the function that gives the place back; nil: there is none.
func (o *outputs) take(who string) func() {
	o.mu.Lock()
	defer o.mu.Unlock()
	if o.n >= maxOutputs || !o.by.fits(who, 1, maxClientOutputs, maxOutputs) {
		return nil
	}
	if o.by == nil {
		o.by = counts{}
	}
	o.n++
	o.by.add(who, 1)
	return func() {
		o.mu.Lock()
		defer o.mu.Unlock()
		o.n--
		o.by.add(who, -1)
	}
}

func (s *Server) output(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		done := s.outputs.take(s.clientOf(r).turn())
		if done == nil {
			s.fail(w, r, apiAnswersFull)
			return
		}
		defer done()
		next(w, r)
	}
}

// tlsErrorLog gives http.Server's own messages (failed handshakes) to the
// structured log instead of the standard logger.
type tlsErrorLog struct{ log *slog.Logger }

func (l tlsErrorLog) Write(p []byte) (int, error) {
	l.log.Warn(string(bytes.TrimRight(p, "\n")))
	return len(p), nil
}

// serve runs hs on ln: HTTPS (HTTP/1.1 and HTTP/2) when hs has a TLS
// configuration, plain HTTP otherwise.
func serve(hs *http.Server, ln net.Listener) error {
	l, limited := ln.(*limitListener)
	if limited {
		l.watch(hs)
	}
	if hs.TLSConfig != nil {
		if limited {
			l.protocols(hs.TLSConfig)
		}
		return hs.ServeTLS(ln, "", "")
	}
	return hs.Serve(ln)
}
