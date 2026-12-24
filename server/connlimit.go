package main

// A limit on open connections. Each costs memory (its goroutine, buffers and
// TLS state) before it has sent anything, so without a limit one client that
// only opens connections takes the memory the model needs. At the limit a new
// connection takes the place of the one that has waited longest without a request in
// work: a connection that never sent one, sends its headers slowly, or is kept
// open for the next. Requests in work are bounded on their own (admit.go,
// queue.go), so a new client gets in while somebody else holds all the rest.

import (
	"context"
	"crypto/tls"
	"net"
	"net/http"
	"sync"
	"time"
)

type limitListener struct {
	net.Listener
	max   int
	mu    sync.Mutex
	conns map[*limitConn]struct{}
}

type limitConn struct {
	net.Conn
	l     *limitListener
	work  int       // requests in work on it (HTTP/2: several)
	since time.Time // of its last request's end, or of its start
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
				if o.work == 0 && (out == nil || o.since.Before(out.since)) {
					out = o
				}
			}
			if out != nil {
				delete(l.conns, out)
			}
		}
		if !full || out != nil {
			l.conns[c] = struct{}{}
		}
		l.mu.Unlock()
		if !full {
			return c, nil
		}
		if out == nil { // all of them have a request in work
			nc.Close()
			continue
		}
		out.Close()
		return c, nil
	}
}

func (c *limitConn) Close() error {
	c.once.Do(func() {
		c.l.mu.Lock()
		delete(c.l.conns, c)
		c.l.mu.Unlock()
	})
	return c.Conn.Close()
}

type connKey struct{}

// connContext (http.Server.ConnContext) lets working find the connection.
func connContext(ctx context.Context, c net.Conn) context.Context {
	if t, ok := c.(*tls.Conn); ok {
		c = t.NetConn()
	}
	if lc, ok := c.(*limitConn); ok {
		return context.WithValue(ctx, connKey{}, lc)
	}
	return ctx
}

// working marks the request's connection as one with a request in work, until
// the function it returns is called.
func working(r *http.Request) func() {
	c, ok := r.Context().Value(connKey{}).(*limitConn)
	if !ok {
		return func() {}
	}
	c.l.mu.Lock()
	c.work++
	c.l.mu.Unlock()
	return func() {
		c.l.mu.Lock()
		c.work--
		c.since = time.Now()
		c.l.mu.Unlock()
	}
}
