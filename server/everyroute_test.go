package main

// Every route of the server, also one that is added tomorrow: a client that stops reading its answer, or stops sending its
// request, holds up nobody who asks for anything else.  The routes are taken from api.go; one that this test has no request
// for makes it fail.

import (
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"
)

// everyRoute has a request for each route of Handler.
var everyRoute = map[string]string{
	"/v1/chat/completions": `{"messages":[{"role":"user","content":"hi"}]}`,
	"/v1/decide":           `{"messages":[{"role":"user","content":"hi"}],"choices":["a","b"]}`,
	"/v1/systemone":        `{"input":"hi"}`,
	"/v1/embeddings":       `{"input":"hi"}`,
	"/v1/rerank":           `{"query":"hi","documents":["a","b"]}`,
	"GET /v1/models":       "",
	"GET /v1/build":        "",
	"GET /v1/attestation":  "",
	"GET /healthz":         "",
	"GET /readyz":          "",
	"GET /metrics":         "",
	"/":                    "",
}

func routeRequest(route string, body io.Reader) *http.Request {
	method, path, ok := strings.Cut(route, " ")
	if !ok {
		method, path = "POST", route
	}
	if path == "/" {
		path = "/nowhere"
	}
	r := httptest.NewRequest(method, path, body)
	r.Header.Set("Content-Type", "application/json")
	return r
}

// notRead is an answer whose client doesn't read: the first write waits.
type notRead struct {
	http.ResponseWriter
	began, goOn chan struct{}
}

func (w *notRead) Write(b []byte) (int, error) {
	select {
	case <-w.began:
	default:
		close(w.began)
	}
	<-w.goOn
	return w.ResponseWriter.Write(b)
}

// notSent is a body whose client stops in the middle.
type notSent struct {
	first       io.Reader
	began, goOn chan struct{}
}

func (b *notSent) Read(p []byte) (int, error) {
	if n, _ := b.first.Read(p); n > 0 {
		return n, nil
	}
	select {
	case <-b.began:
	default:
		close(b.began)
	}
	<-b.goOn
	return 0, io.ErrUnexpectedEOF
}

func TestNoRouteHoldsTheOthers(t *testing.T) {
	src, err := os.ReadFile("api.go")
	if err != nil {
		t.Fatal(err)
	}
	var routes []string
	for _, m := range regexp.MustCompile(`mux\.HandleFunc\("([^"]+)"`).FindAllStringSubmatch(string(src), -1) {
		if _, ok := everyRoute[m[1]]; !ok {
			t.Errorf("%s is new: give it a request in everyRoute", m[1])
			continue
		}
		routes = append(routes, m[1])
	}
	if len(routes) != len(everyRoute) {
		t.Fatalf("%d routes in api.go, %d here", len(routes), len(everyRoute))
	}
	for _, how := range []string{"doesn't read", "doesn't send"} {
		for _, slow := range routes {
			if how == "doesn't send" && everyRoute[slow] == "" {
				continue
			}
			t.Run(slow+" "+how, func(t *testing.T) {
				s := NewServer(testConfig(), newFake("a", "b"), slog.New(slog.NewTextHandler(io.Discard, nil)))
				h := s.Handler()
				began, goOn, ended := make(chan struct{}), make(chan struct{}), make(chan struct{})
				go func() {
					defer close(ended)
					if how == "doesn't read" {
						h.ServeHTTP(&notRead{httptest.NewRecorder(), began, goOn}, routeRequest(slow, strings.NewReader(everyRoute[slow])))
						return
					}
					half := everyRoute[slow][:len(everyRoute[slow])/2]
					h.ServeHTTP(httptest.NewRecorder(), routeRequest(slow, &notSent{strings.NewReader(half), began, goOn}))
				}()
				defer func() { close(goOn); <-ended }()
				select {
				case <-began:
				case <-ended:
					return // refused without a look at the body
				case <-time.After(10 * time.Second):
					t.Fatal("the slow client never got to where it stops")
				}
				for _, other := range routes {
					got := make(chan int, 1)
					go func() {
						w := httptest.NewRecorder()
						h.ServeHTTP(w, routeRequest(other, strings.NewReader(everyRoute[other])))
						got <- w.Code
					}()
					select {
					case code := <-got:
						if code == http.StatusServiceUnavailable || code == http.StatusTooManyRequests {
							t.Errorf("%s: %d because of one slow client", other, code)
						}
					case <-time.After(5 * time.Second):
						t.Errorf("%s waits for a client of %s that %s", other, slow, how)
					}
				}
			})
		}
	}
}
