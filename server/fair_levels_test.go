package main

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestLevels(t *testing.T) {
	for who, want := range map[string][]string{"": {""}, "a": {"a"}, "a > b": {"a", "a > b"}, "a > b > c": {"a", "a > b", "a > b > c"}} {
		if got := levels(who); !slices.Equal(got, want) {
			t.Errorf("%q: %q", who, got)
		}
	}
	for _, c := range [][4]string{{"a", "b", "a", "b"}, {"a > x", "a > y", "a > x", "a > y"}, {"a > x", "b", "a", "b"}, {"a > x", "a > x", "a > x", "a > x"}, {"a > x > y", "b > x > y", "a", "b"}} {
		if x, y := parted(c[0], c[1]); x != c[2] || y != c[3] {
			t.Errorf("%q and %q: %q, %q", c[0], c[1], x, y)
		}
	}
}

// Somebody in the range that TIE_TRUSTED_PROXIES names makes up clients, past the load balancer (10.0.9.9 connects himself) or through it.
// The clients behind the load balancer get their turns as beside one client more, and nobody loses his place to one who isn't there.
func TestMadeUpClientsAreOne(t *testing.T) {
	proxies, _ := parseProxies("10.0.0.0/16")
	s := &Server{cfg: Config{TrustedProxies: proxies}}
	name := func(addr, header string) string {
		r := httptest.NewRequest("POST", "/", nil)
		r.RemoteAddr = addr
		r.Header.Set("X-Forwarded-For", header)
		return s.clientOf(r).turn()
	}
	victim := name("10.0.0.2:5", "203.0.113.7")
	for way, made := range map[string]func(i int) string{
		"past the load balancer":            func(i int) string { return name("10.0.9.9:5", fmt.Sprintf("198.51.100.%d", i)) },
		"past it, as the other one":         func(int) string { return name("10.0.9.9:5", "203.0.113.7") },
		"through it":                        func(i int) string { return name("10.0.0.2:5", fmt.Sprintf("198.51.100.%d, 10.0.9.9", i)) },
		"through it, as the other one":      func(int) string { return name("10.0.0.2:5", "203.0.113.7, 10.0.9.9") },
		"through it, proxies made up, too":  func(i int) string { return name("10.0.0.2:5", fmt.Sprintf("1.2.3.4, 10.0.7.%d, 10.0.9.9", i)) },
		"past it, with proxies made up too": func(i int) string { return name("10.0.9.9:5", fmt.Sprintf("1.2.3.4, 10.0.7.%d", i)) },
	} {
		t.Run(way, func(t *testing.T) {
			if made(1) == victim {
				t.Fatal("he passes for the other one")
			}
			// the queue: he fills it, and the other one still gets every second place
			q := NewQueueSlots(20, 1)
			busy, _ := q.AcquireFor(context.Background(), "somebody else")
			work := func(who string) int { q.mu.Lock(); defer q.mu.Unlock(); return q.has(who) }
			ran := make(chan string)
			next := make(chan struct{})
			ask := func(who, say string) {
				n := q.Depth()
				go func() {
					rel, err := q.AcquireFor(context.Background(), who)
					if err != nil {
						return
					}
					ran <- say
					<-next
					rel()
				}()
				for end := time.Now().Add(5 * time.Second); q.Depth() == n && n < 20 && time.Now().Before(end); time.Sleep(time.Millisecond) {
				}
			}
			for i := range 20 {
				ask(made(i), "made up")
			}
			for i := range 5 {
				before := q.Depth()
				ask(victim, "the other one")
				for end := time.Now().Add(5 * time.Second); work(victim) != i+1; time.Sleep(time.Millisecond) {
					if time.Now().After(end) {
						t.Fatalf("a full queue: the other one's request %d got no place of %d", i, before)
					}
				}
			}
			busy()
			var order []string
			for range 12 {
				order = append(order, <-ran)
				next <- struct{}{}
			}
			if n := strings.Count(strings.Join(order[:10], ","), "the other one"); n != 5 {
				t.Errorf("of the first ten that ran the other one has %d: %q", n, order)
			}
			for range 8 {
				<-ran
				next <- struct{}{}
			}
			// the places for bodies: he holds all of them, and has to give one back
			ps := newPlaces(4, 0)
			for i := range 4 {
				p := ps.take(context.Background(), made(i))
				p.read(func() { go p.free() })
			}
			if ps.take(context.Background(), victim) == nil {
				t.Error("no place for the other one's body")
			}
			// answers in memory, and those that need no engine
			b := newAnswerBudget(defaultAnswerMemory)
			for i := 0; b.open(made(i)) != nil; i++ {
			}
			if b.open(victim) == nil {
				t.Error("no memory for the other one's answer")
			}
			var o outputs
			for i := 0; o.take(made(i)) != nil; i++ {
			}
			if o.take(victim) == nil {
				t.Error("no place for the other one's output")
			}
		})
	}
}

// Those that one proxy of a range names are clients of their own among each other, as without one.
func TestClientsBehindARangeTakeTurns(t *testing.T) {
	const a, b = "10.0.0.2 > a", "10.0.0.2 > b"
	q := NewQueueSlots(4, 1)
	busy, _ := q.AcquireFor(context.Background(), a)
	got := make(chan error, 5)
	ask := func(who string) {
		ctx, stop := context.WithTimeout(context.Background(), 10*time.Second)
		go func() {
			defer stop()
			rel, err := q.AcquireFor(ctx, who)
			if err == nil {
				rel()
			}
			got <- err
		}()
	}
	for i := range 4 {
		ask(a)
		for q.Depth() != i+1 {
			time.Sleep(time.Millisecond)
		}
	}
	ask(b)
	if err := <-got; !errors.Is(err, errOverShare) {
		t.Fatalf("a full queue of one client: %v", err)
	}
	if _, err := q.AcquireFor(context.Background(), a); !errors.Is(err, errOverShare) {
		t.Errorf("the one with the most, once more: %v", err)
	}
	busy()
	for range 4 {
		if err := <-got; err != nil {
			t.Error(err)
		}
	}
	if len(q.clients) != 0 || q.InFlight() != 0 {
		t.Errorf("left behind: %v, %d", q.clients, q.InFlight())
	}
}

// makesRoom picks one of whoever has the most, on the outermost level where the difference is two or more.
func TestMakesRoom(t *testing.T) {
	for _, c := range []struct {
		who  string
		whos []string
		want int
	}{
		{"x", []string{"a", "a", "b"}, 1}, {"x", []string{"a"}, -1}, {"a", []string{"a", "a", "a"}, -1}, {"x", []string{"a", "a", "b", "b", "b"}, 4},
		{"p > x", []string{"p > a", "p > a"}, 1}, {"p > x", []string{"q > a", "q > b", "p > c", "p > c", "p > c", "p > c"}, 5},
		{"p > x", []string{"p > a", "p > a", "q > b", "q > c", "q > d", "q > d"}, 5}, {"p > x", []string{"q > a", "q > b"}, 1},
	} {
		n := counts{}
		for _, w := range c.whos {
			n.add(w, 1)
		}
		if got := makesRoom(func(l string) int { return int(n[l]) }, c.who, c.whos); got != c.want {
			t.Errorf("%s beside %q: %d, want %d", c.who, c.whos, got, c.want)
		}
	}
}

// The log names the client where a load balancer stands between, with every address that only a range vouches for.
func TestLogNamesTheClient(t *testing.T) {
	var log strings.Builder
	s, _ := newTestServer(t, newFake("a"), func(c *Config) { c.TrustedProxies, _ = parseProxies("127.0.0.0/8") })
	s.log = slog.New(slog.NewTextHandler(&log, nil))
	r := httptest.NewRequest("GET", "/healthz", nil)
	r.RemoteAddr = "127.0.0.1:5"
	r.Header.Set("X-Forwarded-For", "203.0.113.7\nforged, 203.0.113.8")
	s.logRequests(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(204) })).ServeHTTP(httptest.NewRecorder(), r)
	if !strings.Contains(log.String(), `client="127.0.0.1 > 203.0.113.8"`) || strings.Contains(log.String(), "forged") {
		t.Errorf("%s", log.String())
	}
}
