package main

import (
	"bufio"
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"fmt"
	"math/rand"
	"net"
	"net/http"
	"net/netip"
	"strings"
	"sync"
	"testing"
	"time"
)

// wait asks for the queue in the background; the answer comes on the channel.
type asked struct {
	who string
	rel chan func()
	err chan error
}

func ask(t *testing.T, q *Queue, who string) asked {
	t.Helper()
	a, d := asked{who, make(chan func(), 1), make(chan error, 1)}, q.Depth()
	go func() {
		if rel, err := q.AcquireFor(context.Background(), who); err != nil {
			a.err <- err
		} else {
			a.rel <- rel
		}
	}()
	// it waits (one more, or as many when it took another's place), or it has its answer
	for i := 0; i < 2000 && q.Depth() <= d && len(a.rel) == 0 && len(a.err) == 0 && !(i > 20 && q.Depth() == d); i++ {
		time.Sleep(time.Millisecond)
	}
	return a
}

// A client that fills the queue doesn't keep another out: that one gets the place of the
// newest that waits, and runs next.
func TestQueueTurns(t *testing.T) {
	q := NewQueue(4)
	hog := make([]asked, 5)
	for i := range hog {
		hog[i] = ask(t, q, "hog")
	}
	other := ask(t, q, "other")
	if err := <-hog[4].err; !errors.Is(err, errOverShare) {
		t.Fatalf("the newest of the client with the most: %v", err)
	}
	if n := q.Depth(); n != 4 {
		t.Fatalf("%d wait, want 4", n)
	}
	// the one with the most is refused, and told that others wait
	if _, err := q.AcquireFor(context.Background(), "hog"); !errors.Is(err, errOverShare) {
		t.Fatalf("one more of it: %v", err)
	}
	(<-hog[0].rel)()
	select {
	case rel := <-other.rel:
		rel()
	case <-hog[1].rel:
		t.Fatal("the client with the most went first")
	case <-time.After(5 * time.Second):
		t.Fatal("nobody runs")
	}
	for i := 1; i < 4; i++ { // its own run in the order they came
		(<-hog[i].rel)()
	}
	if len(q.clients) != 0 || q.InFlight() != 0 {
		t.Fatalf("%d clients remembered, %d in flight", len(q.clients), q.InFlight())
	}
}

// Where nobody has more than somebody else, or there is one client alone, full is full.
func TestQueueFullForAll(t *testing.T) {
	q := NewQueue(2)
	a := []asked{ask(t, q, "a"), ask(t, q, "a"), ask(t, q, "a")}
	if _, err := q.AcquireFor(context.Background(), "a"); !errors.Is(err, errQueueFull) {
		t.Fatalf("one client alone: %v", err)
	}
	b := ask(t, q, "b") // a: 2, b: 1
	if err := <-a[2].err; !errors.Is(err, errOverShare) {
		t.Fatal(err)
	}
	if _, err := q.AcquireFor(context.Background(), "b"); !errors.Is(err, errQueueFull) {
		t.Fatalf("a second of b, which would only change places with a: %v", err)
	}
	c := ask(t, q, "c") // a: 1 runs, b: 1, c: 1
	if err := <-a[1].err; !errors.Is(err, errOverShare) {
		t.Fatal(err)
	}
	if _, err := q.AcquireFor(context.Background(), "d"); !errors.Is(err, errQueueFull) {
		t.Fatalf("each has one: %v", err)
	}
	(<-a[0].rel)()
	(<-b.rel)()
	(<-c.rel)()
}

// Two clients that ask one request after the other don't keep out one that waits.
func TestQueueNobodyStarves(t *testing.T) {
	q, stop := NewQueue(8), make(chan struct{})
	var mu sync.Mutex
	var wg sync.WaitGroup
	ran := map[string]int{}
	client := func(who string) {
		defer wg.Done()
		for {
			select {
			case <-stop:
				return
			default:
			}
			rel, err := q.AcquireFor(context.Background(), who)
			if err != nil {
				time.Sleep(time.Millisecond)
				continue
			}
			mu.Lock()
			ran[who]++
			mu.Unlock()
			time.Sleep(200 * time.Microsecond)
			rel()
		}
	}
	for i := range 9 { // one client with many at once, three with one
		wg.Add(1)
		go client([]string{"many", "x", "y", "z"}[max(0, i-5)])
	}
	time.Sleep(500 * time.Millisecond)
	close(stop)
	wg.Wait()
	for _, who := range []string{"many", "x", "y", "z"} {
		if n := ran["many"] + ran["x"] + ran["y"] + ran["z"]; ran[who] < n/8 {
			t.Errorf("%s ran %d of %d: %v", who, ran[who], n, ran)
		}
	}
}

// Whatever comes when, the counts add up and nothing is remembered in the end.
func TestQueueRandom(t *testing.T) {
	for seed := range 40 {
		rnd := rand.New(rand.NewSource(int64(seed)))
		q := NewQueueSlots(rnd.Intn(6), 1+rnd.Intn(3))
		var wg sync.WaitGroup
		for range 200 {
			who, d, w := fmt.Sprint(rnd.Intn(5)), time.Duration(rnd.Intn(300))*time.Microsecond, time.Duration(rnd.Intn(300))*time.Microsecond
			wg.Add(1)
			go func() {
				defer wg.Done()
				ctx, cancel := context.WithTimeout(context.Background(), d)
				defer cancel()
				if rel, err := q.AcquireFor(ctx, who); err == nil {
					time.Sleep(w)
					rel()
				}
			}()
			time.Sleep(20 * time.Microsecond)
		}
		wg.Wait()
		if q.InFlight() != 0 || q.Depth() != 0 || len(q.clients) != 0 {
			t.Fatalf("seed %d: %d in flight, %d waiting, %d clients", seed, q.InFlight(), q.Depth(), len(q.clients))
		}
	}
}

// Many addresses, each once, while somebody always waits: they aren't kept for ever.
func TestQueueForgets(t *testing.T) {
	q := NewQueue(4)
	last := ask(t, q, "first")
	for i := range 3 * maxRemembered {
		next := ask(t, q, fmt.Sprint("client ", i))
		(<-last.rel)()
		last = next
		if n := len(q.clients); n > maxRemembered+8 {
			t.Fatalf("%d clients remembered after %d", n, i)
		}
	}
	(<-last.rel)()
}

func TestClientOf(t *testing.T) {
	proxies, err := parseProxies("10.0.0.0/8, 192.0.2.7,2001:db8:1::/48,")
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"10.0.0.0/33", "all", "10.0.0.1:80", "10.0.0.0-10.0.0.9"} {
		if _, err := parseProxies(bad); err == nil {
			t.Errorf("%q was taken", bad)
		}
	}
	cert := &tls.ConnectionState{VerifiedChains: [][]*x509.Certificate{{{Raw: []byte("one")}}}}
	for _, c := range []struct {
		remote  string
		header  []string
		tls     *tls.ConnectionState
		proxies []netip.Prefix
		want    string
	}{
		{"203.0.113.9:1000", nil, nil, nil, "203.0.113.9"},
		{"203.0.113.9:1000", []string{"1.1.1.1"}, nil, nil, "203.0.113.9"}, // nobody is trusted
		{"203.0.113.9:1000", []string{"1.1.1.1"}, nil, proxies, "203.0.113.9"},
		{"[2001:db8:9:1:2:3:4:5]:1000", nil, nil, nil, "2001:db8:9:1::/64"},
		{"[::ffff:203.0.113.9]:1000", nil, nil, nil, "203.0.113.9"},
		{"[fe80::1%eth0]:1000", nil, nil, nil, "fe80::/64"},
		{"10.1.2.3:1000", nil, nil, proxies, "10.1.2.3 > 10.1.2.3"},
		{"10.1.2.3:1000", []string{"198.51.100.1"}, nil, proxies, "10.1.2.3 > 198.51.100.1"},
		{"10.1.2.3:1000", []string{"6.6.6.6, 198.51.100.1"}, nil, proxies, "10.1.2.3 > 198.51.100.1"}, // the client wrote the first
		{"10.1.2.3:1000", []string{"6.6.6.6", "198.51.100.1, 192.0.2.7"}, nil, proxies, "10.1.2.3 > 198.51.100.1"},
		{"10.1.2.3:1000", []string{"198.51.100.1:4711"}, nil, proxies, "10.1.2.3 > 198.51.100.1"},
		{"10.1.2.3:1000", []string{"[2001:db8:9:1::5]:4711"}, nil, proxies, "10.1.2.3 > 2001:db8:9:1::/64"},
		{"10.1.2.3:1000", []string{"198.51.100.1, nonsense"}, nil, proxies, "10.1.2.3 > 10.1.2.3"},
		{"10.1.2.3:1000", []string{"10.9.9.9"}, nil, proxies, "10.1.2.3 > 10.9.9.9 > 10.9.9.9"},
		{"[2001:db8:1::1]:1000", []string{"198.51.100.1"}, nil, proxies, "2001:db8:1::1 > 198.51.100.1"},
		{"10.1.2.3:1000", []string{"198.51.100.1"}, cert, proxies, "10.1.2.3 > 198.51.100.1"}, // the proxy's certificate
		{"203.0.113.9:1000", nil, cert, proxies, "certificate 7692c3ad3540bb803c020b3aee66cd8887123234ea0c6e7143c0add73ff431ed"},
		{"@", nil, nil, nil, "invalid IP"},
	} {
		s := &Server{eng: newFake(""), cfg: Config{TrustedProxies: c.proxies}}
		r := &http.Request{RemoteAddr: c.remote, Header: http.Header{"X-Forwarded-For": c.header}, TLS: c.tls}
		if got := s.clientOf(r).turn(); got != c.want {
			t.Errorf("%s %q: %q, want %q", c.remote, c.header, got, c.want)
		}
	}
}

// Over HTTP: a client that holds every place with bodies that don't end, or fills the queue,
// gets a 429 for one of them when another client comes, and that one its answer.
func TestOneClientCantKeepOthersOut(t *testing.T) {
	proxies, _ := parseProxies("127.0.0.0/8,::1")
	hold := make(chan struct{})
	f := newFake("a")
	f.hold = hold
	s, ts := newTestServer(t, f, func(c *Config) { c.TrustedProxies, c.MaxPending, c.QueueSize = proxies, 3, 2 })
	const whole = `{"messages":[{"role":"user","content":"hi"}]}`
	send := func(who, body string, n int) (net.Conn, chan string) {
		c, err := net.Dial("tcp", strings.TrimPrefix(ts.URL, "http://"))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { c.Close() })
		fmt.Fprintf(c, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n%s", who, n, body)
		got := make(chan string, 1)
		go func() {
			r, err := http.ReadResponse(bufio.NewReader(c), nil)
			if err != nil {
				got <- err.Error()
				return
			}
			r.Body.Close()
			got <- fmt.Sprint(r.StatusCode, " ", r.Header.Get("Retry-After"))
		}()
		return c, got
	}
	is := func(what string, got chan string, want string) {
		t.Helper()
		select {
		case g := <-got:
			if g != want {
				t.Errorf("%s: %s, want %s", what, g, want)
			}
		case <-time.After(5 * time.Second):
			t.Errorf("%s: no answer", what)
		}
	}
	until := func(what string, ok func() bool) {
		t.Helper()
		for i := 0; !ok(); i++ {
			if i == 500 {
				t.Fatal(what)
			}
			time.Sleep(10 * time.Millisecond)
		}
	}
	// ---- the places for bodies (nobody waits for one: TestPlacesWait)
	s.pending.line = 0
	var half []chan string
	for i := range 3 {
		_, g := send("198.51.100.1", whole[:20], len(whole))
		half = append(half, g)
		until("no place", func() bool { return s.pending.len() == i+1 })
	}
	_, g := send("198.51.100.1", whole[:20], len(whole))
	is("a fourth of the same client", g, "503 3")
	_, other := send("198.51.100.2", whole, len(whole))
	is("the newest of the first client", half[2], "429 3")
	until("the other client's request doesn't run", func() bool { return s.queue.InFlight() == 1 })
	// ---- the queue
	var many []chan string
	for i := range 2 {
		_, g := send("198.51.100.2", whole, len(whole))
		many = append(many, g)
		until("it doesn't wait", func() bool { return s.queue.Depth() == i+1 })
	}
	_, third := send("198.51.100.3", whole, len(whole))
	is("the newest that waits", many[1], "429 3")
	close(hold)
	is("the first", other, "200 ")
	is("the third client", third, "200 ")
	is("the one that waited", many[0], "200 ")
}

// An address has several notations, and a proxy is ours in each of them.
func TestProxySpelling(t *testing.T) {
	for _, named := range []string{"10.0.0.1", "10.0.0.0/8", "::ffff:10.0.0.1", "::ffff:a00:1", "::ffff:10.0.0.0/104", "::ffff:10.0.0.1/128"} {
		proxies, err := parseProxies(named)
		if err != nil {
			t.Fatal(err)
		}
		for _, from := range []string{"10.0.0.1:5", "10.0.0.1", "[::ffff:10.0.0.1]:5", "::ffff:a00:1", "[::ffff:a00:1]"} {
			if !trusted(parseClient(from), proxies) {
				t.Errorf("%s isn't the proxy named as %s", from, named)
			}
		}
		if trusted(parseClient("192.0.2.1"), proxies) || trusted(parseClient("[::a00:1]:5"), proxies) {
			t.Errorf("%s: somebody else counts as it", named)
		}
	}
}
