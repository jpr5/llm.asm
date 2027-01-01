// Package splitnet connects the servers of one model that runs on several machines (the engine's
// --split, shared/split.inc). Every two machines get a TLS 1.3 connection for the rows of their matrix
// products, and machine 1 one more to each other machine for the frames that its own engine gets. An
// engine sees a UNIX socket for each other machine, never the network.
//
// Who may join: whoever has the secret, a file that all machines were given alike. An Ed25519 key is
// derived from it (HKDF), so all machines have the same one. Each side of a connection shows a
// certificate with that key, proves in TLS's handshake that it has it, and takes no other. The rest is
// TLS: the secret itself isn't sent, and nothing here encrypts or signs anything on its own.
//
// How a group comes together: each machine connects to machine 1, the one address that all are given, and
// says what it is about to run and where it listens. When all are there and say the same, machine 1 gives
// them the group's number and everybody's address, and each connects to the machines before it. Whatever ends then, a connection or an engine, ends the group, and all start
// over: a machine alone can't go on, and the engines keep nothing that a new start would lose.
//
// Machines count from 1 in settings and in what is said, from 0 in here and between the servers.
package splitnet

import (
	"bytes"
	"cmp"
	"context"
	"crypto/ed25519"
	"crypto/hkdf"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/base32"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/netip"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"llm-asm/server/internal/once"
)

const (
	MaxMachines = 8      // SP_MAX (shared/constants.inc)
	DefaultPort = "7070" // of every machine, where nobody says another one

	version      = 1
	maxHello     = 64 << 10
	greetTimeout = 15 * time.Second // the handshake and the first message
	joinTimeout  = time.Minute      // from the group's number to the last connection
	maxStrangers = 64               // connections that haven't proven anything yet,
	maxFromOne   = MaxMachines      // and those from one address: all machines may be behind one
	maxShown     = 300              // characters of what another machine says
	secretMin    = 32               // as the engine's --split-secret
	secretMax    = 4096
	secretKinds  = 16 // different bytes in it, at the least: 32 random ones have about 30
)

// Config is a machine's place in the group.
type Config struct {
	Me     int    // from 0
	N      int    // how many there are
	At     string // machine 1's address, "host:port"
	Listen string // where this one waits for others; "": At's port, on every interface
	Secret []byte
	Same   []string // what every machine has to say alike: the model's hash, the engine's arguments
	Log    *slog.Logger
}

// Parse reads "P/N", P from 1, and machine 1's address, whose port may be left out. me counts from 0.
func Parse(place, address string) (me, n int, at string, err error) {
	p, of, ok := strings.Cut(place, "/")
	me, err1 := strconv.Atoi(p)
	all, err2 := strconv.Atoi(of)
	if !ok || err1 != nil || err2 != nil || all < 2 || all > MaxMachines || me < 1 || me > all {
		return 0, 0, "", fmt.Errorf("%q is not a machine's number and how many there are, such as 1/2 and 2/2 (2 to %d machines)", place, MaxMachines)
	}
	at = strings.TrimSpace(address)
	host, port, err := net.SplitHostPort(at)
	if err != nil { // no port, or no address
		host, port, err = net.SplitHostPort(net.JoinHostPort(strings.Trim(at, "[]"), DefaultPort))
	}
	if k, e := strconv.Atoi(port); err != nil || host == "" || e != nil || k < 1 || k > 65535 || strings.ContainsAny(host, " ,/") {
		return 0, 0, "", fmt.Errorf("%q is no address of machine 1, such as 10.0.0.1 or 10.0.0.1:%s", address, DefaultPort)
	}
	return me - 1, all, net.JoinHostPort(host, port), nil
}

// A code is a secret of 32 random bytes as people can carry it to another machine: 13 groups of 4 letters and digits.
const codeBytes = 32

var codeText = base32.StdEncoding.WithPadding(base32.NoPadding)

// NewCode makes a secret and its code.
func NewCode() (secret []byte, code string) {
	secret = make([]byte, codeBytes)
	rand.Read(secret)
	s := codeText.EncodeToString(secret)
	var l []string
	for ; len(s) > 4; s = s[4:] {
		l = append(l, s[:4])
	}
	return secret, strings.Join(append(l, s), "-")
}

// ParseCode is the secret of a code, however it is spaced; nil: it is none.
func ParseCode(code string) []byte {
	s := strings.ToUpper(strings.NewReplacer("-", "", " ", "", "\t", "", "\r", "", "\n", "").Replace(code))
	b, err := codeText.DecodeString(s)
	if err != nil || len(b) != codeBytes || codeText.EncodeToString(b) != s {
		return nil
	}
	return b
}

// Secret reads the file with the group's secret: random bytes, or a code.
func Secret(path string) ([]byte, error) {
	var f *os.File
	var err error
	if n, ok := strings.CutPrefix(path, "/dev/fd/"); ok { // tie's pipe: itself, not a copy, so that the engine doesn't inherit it
		if fd, e := strconv.Atoi(n); e == nil && fd > 2 {
			f = os.NewFile(uintptr(fd), path)
		}
	}
	if f == nil {
		if f, err = os.Open(path); err != nil {
			return nil, err
		}
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, secretMax+1))
	if err != nil {
		return nil, err
	}
	if len(b) < secretMin || len(b) > secretMax {
		return nil, fmt.Errorf("%s: the secret is %d to %d random bytes, the same on every machine (head -c 32 /dev/urandom > FILE)", path, secretMin, secretMax)
	}
	if s := ParseCode(string(b)); s != nil {
		return s, nil
	}
	// the key's public half goes to whoever connects, who can try secrets on it as fast as he likes: none that a person thought of
	t := strings.TrimSpace(string(b))
	raw, digits := hex.DecodeString(t)
	if digits != nil {
		raw = b
	}
	kinds := map[byte]bool{}
	for _, c := range raw {
		kinds[c] = true
	}
	text := !slices.ContainsFunc(b, func(c byte) bool { return c >= 0x7f || c < ' ' && c != '\n' && c != '\r' && c != '\t' })
	if text && digits != nil || len(raw) < secretMin || len(kinds) < secretKinds {
		return nil, fmt.Errorf("%s: this is text that somebody could guess, not random bytes, 64 hexadecimal digits or a code of tie serve: head -c 32 /dev/urandom > FILE", path)
	}
	return b, nil
}

// tlsConfig is every machine's, for both ends of a connection.
func tlsConfig(secret []byte) (*tls.Config, error) {
	seed, err := hkdf.Key(sha256.New, secret, nil, "tie split: the machines' key", ed25519.SeedSize)
	if err != nil {
		return nil, err
	}
	key := ed25519.NewKeyFromSeed(seed)
	public := key.Public().(ed25519.PublicKey)
	t := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{}} // (who isn't one of the machines learns nothing from it)
	der, err := x509.CreateCertificate(rand.Reader, t, t, public, key)
	if err != nil {
		return nil, err
	}
	return &tls.Config{
		MinVersion:   tls.VersionTLS13,
		Certificates: []tls.Certificate{{Certificate: [][]byte{der}, PrivateKey: key}},
		ClientAuth:   tls.RequireAnyClientCert,
		// no authority signs these certificates and no name is in them: the key is what counts, and
		// VerifyConnection looks at it, at both ends and in every connection
		InsecureSkipVerify: true,
		VerifyConnection: func(s tls.ConnectionState) error {
			if len(s.PeerCertificates) != 1 {
				return errStranger
			}
			k, ok := s.PeerCertificates[0].PublicKey.(ed25519.PublicKey)
			if !ok || !k.Equal(public) {
				return errStranger
			}
			return nil
		},
		SessionTicketsDisabled:      true,
		DynamicRecordSizingDisabled: true, // whole records at once: the rows of an exchange are what everybody waits for
	}, nil
}

var errStranger = errors.New("the other end has another secret")

// hello is the first message of a connection, and machine 0's answer on a line for frames.
type hello struct {
	Version int      `json:"v"`
	N       int      `json:"n"`
	From    int      `json:"from"`
	To      int      `json:"to"`
	Group   string   `json:"group,omitempty"` // "" on a line for frames
	ID      string   `json:"id,omitempty"`    // of the server that says it, new at each of its starts
	Port    int      `json:"port,omitempty"`  // where it listens
	Ask     bool     `json:"ask,omitempty"`   // it only wants to know what the others run
	At      []string `json:"at,omitempty"`    // machine 1's answer: everybody's address, its own empty
	Same    []string `json:"same,omitempty"`
	Lost    int      `json:"lost,omitempty"`    // it has ended because this machine did (from 1)
	Refused string   `json:"refused,omitempty"` // why this machine can't join; from another machine: why it has ended
}

func send(c net.Conn, h hello) error {
	b, err := json.Marshal(h)
	if err != nil {
		return err
	}
	_, err = c.Write(append(binary.BigEndian.AppendUint32(nil, uint32(len(b))), b...))
	return err
}

// plain is text of another machine as it may stand in a log or on a terminal: one line, and nothing that moves a cursor.
func plain(s string) string {
	return strings.Map(func(r rune) rune {
		if r == utf8.RuneError || !unicode.IsPrint(r) {
			return '?'
		}
		return r
	}, s)
}

func short(s string) string {
	if r := []rune(s); len(r) > maxShown {
		return string(r[:maxShown]) + ".."
	}
	return s
}

func receive(c net.Conn) (h hello, err error) {
	var n [4]byte
	if _, err = io.ReadFull(c, n[:]); err != nil {
		return h, err
	}
	size := binary.BigEndian.Uint32(n[:])
	if size > maxHello {
		return h, fmt.Errorf("a first message of %d bytes", size)
	}
	b := make([]byte, size)
	if _, err = io.ReadFull(c, b); err != nil {
		return h, err
	}
	err = once.Unmarshal(b, &h)
	for _, t := range [][]string{h.Same, h.At} {
		for i := range t {
			t[i] = plain(t[i])
		}
	}
	h.Group, h.ID, h.Refused = plain(h.Group), plain(h.ID), short(plain(h.Refused))
	if err == nil && h.Version != version {
		err = fmt.Errorf("the other machine's server speaks version %d of this, this one %d", h.Version, version)
	}
	return h, err
}

// Net is a machine's end of all groups that it is in, one after the other.
type Net struct {
	cfg  Config
	tls  *tls.Config
	ln   net.Listener // nil: the last machine
	come chan arrival // connections of machines that have the secret
	done chan struct{}
	once sync.Once
	id   string
	port int // where it listens, 0: nowhere

	mu      sync.Mutex
	running *Group
}

type arrival struct {
	c net.Conn
	h hello
}

// Open makes the key and begins to listen.
func Open(cfg Config) (*Net, error) {
	conf, err := tlsConfig(cfg.Secret)
	if err != nil {
		return nil, err
	}
	cfg.Secret = nil
	cfg.Same = slices.Clone(cfg.Same)
	for i := range cfg.Same { // as the others get them
		cfg.Same[i] = plain(cfg.Same[i])
	}
	n := &Net{cfg: cfg, tls: conf, come: make(chan arrival), done: make(chan struct{}), id: number()}
	if cfg.Me == cfg.N-1 {
		return n, nil
	}
	at := cfg.Listen
	if at == "" {
		_, port, _ := net.SplitHostPort(cfg.At)
		at = ":" + port
	}
	if n.ln, err = (&net.ListenConfig{KeepAliveConfig: alive}).Listen(context.Background(), "tcp", at); err != nil {
		return nil, err
	}
	n.port = n.ln.Addr().(*net.TCPAddr).Port
	go n.accept()
	return n, nil
}

// alive finds out in half a minute that a machine has gone without a word.
var alive = net.KeepAliveConfig{Enable: true, Idle: 15 * time.Second, Interval: 5 * time.Second, Count: 3}

// number is one that nobody else has.
func number() string {
	b := make([]byte, 16)
	rand.Read(b)
	return hex.EncodeToString(b)
}

// Addr is where it listens; nil: nowhere.
func (n *Net) Addr() net.Addr {
	if n.ln == nil {
		return nil
	}
	return n.ln.Addr()
}

// Close ends the group that runs and lets nobody in any more.
func (n *Net) Close() {
	n.once.Do(func() { close(n.done) })
	if n.ln != nil {
		n.ln.Close()
	}
	n.end()
}

// end closes the group that runs, if one does.
func (n *Net) end() {
	n.mu.Lock()
	g := n.running
	n.mu.Unlock()
	if g != nil {
		g.Close()
	}
}

// strangers are the connections that have said nothing yet. When there are too many, the oldest one goes, of the same address if that has
// its share, else of the one that has the most: a machine says at once what it has to, so who opens many keeps none out.
type strangers struct {
	mu     sync.Mutex
	from   map[netip.Prefix][]net.Conn
	all    int
	turned int       // away, since the last line about it
	said   time.Time // when that was
}

func origin(c net.Conn) netip.Prefix {
	a, err := netip.ParseAddrPort(c.RemoteAddr().String())
	if err != nil {
		return netip.Prefix{}
	}
	ip, bits := a.Addr().Unmap().WithZone(""), 32
	if ip.Is6() {
		bits = 64
	}
	p, _ := ip.Prefix(bits)
	return p
}

// add takes c in; false: another one had to go for it.
func (s *strangers) add(c net.Conn) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	at := origin(c)
	from := at
	if len(s.from[at]) < maxFromOne {
		if s.all < maxStrangers {
			from = netip.Prefix{}
		} else {
			for p, l := range s.from {
				if len(l) > len(s.from[from]) {
					from = p
				}
			}
		}
	}
	room := true
	if l := s.from[from]; len(l) > 0 && (s.all >= maxStrangers || len(s.from[at]) >= maxFromOne) {
		l[0].Close()
		s.drop(from, 0)
		room = false
	}
	s.from[at] = append(s.from[at], c)
	s.all++
	return room
}

func (s *strangers) drop(at netip.Prefix, i int) {
	if s.from[at] = slices.Delete(s.from[at], i, i+1); len(s.from[at]) == 0 {
		delete(s.from, at)
	}
	s.all--
}

func (s *strangers) done(c net.Conn) {
	s.mu.Lock()
	defer s.mu.Unlock()
	at := origin(c)
	if i := slices.Index(s.from[at], c); i >= 0 {
		s.drop(at, i)
	}
}

// say is one line a minute, however many are turned away.
func (s *strangers) say(log *slog.Logger, c net.Conn, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.turned++; time.Since(s.said) >= time.Minute {
		log.Warn("split: a connection was refused", "from", c.RemoteAddr().String(), "err", short(plain(err.Error())), "since the last such line", s.turned)
		s.turned, s.said = 0, time.Now()
	}
}

func (n *Net) accept() {
	unknown, silent := &strangers{from: map[netip.Prefix][]net.Conn{}}, &strangers{from: map[netip.Prefix][]net.Conn{}} // without the secret, and with it
	for {
		c, err := n.ln.Accept()
		if err != nil {
			select {
			case <-n.done:
				return
			case <-time.After(100 * time.Millisecond): // too many files open, and the like
				continue
			}
		}
		if !unknown.add(c) {
			unknown.say(n.cfg.Log, c, errors.New("too many connections that prove nothing: the oldest go"))
		}
		go func() {
			t := tls.Server(c, n.tls)
			t.SetDeadline(time.Now().Add(greetTimeout))
			err := t.Handshake()
			unknown.done(c)
			if err != nil {
				unknown.say(n.cfg.Log, c, err)
				t.Close()
				return
			}
			silent.add(c) // it has the secret
			h, err := receive(t)
			silent.done(c)
			if err == nil {
				if err = n.wrong(h); err != nil {
					send(t, hello{Version: version, Refused: err.Error()})
				}
			}
			if err != nil {
				n.cfg.Log.Warn("split: a machine can't join", "from", c.RemoteAddr().String(), "why", err)
				t.Close()
				return
			}
			if h.Ask {
				send(t, hello{Version: version, Same: n.cfg.Same})
				t.Close()
				return
			}
			t.SetDeadline(time.Time{})
			if h.Group == "" { // it starts over: then so does everybody
				n.end()
			}
			select {
			case n.come <- arrival{t, h}:
			case <-time.After(joinTimeout):
				t.Close()
			case <-n.done:
				t.Close()
			}
		}()
	}
}

// wrong says why the machine that sent h can't be in the group.
func (n *Net) wrong(h hello) error {
	switch {
	case h.N != n.cfg.N:
		return fmt.Errorf("one was started as %d/%d and one as %d/%d: every machine has to be given the same number of machines", h.From+1, h.N, n.cfg.Me+1, n.cfg.N)
	case h.To != n.cfg.Me:
		return fmt.Errorf("machine %d is wanted at this address, and it is machine %d's: every machine has to be given machine 1's", h.To+1, n.cfg.Me+1)
	case h.From <= h.To || h.From >= h.N:
		return fmt.Errorf("two machines were started as %d/%d", h.From+1, h.N)
	case h.Group == "" && !h.Ask:
		if why := differ(n.cfg.Same, h.Same); why != "" { // (before it ends anything that runs)
			return errors.New(why)
		}
		n.mu.Lock()
		defer n.mu.Unlock()
		if g := n.running; g != nil && !g.ended() {
			for _, c := range g.frames {
				if m, ok := c.(*member); ok && m.q == h.From && m.id != h.ID && !m.left() {
					return m.taken(h)
				}
			}
		}
	}
	return nil
}

func (n *Net) dial(ctx context.Context, to int, address string, h hello) (net.Conn, error) {
	d := tls.Dialer{NetDialer: &net.Dialer{Timeout: greetTimeout, KeepAliveConfig: alive}, Config: n.tls}
	ctx, cancel := context.WithTimeout(ctx, greetTimeout)
	defer cancel()
	c, err := d.DialContext(ctx, "tcp", address)
	if err != nil {
		return nil, err
	}
	h.Version, h.N, h.From, h.To, h.ID, h.Port = version, n.cfg.N, n.cfg.Me, to, n.id, n.port
	c.SetDeadline(time.Now().Add(greetTimeout))
	if err := send(c, h); err != nil {
		c.Close()
		return nil, err
	}
	c.SetDeadline(time.Time{})
	return c, nil
}

// Refused: machine 1 doesn't let this one in, and another try would not help until somebody changes a setting.
type Refused struct{ Why string }

func (r *Refused) Error() string { return "machine 1 refuses this one: " + r.Why }

// Ask is what machine 1 is about to run, for a machine that can't join yet.
func Ask(ctx context.Context, cfg Config) ([]string, error) {
	conf, err := tlsConfig(cfg.Secret)
	if err != nil {
		return nil, err
	}
	n := &Net{cfg: cfg, tls: conf, id: number()}
	c, err := n.dial(ctx, 0, cfg.At, hello{Ask: true})
	if err != nil {
		return nil, err
	}
	defer c.Close()
	c.SetDeadline(time.Now().Add(greetTimeout))
	h, err := receive(c)
	if err == nil && h.Refused != "" {
		err = &Refused{h.Refused}
	}
	return h.Same, err
}

// unreachable: what this machine says to itself; machine 1 hears only which one it is.
type unreachable struct {
	q   int
	err error
}

func (u *unreachable) Error() string {
	return fmt.Sprintf("machine %d can't be reached from here (does a firewall let its port through?): %v", u.q+1, u.err)
}

// Join waits until all machines are there, or ctx ends.
func (n *Net) Join(ctx context.Context) (*Group, error) {
	n.end()
	g := &Group{n: n, lines: make([]net.Conn, n.cfg.N), broken: make(chan struct{})}
	var err error
	if n.cfg.Me == 0 {
		err = n.gather(ctx, g)
	} else {
		err = n.follow(ctx, g)
	}
	if err == nil {
		err = n.rows(ctx, g)
	}
	if err == nil {
		err = g.sockets()
	}
	if err != nil {
		why := ""
		if u := (*unreachable)(nil); errors.As(err, &u) {
			why = fmt.Sprintf("it can't reach machine %d", u.q+1)
		}
		g.Leave(why)
		return nil, err
	}
	n.mu.Lock()
	n.running = g
	n.mu.Unlock()
	return g, nil
}

// gather is machine 1's: the others' lines for frames, and the group's number to all of them.
func (n *Net) gather(ctx context.Context, g *Group) error {
	here := map[int]*member{}
	defer func() {
		for _, m := range here {
			m.Close()
		}
	}()
	missing := func() string {
		var l []string
		for q := 1; q < n.cfg.N; q++ {
			if here[q] == nil {
				l = append(l, strconv.Itoa(q+1))
			}
		}
		return strings.Join(l, ", ")
	}
	n.cfg.Log.Info("split: waiting for the other machines", "missing", missing(), "at", n.cfg.At)
	gone := make(chan *member, 1) // (a hint to look: each has its own channel)
	for len(here) < n.cfg.N-1 {
		var a arrival
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-n.done:
			return net.ErrClosed
		case <-gone: // while others were awaited
			for q, m := range here {
				if m.left() {
					delete(here, q)
					n.cfg.Log.Warn("split: a machine has left again", "machine", q+1, "why", m.why, "missing", missing())
				}
			}
			continue
		case a = <-n.come:
		}
		if a.h.Group != "" { // rows of an earlier group
			a.c.Close()
			continue
		}
		if old := here[a.h.From]; old != nil {
			if old.id != a.h.ID && !old.left() {
				why := old.taken(a.h).Error()
				n.cfg.Log.Error("split: two machines have the same number, and the second one can't join", "why", why)
				a.c.SetWriteDeadline(time.Now().Add(greetTimeout))
				send(a.c, hello{Version: version, Refused: why})
				a.c.Close()
				continue
			}
			old.Close()
		}
		m := &member{Conn: a.c, gone: make(chan struct{}), q: a.h.From, id: a.h.ID, port: a.h.Port}
		for _, o := range here { // 127.0.0.1 is another machine for each
			if o.near() != m.near() {
				why := fmt.Sprintf("machine %d or %d runs on machine 1's own computer and came from there: the others can't reach it", o.q+1, m.q+1)
				n.cfg.Log.Error("split: a machine can't join", "machine", m.q+1, "why", why)
				a.c.SetWriteDeadline(time.Now().Add(greetTimeout))
				send(a.c, hello{Version: version, Refused: why})
				a.c.Close()
				m = nil
				break
			}
		}
		if m == nil {
			continue
		}
		here[a.h.From] = m
		n.cfg.Log.Info("split: a machine is there", "machine", a.h.From+1, "address", a.c.RemoteAddr().String(), "missing", missing())
		go func() { // it has one thing to say: why it ends
			if h, err := receive(m); err == nil {
				m.why, m.lost = h.Refused, h.Lost
			}
			close(m.gone)
			select {
			case gone <- m:
			default:
			}
		}()
	}
	g.id = number()
	at := make([]string, n.cfg.N)
	for q, m := range here {
		if m.port > 0 {
			host, _, _ := net.SplitHostPort(m.RemoteAddr().String())
			at[q] = net.JoinHostPort(host, strconv.Itoa(m.port))
		}
	}
	for q, c := range here {
		c.SetWriteDeadline(time.Now().Add(greetTimeout))
		if err := send(c, hello{Version: version, N: n.cfg.N, To: q, Group: g.id, At: at}); err != nil {
			return fmt.Errorf("machine %d: %w", q+1, err)
		}
		c.SetWriteDeadline(time.Time{})
	}
	for _, m := range here {
		g.frames = append(g.frames, m)
	}
	here = nil
	return nil
}

// member is another machine's line for frames, at machine 1. gone is closed when it has ended, why is what it said last.
type member struct {
	net.Conn
	gone chan struct{}
	why  string
	lost int // it went because that one had gone (from 1)
	q    int
	id   string
	port int
}

// first is which machine went first, for machine 1, once one has gone: the others lose their lines to it at the same moment. The one that
// says why, else one that doesn't blame another, else the one that is blamed.
func (g *Group) first() error {
	select {
	case <-time.After(300 * time.Millisecond):
	case <-g.broken:
	}
	var silent, blamed error
	for _, c := range g.frames {
		m, ok := c.(*member)
		if !ok || !m.left() {
			continue
		}
		switch {
		case m.why != "":
			return fmt.Errorf("machine %d has ended: %s", m.q+1, m.why)
		case m.lost > 0:
			blamed = fmt.Errorf("machine %d has ended", m.lost)
		case silent == nil:
			silent = fmt.Errorf("machine %d has ended", m.q+1)
		}
	}
	return cmp.Or(silent, blamed)
}

func (m *member) near() bool {
	a, err := netip.ParseAddrPort(m.RemoteAddr().String())
	return err == nil && a.Addr().Unmap().IsLoopback()
}

func (m *member) taken(h hello) error {
	return fmt.Errorf("two machines were started as %d/%d: the one at %s was first", h.From+1, h.N, m.RemoteAddr())
}

func (m *member) left() bool {
	select {
	case <-m.gone:
		return true
	default:
		return false
	}
}

// differ says what two machines don't have in common, "" if nothing.
func differ(ours, theirs []string) string {
	if slices.Equal(ours, theirs) {
		return ""
	}
	for i, s := range ours {
		if i >= len(theirs) || theirs[i] != s {
			what, ours, _ := strings.Cut(s, ": ")
			it, its, _ := strings.Cut(append(theirs, make([]string, i+1)...)[i], ": ")
			if it != what {
				its = "none"
			}
			return fmt.Sprintf("another %s: machine 1 has %s, the other one %s", what, short(ours), short(its))
		}
	}
	what, its, _ := strings.Cut(theirs[len(ours)], ": ")
	return fmt.Sprintf("another %s: machine 1 has none, the other one %s", short(what), short(its))
}

// follow is the other machines': a line to machine 1, and from it the group's number and everybody's address.
func (n *Net) follow(ctx context.Context, g *Group) error {
	var c net.Conn
	why := func(err error) string { // (a dial's error has the port that it came from)
		if o := (*net.OpError)(nil); errors.As(err, &o) {
			return o.Err.Error()
		}
		return err.Error()
	}
	last := ""
	for told := (time.Time{}); ; {
		var err error
		if c, err = n.dial(ctx, 0, n.cfg.At, hello{Same: n.cfg.Same}); err == nil {
			break
		}
		if time.Since(told) > time.Minute || why(err) != last {
			last = why(err)
			n.cfg.Log.Info("split: waiting for machine 1", "at", n.cfg.At, "err", err)
			told = time.Now()
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-n.done:
			return net.ErrClosed
		case <-time.After(time.Second):
		}
	}
	g.frames = []net.Conn{c}
	n.cfg.Log.Info("split: machine 1 is there; waiting until all are", "at", n.cfg.At)
	stop := context.AfterFunc(ctx, func() { c.Close() })
	defer stop()
	h, err := receive(c)
	switch {
	case ctx.Err() != nil:
		return ctx.Err()
	case err != nil:
		return fmt.Errorf("machine 1: %w", err)
	case h.Refused != "":
		return &Refused{h.Refused}
	case h.Group == "" || len(h.At) != n.cfg.N:
		return errors.New("machine 1 gave no group")
	}
	near := netip.MustParseAddrPort(c.RemoteAddr().String()).Addr().IsLoopback()
	for q := 1; q < n.cfg.Me; q++ { // an address and no name, and none that leads elsewhere than to a machine
		a, err := netip.ParseAddrPort(h.At[q])
		if ip := a.Addr().Unmap(); err != nil || a.Port() == 0 || ip.IsUnspecified() || ip.IsMulticast() || ip.IsLoopback() && !near {
			return fmt.Errorf("machine 1 gives %q as machine %d's address", short(h.At[q]), q+1)
		}
	}
	g.id, g.at = h.Group, h.At
	return nil
}

// rows: a line to each other machine. The later one connects.
func (n *Net) rows(ctx context.Context, g *Group) error {
	ctx, cancel := context.WithTimeout(ctx, joinTimeout)
	defer cancel()
	type line struct {
		q   int
		c   net.Conn
		err error
	}
	out := make(chan line, len(g.lines))
	for q := range n.cfg.Me {
		go func() {
			at := n.cfg.At
			if q > 0 {
				at = g.at[q]
			}
			c, err := n.dial(ctx, q, at, hello{Group: g.id})
			out <- line{q, c, err}
		}()
	}
	left := len(g.lines) - 1
	var first error
	dialled := n.cfg.Me
	for left > 0 && first == nil {
		select {
		case l := <-out:
			dialled--
			if l.err != nil {
				first = &unreachable{l.q, l.err}
				break
			}
			g.lines[l.q] = l.c
			left--
		case a := <-n.come:
			if a.h.Group != g.id || g.lines[a.h.From] != nil {
				a.c.Close() // of another group; or a machine that starts over, whose line for frames has ended too
				if a.h.Group == "" {
					first = fmt.Errorf("machine %d starts over", a.h.From+1)
				}
				continue
			}
			g.lines[a.h.From] = a.c
			left--
		case <-n.done:
			first = net.ErrClosed
		case <-ctx.Done():
			first = fmt.Errorf("not all connections were there after %s: %w", joinTimeout, ctx.Err())
		}
	}
	if first != nil {
		cancel()
		go func() {
			for range dialled {
				if l := <-out; l.c != nil {
					l.c.Close()
				}
			}
		}()
	}
	return first
}

// Group is a set of connections to all other machines, for one start of the engine.
type Group struct {
	n      *Net
	id     string
	at     []string   // at another machine than 1: everybody's address
	lines  []net.Conn // by machine; nil: this one
	frames []net.Conn // machine 1: to all others; another: its one line from machine 1
	ours   []net.Conn // the sockets' ends that aren't the engine's
	files  []*os.File // the engine's ends, in the machines' order
	broken chan struct{}
	once   sync.Once
	word   sync.Once
	mu     sync.Mutex
	why    error
}

// Files are the engine's sockets, one for each other machine in order. Started closes them here.
func (g *Group) Files() []*os.File { return g.files }

// Arg is the engine's --split, with its first socket as descriptor fd.
func (g *Group) Arg(fd int) string {
	var l []string
	for i := range g.files {
		l = append(l, strconv.Itoa(fd+i))
	}
	return fmt.Sprintf("%d/%d:%s", g.n.cfg.Me+1, len(g.lines), strings.Join(l, ","))
}

// Broken is closed when a connection has ended: the engine can't finish then.
func (g *Group) Broken() <-chan struct{} { return g.broken }

// Why the group broke, nil while it runs or when it was closed here.
func (g *Group) Why() error {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.why
}

func (g *Group) Close() { g.breakUp(nil) }

func (g *Group) ended() bool {
	select {
	case <-g.broken:
		return true
	default:
		return false
	}
}

// Leave closes the group and tells machine 1 why, if there is something to tell.
func (g *Group) Leave(why string) {
	if g.n.cfg.Me > 0 && why != "" && len(g.frames) > 0 && !g.ended() {
		g.tell(hello{Refused: why})
	}
	g.Close()
}

func (g *Group) breakUp(why error) {
	g.once.Do(func() {
		g.mu.Lock()
		g.why = why
		g.mu.Unlock()
		close(g.broken)
		for _, c := range slices.Concat(g.lines, g.frames, g.ours) {
			if c != nil {
				c.Close()
			}
		}
		g.Started()
	})
}

// Started: the engine runs and has its sockets.
func (g *Group) Started() {
	g.mu.Lock()
	defer g.mu.Unlock()
	for _, f := range g.files {
		f.Close()
	}
	g.files = nil
}

// copyAll is a line's one direction, from the engine to machine q (out) or back. buf: more than a TLS record and than most exchanges have
func (g *Group) copyAll(dst, src net.Conn, q int, out bool) {
	buf := make([]byte, 256<<10)
	for {
		k, err := src.Read(buf)
		here := out // which end it was: the engine's or the other machine's
		if k > 0 {
			if _, werr := dst.Write(buf[:k]); werr != nil {
				err, here = werr, !out
			}
		}
		if err != nil {
			if here {
				g.breakUp(errors.New("this machine's engine has ended"))
			} else {
				g.breakUp(g.lost(q, err))
			}
			return
		}
	}
}

// lost: the line to machine q has ended. Machine 1 may hear why, on the other one; it hears from the others whose end it was.
func (g *Group) lost(q int, err error) error {
	if g.n.cfg.Me == 0 {
		if why := g.first(); why != nil {
			return why
		}
	} else if q > 0 && !g.ended() {
		g.tell(hello{Lost: q + 1})
	}
	return fmt.Errorf("the connection to machine %d: %w", q+1, err)
}

// tell is a machine's last word to machine 1.
func (g *Group) tell(h hello) {
	g.word.Do(func() {
		h.Version = version
		g.frames[0].SetWriteDeadline(time.Now().Add(time.Second))
		send(g.frames[0], h)
	})
}

// Frames carries the engine's frames to its stdin, to: at machine 1 those that this server writes into local, and a copy
// of them to every other machine; at another machine those that come from machine 1. to is closed at the end of either.
func (g *Group) Frames(local io.ReadCloser, to io.WriteCloser) {
	if g.n.cfg.Me > 0 {
		go func() {
			defer to.Close()
			if _, err := io.Copy(to, g.frames[0]); err != nil {
				g.breakUp(fmt.Errorf("machine 1's frames: %w", err))
			}
		}()
		go func() { // the server has closed its end: it stops the engine
			defer local.Close()
			io.Copy(io.Discard, local)
			g.Close()
		}()
		return
	}
	for _, c := range g.frames {
		go func() {
			m := c.(*member)
			<-m.gone
			g.breakUp(g.first())
		}()
	}
	go func() {
		defer to.Close()
		defer local.Close()
		buf := make([]byte, 64<<10)
		for {
			k, err := local.Read(buf)
			for _, c := range g.frames { // before the own engine, which waits for the others in its first product
				if _, werr := c.Write(buf[:k]); werr != nil {
					g.breakUp(fmt.Errorf("a machine doesn't take the frames: %w", werr))
					return
				}
			}
			if _, werr := to.Write(buf[:k]); werr != nil {
				return // the engine has ended
			}
			if err != nil { // no more: the others' engines end as this one does
				for _, c := range g.frames {
					c.(*member).Conn.(*tls.Conn).CloseWrite()
				}
				return
			}
		}
	}()
}

// Same is the text of several settings for Config.Same, one string each.
func Same(kv ...string) []string {
	var l []string
	for i := 0; i+1 < len(kv); i += 2 {
		l = append(l, kv[i]+": "+string(bytes.TrimSpace([]byte(kv[i+1]))))
	}
	return l
}
