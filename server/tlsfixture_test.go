package main

// A server with HTTPS for the tests. Every certificate is generated here and lives in the test's temporary directory.

import (
	"bytes"
	"cmp"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"io"
	"log/slog"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

type testCA struct {
	cert *x509.Certificate
	key  *ecdsa.PrivateKey
	pem  []byte
}

var testSerial int64

func newTestCA(t *testing.T, name string) *testCA {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	testSerial++
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(testSerial), Subject: pkix.Name{CommonName: name},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		IsCA: true, BasicConstraintsValid: true, KeyUsage: x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	cert, _ := x509.ParseCertificate(der)
	return &testCA{cert, key, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})}
}

// issue -> (certificate PEM, key PEM) of a leaf for 127.0.0.1, usable as a
// server and as a client certificate.
func (ca *testCA) issue(t *testing.T, name string) ([]byte, []byte) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	return ca.issueFor(t, name, key)
}

// issueFor: the same for a given key (a renewal).
func (ca *testCA) issueFor(t *testing.T, name string, key *ecdsa.PrivateKey) ([]byte, []byte) {
	t.Helper()
	testSerial++
	tmpl := &x509.Certificate{
		SerialNumber: big.NewInt(testSerial), Subject: pkix.Name{CommonName: name},
		NotBefore: time.Now().Add(-time.Hour), NotAfter: time.Now().Add(time.Hour),
		KeyUsage:    x509.KeyUsageDigitalSignature,
		ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses: []net.IP{net.IPv4(127, 0, 0, 1)},
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, ca.cert, &key.PublicKey, ca.key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}),
		pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER})
}

func writeFile(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
}

type lockedBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (l *lockedBuffer) Write(p []byte) (int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.Write(p)
}

func (l *lockedBuffer) String() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.b.String()
}

type tlsFixture struct {
	srv      *Server
	hs       *http.Server
	cfg      Config
	url      string
	ca       *testCA
	reloader *certReloader
	logs     *lockedBuffer
}

// startTLS runs the server the way main does (newTLSConfig, newHTTPServer,
// serve) on a loopback port, with a certificate from a new CA.
func startTLS(t *testing.T, eng Engine, mod func(*Config), tune func(*http.Server)) *tlsFixture {
	t.Helper()
	dir := t.TempDir()
	f := &tlsFixture{ca: newTestCA(t, "server CA"), logs: &lockedBuffer{}}
	certPEM, keyPEM := f.ca.issue(t, "server")
	cfg := testConfig()
	cfg.TLSCert, cfg.TLSKey = filepath.Join(dir, "tls.crt"), filepath.Join(dir, "tls.key")
	cfg.TLSReload = 20 * time.Millisecond
	writeFile(t, cfg.TLSCert, certPEM)
	writeFile(t, cfg.TLSKey, keyPEM)
	if mod != nil {
		mod(&cfg)
	}
	log := slog.New(slog.NewTextHandler(f.logs, nil))
	tc, r, err := newTLSConfig(cfg, log)
	if err != nil {
		t.Fatal(err)
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Listen = ln.Addr().String()
	f.srv = NewServer(cfg, eng, log)
	ctx, cancel := context.WithCancel(context.Background())
	f.hs = newHTTPServer(cfg, f.srv.Handler(), tc, ctx, log)
	if tune != nil {
		tune(f.hs)
	}
	go serve(f.hs, limitConns(ln, cmp.Or(cfg.MaxConns, 100)))
	t.Cleanup(func() {
		cancel()
		f.hs.Close()
	})
	f.cfg, f.reloader, f.url = cfg, r, "https://"+cfg.Listen
	return f
}

// client -> an HTTP client that trusts the fixture's CA; h2 selects HTTP/2
// or HTTP/1.1; clientCert, if any, is presented to the server.
func (f *tlsFixture) client(h2 bool, clientCert *tls.Certificate) *http.Client {
	pool := x509.NewCertPool()
	pool.AddCert(f.ca.cert)
	tc := &tls.Config{RootCAs: pool}
	if clientCert != nil {
		tc.Certificates = []tls.Certificate{*clientCert}
	}
	return &http.Client{Timeout: 10 * time.Second, Transport: &http.Transport{TLSClientConfig: tc, ForceAttemptHTTP2: h2}}
}

func closeIdle(c *http.Client) { c.Transport.(*http.Transport).CloseIdleConnections() }

func getBody(t *testing.T, c *http.Client, url string) (*http.Response, string) {
	t.Helper()
	resp, err := c.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp, string(b)
}

const chatBody = `{"messages":[{"role":"user","content":"hi"}]}`
const streamBody = `{"messages":[{"role":"user","content":"hi"}],"stream":true}`

func protoName(h2 bool) string {
	if h2 {
		return "HTTP/2"
	}
	return "HTTP/1.1"
}
