// client.go -- Go's crypto against the image's HTTPS code, for test_tls.py.
//
//	client signatures          lines "POINT MESSAGE SIGNATURE", hex: each is good, and none is with a changed message
//	client https URL CERT.pem  a request over HTTPS, trusting that certificate alone
//	client get URL CERT.pem    the same with the image: prints the answer
package main

import (
	"bufio"
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"os"
	"strings"
	"time"
)

func fail(format string, a ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", a...)
	os.Exit(1)
}

func signatures() {
	n := 0
	in := bufio.NewScanner(os.Stdin)
	for in.Scan() {
		var f [3][]byte
		for i, s := range strings.Fields(in.Text()) {
			f[i], _ = hex.DecodeString(strings.Trim(s, "-"))
		}
		key := &ecdsa.PublicKey{Curve: elliptic.P256(), X: new(big.Int).SetBytes(f[0][:32]), Y: new(big.Int).SetBytes(f[0][32:])}
		h := sha256.Sum256(f[1])
		if !ecdsa.VerifyASN1(key, h[:], f[2]) {
			fail("refused: %s", in.Text())
		}
		h[n%32] ^= 1
		if ecdsa.VerifyASN1(key, h[:], f[2]) {
			fail("accepted for another message: %s", in.Text())
		}
		n++
	}
	fmt.Printf("%d good, and changed ones refused\n", n)
}

func https(url, file string) {
	b, err := os.ReadFile(file)
	if err != nil {
		fail("%v", err)
	}
	der, _ := pem.Decode(b)
	own, err := x509.ParseCertificate(der.Bytes)
	if err != nil {
		fail("the certificate: %v", err)
	}
	if err := own.CheckSignature(own.SignatureAlgorithm, own.RawTBSCertificate, own.Signature); err != nil {
		fail("the certificate: %v", err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(own)
	get := func(roots *x509.CertPool, path, body string) ([]byte, *tls.ConnectionState, error) {
		c := &http.Client{Timeout: 20 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: roots}, ForceAttemptHTTP2: true}}
		r, err := c.Post(url+path, "text/plain", strings.NewReader(body))
		if err != nil {
			return nil, nil, err
		}
		defer r.Body.Close()
		out, err := io.ReadAll(r.Body)
		return out, r.TLS, err
	}
	body := strings.Repeat("what goes in comes out. ", 5000)
	out, state, err := get(pool, "/echo", body)
	if err != nil || string(out) != body {
		fail("%d bytes, %v", len(out), err)
	}
	if !bytes.Equal(state.PeerCertificates[0].Raw, own.Raw) || state.Version != tls.VersionTLS13 {
		fail("another certificate, or not TLS 1.3")
	}
	if _, _, err := get(x509.NewCertPool(), "/", ""); err == nil {
		fail("a certificate that nobody trusts was accepted")
	}
	fmt.Printf("%d bytes there and back, %s, %s; without the file it refuses\n", len(out), tls.VersionName(state.Version), tls.CipherSuiteName(state.CipherSuite))
}

func get(url, file string) {
	b, err := os.ReadFile(file)
	if err != nil {
		fail("%v", err)
	}
	pool := x509.NewCertPool()
	pool.AppendCertsFromPEM(b)
	c := &http.Client{Timeout: 60 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: pool}}}
	r, err := c.Get(url)
	if err != nil {
		fail("%v", err)
	}
	defer r.Body.Close()
	if _, err := io.Copy(os.Stdout, r.Body); err != nil {
		fail("%v", err)
	}
}

func main() {
	switch {
	case len(os.Args) == 2 && os.Args[1] == "signatures":
		signatures()
	case len(os.Args) == 4 && os.Args[1] == "https":
		https(os.Args[2], os.Args[3])
	case len(os.Args) == 4 && os.Args[1] == "get":
		get(os.Args[2], os.Args[3])
	default:
		os.Exit(2)
	}
}
