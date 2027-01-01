//go:build !nostart

package main

// The one way from tie to a server that tie start made.  The token and a question go to a server only once it has shown what it is,
// bothErrs only over a connection to the key that it showed.  Nothing else in this program sends them (tests/security/source.py).

import (
	"context"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"llm-asm/server/internal/start"
)

// proved is a server that has shown what it has to.  Its key comes from the check itself, never from a file: what a check
// writes, also one that failed, is for people and for later.
type proved struct {
	s   *start.Server
	ok  bool
	key []byte // TLSKeyDigest; nil: the image has no HTTPS, which the user has accepted (--plain-http)
}

var errNotProved = errors.New("this server hasn't shown what it is, so it gets neither the token nor a question")

func (p *proved) may() error {
	if p == nil || !p.ok || p.s == nil || p.s.Encrypted() != (len(p.key) == sha256.Size) {
		return errNotProved
	}
	return nil
}

// ask sends a question, and gives the answer and the server's certificate.
func (p *proved) ask(ctx context.Context, body []byte) ([]byte, *x509.Certificate, error) {
	if err := p.may(); err != nil {
		return nil, nil, err
	}
	cl := newClient(true)
	cl.peer = p.key // another key gets nothing
	cl.plain = p.key == nil
	got, err := cl.requestContext(ctx, "POST", serverURL(p.s)+"/v1/chat/completions", p.s.Token, body)
	return got, cl.cert, err
}

// token is for the check of an answer: evidence for a receipt isn't given to strangers.
func (p *proved) token() (string, error) {
	if err := p.may(); err != nil {
		return "", err
	}
	return p.s.Token, nil
}

// curlConf writes what curl needs for this server, with its key when it has TLS.
func (p *proved) curlConf(dir string) (string, error) {
	if err := p.may(); err != nil {
		return "", err
	}
	conf := filepath.Join(dir, "curl.conf")
	text := fmt.Sprintf("# for curl -K (check of %s)\nheader = \"Authorization: Bearer %s\"\nheader = \"Content-Type: application/json\"\n", time.Now().Format("2006-01-02 15:04"), p.s.Token)
	if p.key != nil {
		text += fmt.Sprintf("# no CA signed the certificate; the key is the checked server's\ninsecure\npinnedpubkey = \"sha256//%s\"\n", base64.StdEncoding.EncodeToString(p.key))
	}
	return conf, os.WriteFile(conf, []byte(text), 0o600)
}

// ownFolder makes a folder that no other check has, also one of the same second.
func ownFolder(path string) (string, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", err
	}
	for i := 1; ; i++ {
		p := path
		if i > 1 {
			p += "-" + strconv.Itoa(i)
		}
		if err := os.Mkdir(p, 0o700); !errors.Is(err, os.ErrExist) || i == 1000 {
			return p, err
		}
	}
}
