package imagebuild

// What a server elsewhere sends has an end: a file has the size that was said before, for which there is room, and a server that
// falls silent in the middle is given up.  (How much of a small answer is read, each reader says itself.)

import (
	"context"
	"errors"
	"io"
	"net/http"
	"time"

	"llm-asm/server/internal/access"
)

var quiet = 2 * time.Minute // without a byte

var errQuiet = errors.New("nothing more came for two minutes")

// ending gives up an answer that stops in the middle.
type ending struct{ http.RoundTripper }

func (e ending) RoundTrip(r *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithCancelCause(r.Context())
	resp, err := e.RoundTripper.RoundTrip(r.WithContext(ctx))
	if err != nil {
		cancel(nil)
		return nil, err
	}
	resp.Body = &endingBody{resp.Body, ctx, cancel, time.AfterFunc(quiet, func() { cancel(errQuiet) })}
	return resp, nil
}

type endingBody struct {
	io.ReadCloser
	ctx    context.Context
	cancel context.CancelCauseFunc
	timer  *time.Timer
}

func (b *endingBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if n > 0 {
		b.timer.Reset(quiet)
	}
	if err != nil && err != io.EOF && context.Cause(b.ctx) == errQuiet {
		err = errQuiet
	}
	return n, err
}

func (b *endingBody) Close() error {
	b.timer.Stop()
	defer b.cancel(nil)
	return b.ReadCloser.Close()
}

// fileOf is the file that resp has, to be written into dir. net/http gives no more of it than the length that was said.
func fileOf(resp *http.Response, dir string) (io.Reader, error) {
	if resp.ContentLength < 0 {
		return nil, errors.New("the server doesn't say how large the file is")
	}
	if free, err := access.Free(dir); err == nil && resp.ContentLength > free {
		return nil, refuse("the file has %.1f GB, and there is room for %.1f GB in %s", float64(resp.ContentLength)/1e9, float64(free)/1e9, dir)
	}
	return resp.Body, nil
}
