//go:build !splitting || gpu

package main

// A server without the module that runs one model on several machines (split.go): every image that isn't built with it, and the
// GPU containers, whose engine doesn't split a model.  A setting for it stops the start (checkSplit), so nothing here is ever called.

import (
	"errors"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
)

const splitBuilt = false

func (s *Split) check(*Config) error { return errors.ErrUnsupported }

func (s *Split) joiner(Config, *slog.Logger) (*splitJoin, error) { return nil, errors.ErrUnsupported }

type splitGroup struct{}

type splitJoin struct{ follows bool }

func (j *splitJoin) close() {}

func (j *splitJoin) start(<-chan struct{}, *exec.Cmd, *os.File, func() error) (*splitGroup, error) {
	return nil, errors.ErrUnsupported
}

func (j *splitJoin) watch(*splitGroup, *workerProc, func()) {}

func (p *workerProc) drain() {}

func followHandler(Config, *Supervisor) http.Handler { return http.NotFoundHandler() }
