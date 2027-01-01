//go:build splitting && !gpu

package main

// One model on several machines (TIE_SPLIT; docs/MODELS.md). Every machine runs this server with the same model
// and the same settings. Machine 1 answers requests; the others give their engines the frames that machine
// 1's engine gets (internal/splitnet), and answer /healthz and /readyz alone.
//
// This is a module: a server has it when it's built with -tags splitting (make SPLITTING=1, tie build --splitting), and split_off.go
// without it.  With it, nothing here runs until TIE_SPLIT is given.

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/splitnet"
)

const splitBuilt = true

// check settles the settings, and those of others that a split model can't have.
func (s *Split) check(c *Config) (err error) {
	if !s.on() {
		if s.At != "" || s.Listen != "" || s.SecretFile != "" {
			return errors.New("TIE_SPLIT_AT, TIE_SPLIT_LISTEN and TIE_SPLIT_SECRET_FILE are for a model on several machines, and TIE_SPLIT=P/N isn't given")
		}
		return nil
	}
	if s.me, s.n, s.At, err = splitnet.Parse(s.Place, s.At); err != nil {
		return fmt.Errorf("TIE_SPLIT, TIE_SPLIT_AT: %w", err)
	}
	if s.SecretFile == "" {
		return errors.New("TIE_SPLIT needs TIE_SPLIT_SECRET_FILE: the machines know each other by a secret, 32 random bytes or more in a file that all of them have")
	}
	if s.secret, err = splitnet.Secret(s.SecretFile); err != nil {
		return fmt.Errorf("TIE_SPLIT_SECRET_FILE: %w", err)
	}
	for _, x := range []struct {
		not  bool
		what string
	}{
		{c.Workers > 1, "TIE_WORKERS above 1"},
		{c.DraftModel != "", "a draft model"},
		{c.Attest, "TIE_ATTEST=1: the evidence would name one machine, and several compute"},
		{strings.HasPrefix(filepath.Base(c.EnginePath), "tie-"), "the engine " + c.EnginePath + ": only the CPU engines split a model"},
		{slices.ContainsFunc(strings.Fields(c.EngineArgs), func(a string) bool { return strings.HasPrefix(a, "--split") }), "--split in TIE_ENGINE_ARGS: the server gives that to the engine"},
	} {
		if x.not {
			return errors.New("a model on several machines (TIE_SPLIT) can't have " + x.what)
		}
	}
	c.AttestTry = false
	return nil
}

// same: what every machine has to say alike. The engines compare the shape, the context and the mode once more.
func (s *Split) same(c Config, sum []byte, engine string) []string {
	argv := engineArgvModel(c, "MODEL", 0)[len(strings.Fields(c.EngineRun))+1:]
	if i := slices.Index(argv, "-t"); i >= 0 {
		argv = slices.Delete(argv, i, i+2)
	}
	kv := []string{"kind of processor", runtime.GOARCH, "engine (SHA-256)", engine, "model (SHA-256)", hex.EncodeToString(sum), "engine's settings", strings.Join(argv, " ")}
	if c.PLEPath != "" {
		kv = append(kv, "n-gram table (SHA-256)", hex.EncodeToString(c.sums[c.PLEPath]))
	}
	if c.MTPPath != "" {
		kv = append(kv, "guessing layer (SHA-256)", hex.EncodeToString(c.sums[c.MTPPath]))
	}
	if p := c.steerPlan(); p != nil {
		kv = append(kv, "steering (SHA-256)", fmt.Sprintf("%x", sha256.Sum256(p)))
	}
	return splitnet.Same(kv...)
}

// joiner makes the machine's end of the groups, and what a start of the engine asks for one.
func (s *Split) joiner(c Config, log *slog.Logger) (*splitJoin, error) {
	sum, err := c.modelSum(c.ModelPath)
	if err != nil || sum == nil {
		return nil, fmt.Errorf("the model's SHA-256: %v", err)
	}
	engine, err := fileSum(c.EnginePath) // two versions would not be out of step at once, nor say why
	if err != nil {
		return nil, fmt.Errorf("the engine's SHA-256: %w", err)
	}
	n, err := splitnet.Open(splitnet.Config{Me: s.me, N: s.n, At: s.At, Listen: s.Listen, Secret: s.secret, Same: s.same(c, sum, engine), Log: log})
	clear(s.secret)
	s.secret = nil
	if err != nil {
		return nil, err
	}
	return &splitJoin{net: n, model: hex.EncodeToString(sum), follows: s.me > 0}, nil
}

func fileSum(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

type splitGroup = splitnet.Group

type splitJoin struct {
	net     *splitnet.Net
	model   string
	follows bool // its frames come from machine 1, and nobody here reads the answers
}

func (j *splitJoin) close() { j.net.Close() }

// start waits for the other machines, gives cmd its sockets and arguments, and starts it. in is where the server
// writes frames; it is taken over.
func (j *splitJoin) start(stop <-chan struct{}, cmd *exec.Cmd, in *os.File, start func() error) (*splitnet.Group, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		select {
		case <-stop:
			cancel()
		case <-ctx.Done():
		}
	}()
	g, err := j.net.Join(ctx)
	if err != nil {
		return nil, err
	}
	r, w, err := os.Pipe()
	if err != nil {
		g.Close()
		return nil, err
	}
	defer r.Close()
	cmd.Args = append(cmd.Args, "--split", g.Arg(3+len(cmd.ExtraFiles)), "--split-model", j.model)
	cmd.ExtraFiles = append(cmd.ExtraFiles, g.Files()...)
	cmd.Stdin = r
	if err := start(); err != nil {
		w.Close()
		g.Close()
		return nil, err
	}
	g.Started()
	g.Frames(in, w)
	return g, nil
}

// watch ends an engine whose group has ended, and the group when the engine has. over: it takes no more requests.
func (j *splitJoin) watch(g *splitnet.Group, p *workerProc, over func()) {
	defer g.Close()
	select {
	case <-p.exited:
		if j.follows { // what its engine said is why machine 1's can't go on
			g.Leave(p.lastWords())
		}
		return
	case <-g.Broken():
	}
	over()
	if err := g.Why(); err != nil {
		p.log.Warn("split: the group has ended", "err", err)
	}
	select { // in a product it finds that out and says so
	case <-p.exited:
	case <-time.After(2 * time.Second):
		p.kill()
	}
}

// lastWords is why the engine ended, as it said itself; "" where it was told to.
func (p *workerProc) lastWords() string {
	if p.killed.Load() || p.status.Exited() && p.status.ExitStatus() == 0 {
		return ""
	}
	select {
	case <-p.quiet:
	case <-time.After(time.Second):
	}
	if l := p.said.Load(); l != nil && strings.HasPrefix(*l, "error: ") {
		return *l
	}
	return "its engine ended with " + describe(p.status)
}

// drain reads what the engine of a machine that follows says: machine 1's says the same.
func (p *workerProc) drain() {
	for f := range p.frames {
		p.room.give(f)
	}
}

// followHandler is all that a machine that follows answers.
func followHandler(c Config, sup *Supervisor) http.Handler {
	mux := http.NewServeMux()
	say := func(status int, text string) http.HandlerFunc {
		return func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/plain; charset=utf-8")
			w.WriteHeader(status)
			fmt.Fprintln(w, text)
		}
	}
	mux.Handle("GET /healthz", say(http.StatusOK, "ok"))
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, r *http.Request) {
		if sup.Ready() {
			say(http.StatusOK, "ready")(w, r)
			return
		}
		say(http.StatusServiceUnavailable, "waiting for the other machines")(w, r)
	})
	mux.Handle("/", say(http.StatusMisdirectedRequest, fmt.Sprintf("this is machine %d of %d of one model: machine 1 answers requests", c.Split.me+1, c.Split.n)))
	return mux
}
