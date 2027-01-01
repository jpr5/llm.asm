package main

// What the engine read of the model's second files, the PLE table (ple.go) and the guessing layer (mtp.go), as it says itself in READY's
// feature word (shared/file_rules.inc). An engine can start without the layer: guessing is off, or the card has no room for it. Then a
// receipt that named the file would say something that isn't so. So receipts and /v1/models say "used", with the file's hash, or
// "not used: " and why, without one.

import (
	"context"
	"math/bits"
	"slices"
	"sync"
	"time"
)

// filesRead: READY's feature word, of which four bits a file are read here
type filesRead uint32

const (
	fileUsed    = "used"
	fileNotUsed = "not used: "
)

// whyNotRead, by the numbers FR_ of shared/file_rules.inc
var whyNotRead = map[uint32]string{
	2: "guessing is off",
	3: "this engine can't guess with it, with this model and these settings",
	4: "the GPU doesn't start the model together with it",
	5: "the model has nothing that reads it",
}

// says: "used", "not used: " and why, or "" where the engine says nothing of the file. first is the lowest of its bits
func (f filesRead) says(first uint32) string {
	switch n := uint32(f) >> bits.TrailingZeros32(first) & 15; n {
	case 0:
		return ""
	case 1:
		return fileUsed
	default:
		if why := whyNotRead[n]; why != "" {
			return fileNotUsed + why
		}
		return fileNotUsed + "the engine gives a reason that this server doesn't know"
	}
}

// besideModel: the model's second files, in a receipt's "model" and in the card of /v1/models. Where the state isn't "used" there is no hash
type besideModel struct {
	PLE      string `json:"ple_sha256,omitempty"` // a Qwen4 model's PLE table
	PLEState string `json:"ple,omitempty"`
	MTP      string `json:"mtp_sha256,omitempty"` // the file with its guessing layer, if that is one of its own
	MTPState string `json:"mtp,omitempty"`
}

// beside says it of the files that the settings name; sum gives a file's hash. Without its table a model doesn't start, so an engine that
// takes one and says nothing has read it. The layer it can leave out: one that says nothing isn't said to have used it.
func (c *Config) beside(f filesRead, sum func(path string) string) besideModel {
	var b besideModel
	if c.PLEPath != "" {
		if b.PLEState = f.says(readyTable); b.PLEState == "" || b.PLEState == fileUsed {
			b.PLE = sum(c.PLEPath)
		}
	}
	switch {
	case c.MTPPath != "":
		if b.MTPState = f.says(readyLayer); b.MTPState == "" {
			b.MTPState = fileNotUsed + "the engine doesn't say that it read it"
		}
		if b.MTPState == fileUsed {
			b.MTP = sum(c.MTPPath)
		}
	case c.layerGone:
		b.MTPState = fileNotUsed + "the server started without it, as it couldn't be downloaded"
	}
	return b
}

// onceSum is a file's hash, worked out once, whoever asks first
type onceSum struct {
	once sync.Once
	done chan struct{}
	sum  string
	err  error
}

// start begins it; it is there when done is closed
func (m modelFile) start() *onceSum {
	m.sum.once.Do(func() {
		go func() {
			defer close(m.sum.done)
			m.sum.sum, m.sum.err = m.hash()
		}()
	})
	return m.sum
}

// cardSumWait: how long an answer of /v1/models waits for the layer's hash. After that it goes out without, and a later one has it
const cardSumWait = 5 * time.Second

// cardFiles puts the model's second files into its card in /v1/models. A hash is there when it is known: the guessing layer's (2 GB at most) is
// worked out for the first one who asks. A PLE table is as large as a model: the first receipt reads it, and not a look at the card.
func (s *Server) cardFiles(ctx context.Context, card map[string]any) {
	info := s.eng.Info()
	if info.MaxSeq == 0 { // (no engine has been ready yet)
		return
	}
	b := s.cfg.beside(filesRead(info.Features), func(path string) string {
		i := slices.IndexFunc(s.cfg.modelFiles, func(m modelFile) bool { return m.path == path })
		if i < 0 {
			return ""
		}
		m, wait := s.cfg.modelFiles[i], time.Duration(0)
		if path == s.cfg.MTPPath {
			m.start()
			wait = cardSumWait
		}
		return m.sum.within(ctx, wait)
	})
	for k, v := range map[string]string{"ple": b.PLEState, "ple_sha256": b.PLE, "mtp": b.MTPState, "mtp_sha256": b.MTP} {
		if v != "" {
			card[k] = v
		}
	}
}

// within: the hash, if it is there by then, or ""
func (f *onceSum) within(ctx context.Context, wait time.Duration) string {
	t := time.NewTimer(wait)
	defer t.Stop()
	select {
	case <-f.done:
	case <-ctx.Done():
	case <-t.C:
	}
	select {
	case <-f.done:
		return f.sum
	default:
		return ""
	}
}
