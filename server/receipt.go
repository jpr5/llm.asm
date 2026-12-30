package main

// Replay receipts (docs/RECEIPTS.md): "receipt": true in a chat request adds
// a record to the answer that holds what it takes to produce the answer again
// and to check it: fingerprints of the model file, the request, the prompt's
// and the reply's token ids, and the settings as used. It proves that
// the answer follows from its input, not who made it or when. Exact mode only,
// since a fast mode's answer differs between chips. A server that attests
// (attest.go) signs it with a key its evidence names; every other server's
// receipts are unsigned.
//
// The bare-metal images write the same unsigned record (platform/receipt.asm and .s):
// the same keys in the same order, no blanks, the same numbers.

import (
	"bytes"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"hash"
	"io"
	"net/http"
	"os"
	"runtime/debug"
	"strings"
	"sync"
	"time"

	"llm-asm/server/internal/decimal"
)

const receiptSpec = "replay-receipt/0"

// exactVersion is the version of the exact-mode arithmetic (docs/EXACT.md,
// "Version"), which every build reads: 0.N, a count, until the final release and
// a whole number from it on; tests/exact/versions ties it
// to the golden suite.
//
//go:embed exact.version
var exactVersion string

func arithmeticVersion() string { return "tie-exact/" + strings.TrimSpace(exactVersion) }

// maxReceiptSeed: the seeds the server picks itself stay below 2^53, which
// every JSON reader keeps exactly.
const maxReceiptSeed = 1<<53 - 1

type receiptModel struct {
	Name   string `json:"name"`
	SHA256 string `json:"sha256"`
	PLE    string `json:"ple_sha256,omitempty"` // a Qwen4 model's second file
}

type receiptEngine struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	Commit  string `json:"commit"`
}

type receiptDigest struct {
	SHA256 string `json:"sha256"`
}

type receiptTokens struct {
	SHA256 string `json:"sha256"`
	Tokens uint64 `json:"tokens"`
}

type receiptSettings struct {
	Temperature json.Number `json:"temperature"`
	TopP        json.Number `json:"top_p"`
	Seed        int64       `json:"seed"`
	MaxTokens   uint32      `json:"max_tokens"`
	Thinking    bool        `json:"thinking"`
	Effort      string      `json:"reasoning_effort,omitempty"` // models whose template has one
	Date        string      `json:"prompt_date,omitempty"`      // models whose prompt carries the date
	Context     uint32      `json:"context"`
	KV          string      `json:"kv"`
}

type receiptOutput struct {
	SHA256       string `json:"sha256"`
	Tokens       uint64 `json:"tokens"`
	FinishReason string `json:"finish_reason"`
	Text         string `json:"text_sha256"`                // of message.content's UTF-8; receipts up to v0.8.6 have none
	Stop         string `json:"stop_sha256,omitempty"`      // of the request's stop text that ended the answer
	Reasoning    string `json:"reasoning_sha256,omitempty"` // of message.reasoning_content's, and
	Calls        string `json:"calls_sha256,omitempty"`     // of message.tool_calls (toolRun.fingerprints); an answer without them has none
}

type receipt struct {
	Spec       string          `json:"spec"`
	Model      receiptModel    `json:"model"`
	Engine     receiptEngine   `json:"engine"`
	Arithmetic string          `json:"arithmetic"`
	Mode       string          `json:"mode"`
	Input      receiptDigest   `json:"input"`
	Prompt     receiptTokens   `json:"prompt"`
	Settings   receiptSettings `json:"settings"`
	Output     receiptOutput   `json:"output"`
	Created    int64           `json:"created"`
}

// tokenHash is the SHA-256 of a token sequence: each id as a u32,
// little-endian, one after the other.
type tokenHash struct {
	h hash.Hash
	n uint64
}

func newTokenHash() *tokenHash { return &tokenHash{h: sha256.New()} }

func (t *tokenHash) add(id uint32) {
	var b [4]byte
	binary.LittleEndian.PutUint32(b[:], id)
	t.h.Write(b[:])
	t.n++
}

func (t *tokenHash) sum() receiptTokens {
	return receiptTokens{SHA256: hex.EncodeToString(t.h.Sum(nil)), Tokens: t.n}
}

// float32Number is a float32 setting in the fewest digits that give it back.
func float32Number(f float32) json.Number {
	return json.Number(decimal.Format(float64(f), 'g', 32))
}

// receiptRun collects one answer's facts while the engine works on it.
type receiptRun struct {
	r              receipt
	att            *attDevice // signs the receipt; nil: this server does not attest
	prompt, output *tokenHash
	words          hash.Hash // the text as the client gets it
}

// receiptFacts are those of the server: the same in every receipt.
type receiptFacts struct {
	once   sync.Once
	done   chan struct{} // closed when the files are hashed
	wait   chan struct{} // places for requests that wait for it
	err    error
	model  receiptModel
	engine receiptEngine
	kv     string
	files  []modelFile // the model's files as they were at start
}

type modelFile struct {
	path string
	st   os.FileInfo
}

var errModelChanged = errors.New("the model file has changed since the server started, so there is no fingerprint of the one the engine loaded; restart the server")

// statModel notes the model's files. main calls it before the engine opens them.
func statModel(cfg Config) []modelFile {
	var files []modelFile
	for _, p := range []string{cfg.ModelPath, cfg.PLEPath} {
		if p != "" {
			st, _ := os.Stat(p) // nil: no receipts (unchanged)
			files = append(files, modelFile{p, st})
		}
	}
	return files
}

func newReceiptFacts(cfg Config) *receiptFacts {
	f := &receiptFacts{kv: kvMode(cfg.EngineArgs), files: cfg.modelFiles, done: make(chan struct{}), wait: make(chan struct{}, receiptWaiters)}
	if f.files == nil {
		f.files = statModel(cfg)
	}
	return f
}

// unchanged: now is the file seen at start: the same device and inode, size
// and modification time.
func (m modelFile) unchanged(now os.FileInfo) bool {
	return m.st != nil && os.SameFile(m.st, now) && m.st.Size() == now.Size() && m.st.ModTime().Equal(now.ModTime())
}

// kvMode is the KV cache's number format in exact mode: --kv, or 32-bit floats.
func kvMode(engineArgs string) string {
	kv := "f32"
	f := strings.Fields(engineArgs)
	for i, a := range f {
		if a == "--kv" && i+1 < len(f) {
			kv = f[i+1]
		}
	}
	return kv
}

// receiptWaiters: requests that may wait for the model file to be hashed; more
// are answered 503.
const receiptWaiters = 4

var errReceiptBusy = errors.New("the model file is being read for its fingerprint and other requests wait for that; retry later")

// receiptLoad is the server's facts, worked out at the first receipt: the
// model file is read and hashed then, not at start, so a server nobody asks
// for a receipt pays nothing. That takes minutes for a large model. A request that
// waits for it hands back its admission place (admitted), so that requests
// without a receipt go on, and waits no longer than ctx. The files are looked
// at again for every receipt: an engine that was restarted has loaded what the
// path holds now.
func (s *Server) receiptLoad(ctx context.Context, admitted func()) (*receiptFacts, error) {
	f := s.receipts
	f.once.Do(func() { go s.receiptHash() })
	select {
	case <-f.done:
	default:
		select {
		case f.wait <- struct{}{}:
			defer func() { <-f.wait }()
		default:
			return nil, errReceiptBusy
		}
		admitted()
		select {
		case <-f.done:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	if f.err != nil {
		return nil, f.err
	}
	for _, m := range f.files {
		if now, err := os.Stat(m.path); err != nil || !m.unchanged(now) {
			return nil, errModelChanged
		}
	}
	return f, nil
}

// receiptHash works the facts out, once.
func (s *Server) receiptHash() {
	f := s.receipts
	defer close(f.done)
	t0 := time.Now()
	f.engine = engineIdentity(s.build)
	f.model.Name = s.cfg.ModelName
	sums := []*string{&f.model.SHA256, &f.model.PLE}
	for i, m := range f.files {
		if *sums[i], f.err = m.hash(); f.err != nil {
			return
		}
	}
	s.log.Info("receipts: model file hashed", "sha256", f.model.SHA256, "ms", time.Since(t0).Milliseconds())
}

func (m modelFile) hash() (string, error) {
	file, err := os.Open(m.path)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if now, err := file.Stat(); err != nil || !m.unchanged(now) {
		return "", errModelChanged
	}
	h := sha256.New()
	if _, err := io.CopyBuffer(struct{ io.Writer }{h}, struct{ io.Reader }{file}, make([]byte, 1<<20)); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// engineIdentity: version and commit from the image's build manifest, else
// the commit Go stamped into the binary, else "unknown".
func engineIdentity(manifest []byte) receiptEngine {
	e := receiptEngine{Name: "tie", Version: "unknown", Commit: "unknown"}
	var m struct {
		Engine struct{ Version, Revision string }
	}
	if manifest != nil && json.Unmarshal(manifest, &m) == nil {
		if m.Engine.Version != "" {
			e.Version = m.Engine.Version
		}
		if m.Engine.Revision != "" {
			e.Commit = m.Engine.Revision
			return e
		}
	}
	if bi, ok := debug.ReadBuildInfo(); ok {
		dirty := ""
		for _, s := range bi.Settings {
			switch {
			case s.Key == "vcs.revision":
				e.Commit = s.Value
			case s.Key == "vcs.modified" && s.Value == "true":
				dirty = "-dirty"
			}
		}
		if e.Commit != "unknown" {
			e.Commit += dirty
		}
	}
	return e
}

// receiptMode refuses a receipt outside exact mode.
func (s *Server) receiptMode() *apiError {
	if m := s.cfg.PromptMode; m != "" && m != "exact" {
		return badRequest("receipt", "receipt_unavailable",
			"receipts need exact mode: this server runs in %s mode, whose answers differ between chips (start it with TIE_EXACT=1)", m)
	}
	return nil
}

var errNoPromptIDs = &apiError{http.StatusBadRequest, "invalid_request_error", "receipt_unavailable", "receipt",
	"receipts are not supported by this engine"}

// receiptReady is receiptLoad with the answer for a request that can't have its receipt.
func (s *Server) receiptReady(ctx context.Context, admitted func()) (*receiptFacts, *apiError) {
	f, err := s.receiptLoad(ctx, admitted)
	switch {
	case errors.Is(err, errReceiptBusy):
		return nil, &apiError{http.StatusServiceUnavailable, "server_error", "receipt_not_ready", "receipt", err.Error()}
	case errors.Is(err, context.DeadlineExceeded):
		return nil, &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "receipt", "timed out while the model file was read for its fingerprint; retry later"}
	case errors.Is(err, context.Canceled):
		return nil, errShuttingDown // or the client is gone
	case err != nil:
		s.log.Error("receipts: no model fingerprint", "err", err)
		msg := "the model file could not be read for its fingerprint"
		if errors.Is(err, errModelChanged) {
			msg = err.Error()
		}
		return nil, &apiError{http.StatusInternalServerError, "server_error", "receipt_failed", "receipt", msg}
	}
	return f, nil
}

// startReceipt prepares a receipt for a parsed request: raw is the body as
// received. The engine is asked for the prompt's token ids.
func (s *Server) startReceipt(ctx context.Context, admitted func(), raw []byte, p *parsedChat) (*receiptRun, *apiError) {
	f, e := s.receiptReady(ctx, admitted)
	if e != nil {
		return nil, e
	}
	in := sha256.Sum256(raw)
	g := &p.gen
	rr := &receiptRun{att: s.att, prompt: newTokenHash(), output: newTokenHash(), words: sha256.New(), r: receipt{
		Spec: receiptSpec, Model: f.model, Engine: f.engine, Arithmetic: arithmeticVersion(), Mode: "exact",
		Input: receiptDigest{hex.EncodeToString(in[:])},
		Settings: receiptSettings{Temperature: float32Number(g.Temperature), TopP: float32Number(g.TopP),
			Seed: int64(g.Seed), MaxTokens: g.MaxTokens, Thinking: g.Think, Effort: p.effort, Date: p.date,
			Context: s.eng.Info().MaxSeq, KV: f.kv},
	}}
	g.OnPrompt = func(ids []uint32) {
		for _, id := range ids {
			rr.prompt.add(id)
		}
	}
	return rr, nil
}

// token counts one generated token (nil: no receipt asked for).
func (rr *receiptRun) token(id uint32) {
	if rr != nil {
		rr.output.add(id)
	}
}

// text adds a piece of the answer's text, as it goes to the client.
func (rr *receiptRun) text(s string) {
	if rr != nil {
		io.WriteString(rr.words, s)
	}
}

// complete: the engine reported the whole prompt it read.
func (rr *receiptRun) complete(d *Done) bool { return rr.prompt.n == uint64(d.NPrompt) }

// finish is the receipt's bytes, signed on a server that attests.
func (rr *receiptRun) finish(created int64, reason string, stop *stopRun, tools *toolRun) json.RawMessage {
	rr.r.Prompt = rr.prompt.sum()
	o := rr.output.sum()
	reasoning, calls := tools.fingerprints()
	rr.r.Output = receiptOutput{SHA256: o.SHA256, Tokens: o.Tokens, FinishReason: reason,
		Text: hex.EncodeToString(rr.words.Sum(nil)), Reasoning: reasoning, Calls: calls}
	if stop.err() != nil {
		h := sha256.Sum256([]byte(stop.hit))
		rr.r.Output.Stop = hex.EncodeToString(h[:])
	}
	rr.r.Created = created
	return receiptBytes(rr.att, rr.r)
}

// receiptBytes is a receipt as it goes out, signed by a server that attests (att).
func receiptBytes(att *attDevice, r any) json.RawMessage {
	var b bytes.Buffer
	if err := json.NewEncoder(&b).Encode(r); err != nil {
		return json.RawMessage("null")
	}
	out := bytes.TrimSpace(b.Bytes())
	if att != nil {
		out = att.SignReceipt(out)
	}
	return out
}

// receiptRefused: the engine does not know the flag that asks for the
// prompt's ids (the Metal engine up to v0.8.6), which it reports as a bad field without
// saying which. An engine that names its reason (the GPU engine on logprobs, a
// chat with an embedding model) refuses something else.
func receiptRefused(rr *receiptRun, err error) bool {
	var ee *EngineError
	return rr != nil && errors.As(err, &ee) && ee.Code == errField && (ee.Msg == "invalid request field" || ee.Msg == "unknown flags")
}
