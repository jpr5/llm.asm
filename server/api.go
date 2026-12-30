package main

// HTTP API: OpenAI-compatible chat completions (the subset that maps onto the
// engine), model list, health, readiness and metrics.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"os"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"llm-asm/server/internal/decimal"
)

type Server struct {
	cfg      Config
	eng      Engine
	queue    *Queue
	metrics  *Metrics
	log      *slog.Logger
	started  time.Time
	draining atomic.Bool
	kev      *KevHead      // pointer head of a Kev model (-kev-head); nil: no /v1/systemone
	build    []byte        // build manifest (-build-manifest); nil: GET /v1/build answers 404
	pending  *places       // for requests being read and parsed (admit.go)
	answers  *answerBudget // the memory answers take (budget.go)
	outputs  outputs       // answers of the routes that need no engine (connlimit.go)
	embedDim atomic.Int64  // values of the last embedding; 0: none yet
	receipts *receiptFacts // what every receipt says about this server (receipt.go)
	evidence turns         // whose turn it is for evidence (auth.go)
	att      *attDevice    // measurements and keys (attest.go); nil: GET /v1/attestation answers 404
	noProof  string        // why att is nil, for whoever asks for evidence
}

func NewServer(cfg Config, eng Engine, log *slog.Logger) *Server {
	slots := 1
	if p, ok := eng.(interface{ Slots() int }); ok {
		slots = p.Slots()
	}
	s := &Server{cfg: cfg, eng: eng, queue: NewQueueSlots(cfg.QueueSize, slots), metrics: NewMetrics(), log: log, started: time.Now(),
		pending: newPlaces(pendingLimit(cfg), cfg.QueueSize), receipts: newReceiptFacts(cfg), evidence: newTurns(evidenceWaiting)}
	if cfg.AnswerMemory == 0 {
		cfg.AnswerMemory = answerMemory(cgroupMemFiles)
	}
	s.answers = newAnswerBudget(cfg.AnswerMemory)
	if cfg.QueueTimeout <= 0 {
		s.queue.yieldAfter = 0 // REQUEST_TIMEOUT is the operator's: nothing ends before it
	}
	if c, ok := eng.(interface{ Capacity() int }); ok {
		s.queue.capacity = c.Capacity
	}
	if n, ok := eng.(interface{ OnChange(func()) }); ok {
		n.OnChange(s.queue.Kick)
	}
	s.metrics.InFlight = s.queue.InFlight
	s.metrics.QueueDepth = s.queue.Depth
	s.metrics.EngineUp = eng.Ready
	s.metrics.PromptMode = cfg.PromptMode
	s.metrics.ModelCheck = cfg.ModelCheck
	if b, ok := eng.(interface{ SlotsBusy() int }); ok {
		s.metrics.SlotsBusy = b.SlotsBusy
	}
	if u, ok := eng.(interface{ UseMetrics(*Metrics) }); ok {
		u.UseMetrics(s.metrics)
	}
	if p, ok := eng.(*Pool); ok {
		s.metrics.Workers = p.Slots()
		s.metrics.WorkersUp = p.Up
	}
	s.metrics.Restarts = func() uint64 {
		if r, ok := eng.(interface{ Restarts() uint64 }); ok {
			return r.Restarts()
		}
		return 0
	}
	return s
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.whenReady(s.admit(s.handleChat, s.busyAPI), s.loadingAPI)(w, r)
	})
	mux.HandleFunc("/v1/decide", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.whenReady(s.admit(s.handleDecide, s.busyAPI), s.loadingAPI)(w, r)
	})
	mux.HandleFunc("/v1/systemone", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.whenReady(s.admit(s.handleSystemOne, s.busyKev), s.loadingKev)(w, r)
	})
	mux.HandleFunc("/v1/embeddings", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.whenReady(s.admit(s.handleEmbeddings, s.busyAPI), s.loadingAPI)(w, r)
	})
	mux.HandleFunc("/v1/rerank", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", "POST")
			writeError(w, http.StatusMethodNotAllowed, "invalid_request_error", "method_not_allowed", "", "use POST")
			return
		}
		s.whenReady(s.admit(s.handleRerank, s.busyAPI), s.loadingAPI)(w, r)
	})
	mux.HandleFunc("GET /v1/models", s.output(s.handleModels))
	mux.HandleFunc("GET /v1/build", s.output(s.handleBuild))
	mux.HandleFunc("GET /v1/attestation", s.output(s.handleAttestation))
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, "ok\n")
	})
	mux.HandleFunc("GET /readyz", s.handleReady)
	mux.HandleFunc("GET /metrics", s.output(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
		s.metrics.Write(w)
	}))
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		writeError(w, http.StatusNotFound, "invalid_request_error", "not_found", "", "unknown path "+r.URL.Path)
	})
	var h http.Handler = mux
	if s.cfg.APIKey != "" {
		var open *evidenceLimit
		if s.cfg.AttestOpen {
			open = &evidenceLimit{}
		}
		h = requireAPIKey(s.cfg.APIKey, open, h)
	}
	if s.cfg.TLSClientCA != "" {
		h = requireClientCert(h)
	}
	return s.logRequests(h)
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	switch {
	case s.draining.Load():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "shutting down\n")
	case !s.eng.Ready():
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, "engine not ready\n")
	default:
		io.WriteString(w, "ready\n")
	}
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	out := map[string]any{
		"object": "list",
		"data": []map[string]any{{
			"id": s.cfg.ModelName, "object": "model", "created": s.started.Unix(), "owned_by": "llm.asm",
			"context_length": s.eng.Info().MaxSeq, "max_model_len": s.eng.Info().MaxSeq,
		}},
	}
	if h := s.kev; h != nil { // the list in the shape of Kev's server: both names answer /v1/systemone
		out["models"] = h.cards()
	}
	writeJSON(w, http.StatusOK, out)
}

// ------------------------------------------------------------ request log --

type logInfo struct {
	promptTokens, genTokens int
	stop                    string
	queueWait               time.Duration
	stream                  bool
	errCode                 string
	questions               int
	use                     *connUse // of the connection (connlimit.go)
}

type ctxKey struct{}

type statusWriter struct {
	http.ResponseWriter
	status  int
	bytes   int64
	timeout time.Duration // limit for one piece to the client (WRITE_TIMEOUT)
	waited  time.Duration // for the client, in all writes so far
	use     *connUse
}

// An answer goes out in pieces of writePiece. Each has WRITE_TIMEOUT to reach the client's
// socket, so that a long answer on a slow line isn't cut off, and all of them together have
// that and the time they take at writeRate bytes a second, so that a client can't make one
// last for ever by reading a little now and then. Only the time in which the server waits
// for the client counts: a stream may take as long as the model does.
const (
	writePiece = 64 << 10
	writeRate  = 16 << 10
)

// arm sets the time by which the next write and flush have to be done. Without it a client
// that stops reading holds its handler for as long as it keeps the connection open.
func (w *statusWriter) arm() {
	if w.timeout <= 0 {
		return
	}
	left := w.timeout + time.Duration(float64(w.bytes)/writeRate*float64(time.Second)) - w.waited
	_ = http.NewResponseController(w.ResponseWriter).SetWriteDeadline(time.Now().Add(min(w.timeout, max(left, 0))))
}

// disarm: nothing is on its way. HTTP/2 ends a stream when its deadline passes, also one
// that has nothing to write because the model is still reading the prompt.
func (w *statusWriter) disarm() {
	if w.timeout > 0 {
		_ = http.NewResponseController(w.ResponseWriter).SetWriteDeadline(time.Time{})
	}
}

func (w *statusWriter) WriteHeader(code int) {
	if w.status == 0 {
		w.status = code
	}
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusWriter) Write(b []byte) (int, error) {
	if w.status == 0 {
		w.status = http.StatusOK
	}
	done := 0
	for {
		piece := b[done:min(len(b), done+writePiece)]
		w.arm()
		t0 := time.Now()
		n, err := w.ResponseWriter.Write(piece)
		w.waited += time.Since(t0)
		w.bytes += int64(n)
		if done += n; err != nil || done >= len(b) {
			return done, err
		}
		w.use.wrote()
	}
}

func (w *statusWriter) Flush() { _ = w.FlushError() }

// FlushError is what http.ResponseController calls: it says when the client didn't take it.
func (w *statusWriter) FlushError() error {
	w.arm()
	t0 := time.Now()
	err := http.NewResponseController(w.ResponseWriter).Flush()
	w.waited += time.Since(t0)
	if errors.Is(err, http.ErrNotSupported) {
		err = nil
	}
	if err == nil {
		w.disarm()
		w.use.wrote()
	}
	return err
}

func (w *statusWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// logRequests writes one log line per request (never prompt contents) and
// turns a handler panic into a 500.
func (s *Server) logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		use := useConn(r)
		defer use.end()
		sw := &statusWriter{ResponseWriter: w, timeout: s.cfg.WriteTimeout, use: use}
		info := &logInfo{use: use}
		r = r.WithContext(context.WithValue(r.Context(), ctxKey{}, info))
		defer func() {
			defer sw.arm() // for what the HTTP server still has in its buffers
			if v := recover(); v != nil {
				if v == http.ErrAbortHandler {
					panic(v)
				}
				s.log.Error("handler panic", "path", r.URL.Path, "panic", fmt.Sprint(v))
				if sw.status == 0 {
					writeError(sw, http.StatusInternalServerError, "server_error", "internal_error", "", "internal error")
				}
			}
			status := sw.status
			if status == 0 {
				status = http.StatusOK
			}
			attrs := []any{"method", r.Method, "path", r.URL.Path, "status", status,
				"ms", time.Since(t0).Milliseconds(), "bytes", sw.bytes, "remote", r.RemoteAddr}
			if r.URL.Path == "/v1/chat/completions" {
				attrs = append(attrs, "stream", info.stream, "prompt_tokens", info.promptTokens,
					"gen_tokens", info.genTokens, "stop", info.stop, "queue_ms", info.queueWait.Milliseconds())
				if info.errCode != "" {
					attrs = append(attrs, "error", info.errCode)
				}
			}
			if r.URL.Path == "/v1/decide" {
				attrs = append(attrs, "questions", info.questions, "prompt_tokens", info.promptTokens,
					"queue_ms", info.queueWait.Milliseconds())
				if info.errCode != "" {
					attrs = append(attrs, "error", info.errCode)
				}
			}
			s.log.Info("request", attrs...)
		}()
		next.ServeHTTP(sw, r)
	})
}

// ----------------------------------------------------------------- errors --

type apiError struct {
	status int
	typ    string
	code   string
	param  string
	msg    string
}

func (e *apiError) Error() string { return e.msg }

var errShuttingDown = &apiError{http.StatusServiceUnavailable, "server_error", "shutting_down", "", "server is shutting down"}

func badRequest(param, code, format string, a ...any) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", code, param, fmt.Sprintf(format, a...)}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, typ, code, param, msg string) {
	e := map[string]any{"message": msg, "type": typ, "param": nil, "code": nil}
	if param != "" {
		e["param"] = param
	}
	if code != "" {
		e["code"] = code
	}
	writeJSON(w, status, map[string]any{"error": e})
}

// retryAfter is when to come back, in seconds: after the wait that there would be now, as far as it's
// known, at least RETRY_AFTER and at most retryMost.
func (s *Server) retryAfter(r *http.Request) string {
	wait := int(math.Ceil(min(s.queue.Expected(s.clientOf(r)), retryMost).Seconds()))
	return strconv.Itoa(max(wait, s.cfg.RetryAfter))
}

func (s *Server) fail(w http.ResponseWriter, r *http.Request, e *apiError) {
	if info, ok := r.Context().Value(ctxKey{}).(*logInfo); ok {
		info.errCode = e.code
	}
	s.metrics.Request(e.status)
	if e.status == http.StatusServiceUnavailable || e.status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", s.retryAfter(r))
	}
	writeError(w, e.status, e.typ, e.code, e.param, e.msg)
}

// ---------------------------------------------------------- chat request --

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
	Name    string          `json:"name,omitempty"`
	// tools (toolcalls.go)
	ToolCalls        []messageCall `json:"tool_calls"`
	ToolCallID       string        `json:"tool_call_id"`
	ReasoningContent string        `json:"reasoning_content"`
}

type chatRequest struct {
	Model               string              `json:"model"`
	Messages            []chatMessage       `json:"messages"`
	MaxTokens           *int64              `json:"max_tokens"`
	MaxCompletionTokens *int64              `json:"max_completion_tokens"`
	Temperature         *float64            `json:"temperature"`
	TopP                *float64            `json:"top_p"`
	Seed                *int64              `json:"seed"`
	Stream              bool                `json:"stream"`
	StreamOptions       *streamOptions      `json:"stream_options"`
	N                   *int64              `json:"n"`
	Stop                json.RawMessage     `json:"stop"`
	Tools               json.RawMessage     `json:"tools"` // (toolcalls.go)
	ToolChoice          json.RawMessage     `json:"tool_choice"`
	ParallelToolCalls   *bool               `json:"parallel_tool_calls"`
	Functions           json.RawMessage     `json:"functions"` // the fields before tools: refused
	FunctionCall        json.RawMessage     `json:"function_call"`
	Logprobs            *bool               `json:"logprobs"`
	TopLogprobs         *int64              `json:"top_logprobs"`
	LogitBias           map[string]*float64 `json:"logit_bias"`
	ResponseFormat      json.RawMessage     `json:"response_format"`  // structured output (structured.go)
	Think               *bool               `json:"think"`            // extension: thinking on or off
	ReasoningEffort     *string             `json:"reasoning_effort"` // none: thinking off; gpt-oss: low, medium, high; Qwen3.8 and Muse Glimmer xhigh too
	PromptDate          *string             `json:"prompt_date"`      // extension, gpt-oss and Muse Glimmer: the date its prompt carries, YYYY-MM-DD (default today)
	Receipt             *bool               `json:"receipt"`          // extension: a replay receipt with the answer (receipt.go)
	PromptCacheKey      *string             `json:"prompt_cache_key"` // whose prompt it is: its start is kept for the next request with the same key (keep.go)
	ChatTemplateKwargs  *struct {
		EnableThinking *bool `json:"enable_thinking"`
	} `json:"chat_template_kwargs"` // vLLM-style switch, same effect as think
}

type streamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

type parsedChat struct {
	gen          GenRequest
	stream       bool
	includeUsage bool
	logprobs     bool
	trimSpace    bool        // drop the leading space of the reply's first piece (TrimsReplySpace)
	filter       replyFilter // the template's (gpt-oss), or nil
	tools        *toolRun    // a conversation with tools: the answer's calls and texts; nil: without
	date         string      // the date in the prompt, for templates that carry one
	effort       string      // the reasoning effort, for templates that have one
	receipt      *receiptRun // nil: none asked for
	model        string
	openEnd      bool   // the request names no length, so its time can end the answer (timeUp)
	sent         uint32 // tokens of the answer so far
}

// cut: a reply token's bytes as the client gets them
func (p *parsedChat) cut(trim *spaceTrim, id uint32, b []byte) []byte {
	if p.filter != nil {
		b = p.filter.cut(id, b)
	}
	return trim.cut(b)
}

func isNullOrEmpty(raw json.RawMessage) bool {
	t := strings.TrimSpace(string(raw))
	return t == "" || t == "null" || t == "[]" || t == `""`
}

// contentText accepts a string or an array of {"type":"text","text":...} parts.
func contentText(raw json.RawMessage, i int) (string, *apiError) {
	param := fmt.Sprintf("messages[%d].content", i)
	if len(raw) == 0 || string(raw) == "null" {
		return "", badRequest(param, "invalid_value", "%s is required", param)
	}
	var s string
	if raw[0] == '"' {
		if err := json.Unmarshal(raw, &s); err != nil {
			return "", badRequest(param, "invalid_value", "%s: %v", param, err)
		}
		return s, nil
	}
	var parts []struct {
		Type string  `json:"type"`
		Text *string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", badRequest(param, "invalid_value", "%s must be a string or an array of text parts", param)
	}
	n := 0
	for _, p := range parts {
		if p.Text != nil {
			n += len(*p.Text)
		}
	}
	var b strings.Builder
	b.Grow(n) // (once, and not by copying all of it again and again)
	for j, p := range parts {
		if p.Type != "text" || p.Text == nil {
			return "", badRequest(fmt.Sprintf("%s[%d]", param, j), "invalid_value", "only text content parts are supported")
		}
		b.WriteString(*p.Text)
	}
	return b.String(), nil
}

// checkModel: the request's model is empty or the one served.
func (s *Server) checkModel(model string) *apiError {
	switch model {
	case "", s.cfg.ModelName:
		return nil
	}
	return &apiError{http.StatusNotFound, "invalid_request_error", "model_not_found", "model",
		fmt.Sprintf("model %q does not exist; this server serves %q", model, s.cfg.ModelName)}
}

// parseMessages validates the messages of a request; the last must be a user turn.
func (s *Server) parseMessages(in []chatMessage) ([]Message, *apiError) {
	if len(in) == 0 {
		return nil, badRequest("messages", "invalid_value", "messages must not be empty")
	}
	if len(in) > s.cfg.MaxMessages {
		return nil, badRequest("messages", "invalid_value", "at most %d messages are allowed", s.cfg.MaxMessages)
	}
	msgs := make([]Message, len(in))
	for i, m := range in {
		role := m.Role
		if role == "developer" {
			role = "system"
		}
		if _, ok := roleToken[role]; !ok {
			return nil, badRequest(fmt.Sprintf("messages[%d].role", i), "invalid_value",
				"role %q is not supported (system, developer, user, assistant)", m.Role)
		}
		text, e := contentText(m.Content, i)
		if e != nil {
			return nil, e
		}
		msgs[i] = Message{Role: role, Content: text}
	}
	if msgs[len(msgs)-1].Role != "user" {
		return nil, badRequest("messages", "invalid_value", "the last message must have role user")
	}
	return msgs, nil
}

// parseBias turns OpenAI's logit_bias (token id as a string -> bias in
// [-100, 100]) into engine entries, sorted by id.
func parseBias(in map[string]*float64, vocab uint32) ([]TokenBias, *apiError) {
	if len(in) > maxBias {
		return nil, badRequest("logit_bias", "invalid_value", "at most %d logit_bias entries are allowed", maxBias)
	}
	out := make([]TokenBias, 0, len(in))
	for k, v := range in {
		id, err := strconv.ParseUint(k, 10, 32)
		if err != nil || (vocab != 0 && id >= uint64(vocab)) {
			return nil, badRequest("logit_bias", "invalid_value", "logit_bias key %q is not a token id of this model", k)
		}
		if v == nil || math.IsNaN(*v) || *v < -100 || *v > 100 {
			return nil, badRequest("logit_bias", "invalid_value", "logit_bias values must be between -100 and 100")
		}
		out = append(out, TokenBias{ID: uint32(id), Bias: float32(*v)})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out, nil
}

func (s *Server) parseChat(req *chatRequest) (*parsedChat, *apiError) {
	info := s.eng.Info()
	if e := s.checkModel(req.Model); e != nil {
		return nil, e
	}
	if e := toolFields(req); e != nil {
		return nil, e
	}
	var msgs []Message
	var turns []toolTurn
	var tools *toolSet
	var e *apiError
	if usesTools(req) {
		left := maxToolValues
		if tools, e = parseTools(req, &left); e == nil {
			turns, e = s.parseToolTurns(req.Messages, &left)
		}
	} else {
		msgs, e = s.parseMessages(req.Messages)
	}
	if e != nil {
		return nil, e
	}
	if req.N != nil && *req.N != 1 {
		return nil, badRequest("n", "invalid_value", "only n = 1 is supported")
	}
	if e := templateError(info); e != nil {
		return nil, e
	}
	canOn, canOff, think := info.thinking()
	asked, switchName := req.Think, "think"
	if req.ChatTemplateKwargs != nil && req.ChatTemplateKwargs.EnableThinking != nil {
		asked, switchName = req.ChatTemplateKwargs.EnableThinking, "chat_template_kwargs"
	}
	effortNone := req.ReasoningEffort != nil && *req.ReasoningEffort == "none" && !(info.Arch != nil && (info.Arch.Kind == tplGptOss || info.Arch.Kind == tplMuse || info.Arch.Kind == tplInkling))
	sysEffort := info.Tmpl != nil && info.Tmpl.SysEffort // Qwen3.8
	if effortNone && asked == nil {                      // "none" is thinking off
		asked, switchName = new(bool), "reasoning_effort"
	} else if sysEffort && req.ReasoningEffort != nil && asked == nil { // and a level is thinking on
		on := true
		asked, switchName = &on, "reasoning_effort"
	}
	if asked != nil {
		think = *asked
		if think && !canOn {
			return nil, badRequest(switchName, "unsupported_parameter", "thinking cannot be turned on for this model")
		}
		if !think && !canOff {
			return nil, badRequest(switchName, "unsupported_parameter", "thinking cannot be turned off for this model")
		}
	}
	if e := messagesError(info, msgs, "messages"); e != nil {
		return nil, e
	}
	if e := parseStop(req.Stop, endTexts(info)); e != nil {
		return nil, e
	}
	logprobs := req.Logprobs != nil && *req.Logprobs
	var topN uint32
	if req.TopLogprobs != nil {
		if !logprobs {
			return nil, badRequest("top_logprobs", "invalid_value", "top_logprobs needs logprobs: true")
		}
		if *req.TopLogprobs < 0 || *req.TopLogprobs > maxTopLogprobs {
			return nil, badRequest("top_logprobs", "invalid_value", "top_logprobs must be between 0 and %d", maxTopLogprobs)
		}
		topN = uint32(*req.TopLogprobs)
	}
	bias, e := parseBias(req.LogitBias, info.Vocab)
	if e != nil {
		return nil, e
	}
	grammar, e := parseResponseFormat(req.ResponseFormat)
	if e != nil {
		return nil, e
	}
	if grammar != nil && tools != nil {
		return nil, badRequest("response_format", "unsupported_parameter", "response_format cannot be combined with tools")
	}
	if grammar != nil && asked == nil && canOff {
		think = false // the reasoning would have to be JSON too
	}
	if grammar != nil && asked != nil && think {
		return nil, badRequest("response_format", "unsupported_parameter",
			"response_format cannot be combined with thinking (think / enable_thinking)")
	}

	maxGen := int64(info.MaxGen)
	if maxGen == 0 {
		maxGen = 8192
	}
	maxTokens, openEnd := min(int64(s.cfg.DefaultMaxTokens), maxGen), true
	param := "max_tokens"
	mt := req.MaxTokens
	if req.MaxCompletionTokens != nil {
		mt, param = req.MaxCompletionTokens, "max_completion_tokens"
	}
	if mt != nil {
		if *mt < 1 || *mt > maxGen {
			return nil, badRequest(param, "invalid_value", "%s must be between 1 and %d", param, maxGen)
		}
		maxTokens, openEnd = *mt, false
	}
	temp := s.cfg.DefaultTemperature
	if req.Temperature != nil {
		temp = *req.Temperature
		if math.IsNaN(temp) || temp < 0 || temp > 2 {
			return nil, badRequest("temperature", "invalid_value", "temperature must be between 0 and 2")
		}
	}
	topP := s.cfg.DefaultTopP
	if req.TopP != nil {
		topP = *req.TopP
		if math.IsNaN(topP) || topP <= 0 || topP > 1 {
			return nil, badRequest("top_p", "invalid_value", "top_p must be in (0, 1]")
		}
	}
	var seed uint64
	if req.Seed != nil {
		seed = uint64(*req.Seed)
	} else {
		var b [8]byte
		_, _ = rand.Read(b[:])
		seed = max(1, binary.LittleEndian.Uint64(b[:])&maxReceiptSeed)
	}
	if info.Arch != nil && info.Arch.Kind == tplQwen4 { // its effort: off, high with thinking on
		a := *info.Arch
		a.Effort = "off"
		if think {
			a.Effort = "high"
		}
		if req.ReasoningEffort != nil && !effortNone {
			switch e := *req.ReasoningEffort; e {
			case "xhigh", "high", "low", "off":
				a.Effort = e
			default:
				return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort must be xhigh, high, low, off or none")
			}
		}
		info.Arch = &a
	}
	if effortNone && think {
		return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort none contradicts the think switch")
	}
	if req.ReasoningEffort != nil && !effortNone && !sysEffort && (info.Arch == nil || info.Arch.Kind != tplGptOss && info.Arch.Kind != tplQwen4 && info.Arch.Kind != tplMuse && info.Arch.Kind != tplInkling) {
		if !canOn {
			return nil, badRequest("reasoning_effort", "unsupported_parameter", "thinking cannot be turned on for this model")
		}
		return nil, badRequest("reasoning_effort", "unsupported_parameter", "this model has no levels of reasoning effort: turn thinking on or off with think")
	}
	effort := ""
	if sysEffort { // the effort is in the system turn
		t := *info.Tmpl
		t.Effort = "xhigh"
		if req.ReasoningEffort != nil && !effortNone {
			t.Effort = *req.ReasoningEffort
			if _, ok := effortText[t.Effort]; !ok || t.Effort == "" {
				return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort must be xhigh, high, medium, low or none")
			}
			if !think {
				return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort %s contradicts the think switch: thinking is off", t.Effort)
			}
		}
		if think {
			effort, info.Tmpl = t.Effort, &t
		}
	}
	if req.ReasoningEffort != nil && info.Arch != nil && info.Arch.Kind == tplMuse {
		if *req.ReasoningEffort == "none" {
			return nil, badRequest("reasoning_effort", "unsupported_parameter", "this model always reasons: reasoning_effort must be low, medium, high or xhigh")
		}
		if e := *req.ReasoningEffort; e == "" || museEfforts[e] == "" {
			return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort must be low, medium, high or xhigh")
		}
		a := *info.Arch
		a.Effort = *req.ReasoningEffort
		info.Arch = &a
	}
	if req.ReasoningEffort != nil && info.Arch != nil && info.Arch.Kind == tplInkling {
		if e := *req.ReasoningEffort; e == "" || inklingEfforts[e] == "" {
			return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort must be none, minimal, low, medium, high, xhigh or max")
		}
		a := *info.Arch
		a.Effort = *req.ReasoningEffort
		info.Arch = &a
	}
	if req.ReasoningEffort != nil && info.Arch != nil && info.Arch.Kind == tplGptOss {
		switch e := *req.ReasoningEffort; e {
		case "low", "medium", "high":
			a := *info.Arch
			a.Effort = e
			info.Arch = &a
		case "none":
			return nil, badRequest("reasoning_effort", "unsupported_parameter", "this model always reasons: reasoning_effort must be low, medium or high")
		default:
			return nil, badRequest("reasoning_effort", "invalid_value", "reasoning_effort must be low, medium or high")
		}
	}
	if grammar != nil && info.Arch != nil { // where a reply is messages: the answer's is open
		a := *info.Arch
		a.Answer = true
		info.Arch = &a
	}
	date := ""
	if info.Arch != nil && info.Arch.hasDate() {
		a := *info.Arch
		if req.PromptDate != nil {
			if _, err := time.Parse(time.DateOnly, *req.PromptDate); err != nil {
				return nil, badRequest("prompt_date", "invalid_value", "prompt_date must be a date, YYYY-MM-DD")
			}
			a.Date = *req.PromptDate
		} else {
			a.Date = harmonyDate() // once: the prompt and its receipt name the same day
		}
		date = a.Date
		info.Arch = &a
	} else if req.PromptDate != nil {
		return nil, badRequest("prompt_date", "unsupported_parameter", "this model's prompt carries no date")
	}
	var segs []Segment
	var program *toolProgram
	if tools != nil {
		var ok bool
		var err error
		if segs, program, ok, err = toolPrompt(info, tools, turns, think); !ok {
			return nil, badRequest("tools", "unsupported_parameter", "tools are not supported for this model")
		} else if e := (*apiError)(nil); errors.As(err, &e) {
			return nil, e
		} else if err != nil {
			return nil, badRequest("messages", "invalid_value", "the calls in messages: %v", err)
		}
		grammar = &Grammar{Kind: grammarTools, Schema: program.pack(tools.funcs)}
	} else {
		segs = BuildPromptFor(info, msgs, think)
	}
	p := &parsedChat{
		date: date, effort: effort, openEnd: openEnd,
		gen: GenRequest{
			Segments: segs, MaxTokens: uint32(maxTokens),
			Temperature: float32(temp), TopP: float32(topP), Seed: seed, UseSeed: true,
			Reset: true, Think: think, Logprobs: logprobs, TopN: topN, Bias: bias,
			Grammar: grammar,
		},
		stream: req.Stream, logprobs: logprobs, model: s.cfg.ModelName,
		trimSpace: info.Arch != nil && info.Arch.TrimsReplySpace(),
	}
	if info.Arch != nil {
		p.filter = info.Arch.NewFilter(think)
		if info.Arch.Kind == tplQwen4 || info.Arch.Kind == tplInkling || info.Arch.hasDate() {
			p.effort = info.Arch.effort()
		}
	}
	if tools != nil {
		p.filter, p.tools = nil, newToolRun(tools, program)
		p.gen.OnNotes = func(s string) { p.tools.notes = s }
		p.gen.OnCall = func(e []CallEvent) { p.tools.next = e }
	}
	if req.StreamOptions != nil {
		p.includeUsage = req.StreamOptions.IncludeUsage
	}
	if len(p.gen.Segments) > maxSegments {
		if tools != nil && len(tools.defs) > 0 {
			return nil, badRequest("messages", "invalid_value", "too many messages or functions")
		}
		return nil, badRequest("messages", "invalid_value", "too many messages")
	}
	if _, err := p.gen.Encode(); err != nil {
		return nil, badRequest("messages", "context_length_exceeded", "the prompt is too long")
	}
	return p, nil
}

// parseStop: OpenAI's stop, a string or an array of strings. The engine ends
// a reply at the model's end-of-turn tokens, so a stop that lists only their
// texts changes nothing and is accepted; any other stop is refused.
func parseStop(raw json.RawMessage, ends []string) *apiError {
	if isNullOrEmpty(raw) {
		return nil
	}
	var list []string
	var one string
	if json.Unmarshal(raw, &one) == nil {
		list = []string{one}
	} else if json.Unmarshal(raw, &list) != nil {
		return badRequest("stop", "unsupported_parameter", "stop sequences are not supported")
	}
	for _, st := range list {
		if !slices.Contains(ends, st) {
			return badRequest("stop", "unsupported_parameter",
				"stop sequences are not supported; the reply ends at the model's end of turn (%s)", strings.Join(ends, ", "))
		}
	}
	return nil
}

func finishReason(stop uint32) string {
	if stop == stopEOS {
		return "stop"
	}
	return "length" // max_tokens or context full
}

func newID() string {
	var b [12]byte
	_, _ = rand.Read(b[:])
	return "chatcmpl-" + hex.EncodeToString(b[:])
}

// timeUp: an answer whose request names no length and whose time is over ends there, as at its length
// (finish_reason "length"), with what it has: the length is the server's choice, and an error would throw
// the text away. A receipt then names the tokens that there are as the most asked for: the same request
// with that length gives the same answer. One with a length of its own gets the 504, as before.
func (p *parsedChat) timeUp(ctx context.Context, r *http.Request, done *Done, err, over error) {
	if err != nil || over != nil || done.Stop != stopCancelled || !p.openEnd || p.sent == 0 ||
		!errors.Is(ctx.Err(), context.DeadlineExceeded) || r.Context().Err() != nil {
		return
	}
	done.Stop, done.NGen = stopMaxTokens, p.sent // (not those that came after the cancel)
	if p.receipt != nil {
		p.receipt.r.Settings.MaxTokens = p.sent
	}
}

// engineFailure maps a Generate error to an HTTP error.
func (s *Server) engineFailure(ctx context.Context, err error) *apiError {
	var ee *EngineError
	switch {
	case errors.Is(err, errAnswerTooLarge):
		return apiAnswerTooLarge
	case errors.Is(err, errAnswersFull):
		return apiAnswersFull
	case errors.As(err, &ee) && ee.Code == errPromptLen:
		return badRequest("messages", "context_length_exceeded",
			"the prompt does not fit the context (%d tokens) or the engine's prompt buffer", s.eng.Info().MaxSeq)
	case errors.As(err, &ee) && ee.Code == errSchema:
		return schemaError(ee.Msg)
	case errors.As(err, &ee) && ee.BadRequest():
		return badRequest("messages", "invalid_value", "engine rejected the request: %s", ee.Msg)
	case errors.As(err, &ee) && ee.Code == errNotFinite:
		s.log.Error("the model's output is not finite")
		return &apiError{http.StatusInternalServerError, "server_error", "output_not_finite", "", ee.Msg}
	case errors.Is(err, errEngineUnavailable):
		return &apiError{http.StatusServiceUnavailable, "server_error", "engine_unavailable", "", "the engine is not ready"}
	case errors.Is(err, errPayloadTooLarge):
		return badRequest("messages", "context_length_exceeded", "the prompt is too long")
	case errors.Is(ctx.Err(), context.DeadlineExceeded):
		return &apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "request timed out"}
	default:
		s.log.Error("engine failure", "err", err)
		return &apiError{http.StatusInternalServerError, "server_error", "engine_error", "", "engine failure"}
	}
}

// requestFailure is engineFailure for a chat request, whose tools the engine may have refused.
func (s *Server) requestFailure(ctx context.Context, err error, p *parsedChat) *apiError {
	if e := p.tools.refused(err); e != nil {
		return e
	}
	return s.engineFailure(ctx, err)
}

// utf8Stream releases only complete UTF-8 sequences (a token can end inside one).
type utf8Stream struct{ pending []byte }

func (u *utf8Stream) push(b []byte) string {
	u.pending = append(u.pending, b...)
	var out strings.Builder
	i := 0
	for i < len(u.pending) {
		r, size := utf8.DecodeRune(u.pending[i:])
		if r == utf8.RuneError && size <= 1 {
			if !utf8.FullRune(u.pending[i:]) {
				break // incomplete sequence at the end: wait for more bytes
			}
			out.WriteRune(utf8.RuneError)
			i++
			continue
		}
		out.Write(u.pending[i : i+size])
		i += size
	}
	u.pending = append(u.pending[:0], u.pending[i:]...)
	return out.String()
}

// spaceTrim drops a leading space of the first non-empty piece when on.
type spaceTrim struct{ on bool }

func (t *spaceTrim) cut(b []byte) []byte {
	if !t.on || len(b) == 0 {
		return b
	}
	t.on = false
	if b[0] == ' ' {
		return b[1:]
	}
	return b
}

// validUTF8 replaces invalid bytes exactly as the streaming path does.
func validUTF8(b []byte) string {
	var u utf8Stream
	return u.push(b) + u.flush()
}

func (u *utf8Stream) flush() string {
	if len(u.pending) == 0 {
		return ""
	}
	s := strings.ToValidUTF8(string(u.pending), "\uFFFD")
	u.pending = nil
	return s
}

// decodeBody reads the JSON request body into v; on failure the error
// response is written and it returns false.
func (s *Server) decodeBody(w http.ResponseWriter, r *http.Request, v any) bool {
	_, ok := s.decodeRaw(w, r, v)
	return ok
}

// decodeRaw is decodeBody that also returns the body as received.
func (s *Server) decodeRaw(w http.ResponseWriter, r *http.Request, v any) ([]byte, bool) {
	raw, err := s.readBody(w, r)
	if errors.Is(err, errOverShare) {
		w.Header().Set("Connection", "close")
		s.fail(w, r, errOthersWait)
		return nil, false
	}
	var se *shapeError
	if errors.As(err, &se) {
		s.fail(w, r, badRequest("", "body_too_complex", "request body too complex: %s", se.msg))
		return nil, false
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	if err == nil {
		err = dec.Decode(v)
	}
	if err != nil {
		var mbe *http.MaxBytesError
		if errors.As(err, &mbe) {
			s.fail(w, r, &apiError{http.StatusRequestEntityTooLarge, "invalid_request_error", "body_too_large", "",
				fmt.Sprintf("request body exceeds %d bytes", s.cfg.MaxBodyBytes)})
			return nil, false
		}
		if errors.Is(err, os.ErrDeadlineExceeded) {
			s.fail(w, r, errBodyTooSlow)
			return nil, false
		}
		s.fail(w, r, badRequest("", "invalid_json", "invalid JSON body: %v", err))
		return nil, false
	}
	if _, err := dec.Token(); err != io.EOF {
		s.fail(w, r, badRequest("", "invalid_json", "unexpected data after the JSON object"))
		return nil, false
	}
	return raw, true
}

// acquire waits for the engine, and reserves the answer's memory: the caller hands the
// engine back with release and the memory with ans.close, once the answer is written. On
// failure the response is written (or the client is gone) and release is nil.
func (s *Server) acquire(ctx context.Context, w http.ResponseWriter, r *http.Request, info *logInfo) (release func(), ans *answer) {
	return s.acquireFor(ctx, r, info, nil, func(e *apiError) { s.fail(w, r, e) })
}

// apiTooLong: told at once, in place of a timeout minutes later.
var apiTooLong = &apiError{http.StatusServiceUnavailable, "server_error", "wait_too_long", "", "so many requests wait that this one wouldn't have its turn in time; retry later"}

// acquireFor is acquire with a sign of life for the client while the request waits (sign, or nil),
// and refuse for the answer that says why it doesn't run.
func (s *Server) acquireFor(ctx context.Context, r *http.Request, info *logInfo, sign func() error, refuse func(*apiError)) (release func(), ans *answer) {
	admitted(r)
	tq := time.Now()
	release, err := s.queue.AcquireSign(ctx, s.clientOf(r), sign)
	info.queueWait = time.Since(tq)
	if err != nil {
		var e *apiError
		switch {
		case errors.As(err, &e):
			refuse(e)
		case errors.Is(err, errOverShare):
			refuse(errOthersWait)
		case errors.Is(err, errQueueFull):
			refuse(&apiError{http.StatusServiceUnavailable, "server_error", "queue_full", "", "too many requests waiting; retry later"})
		case errors.Is(err, errTooLong):
			refuse(apiTooLong)
		case errors.Is(err, context.DeadlineExceeded):
			refuse(&apiError{http.StatusGatewayTimeout, "server_error", "timeout", "", "timed out waiting for the engine"})
		default: // client went away while queued
			info.errCode = "client_closed"
			s.metrics.Request(499)
		}
		return nil, nil
	}
	if !s.eng.Ready() {
		release()
		refuse(s.engineFailure(ctx, errEngineUnavailable))
		return nil, nil
	}
	if ans = s.answers.open(s.clientOf(r)); ans == nil {
		release()
		refuse(apiAnswersFull)
		return nil, nil
	}
	return engineDone(r, release), ans
}

// minLogprob stands in for minus infinity, which JSON cannot carry.
const minLogprob = -9999.0

func jsonLogprob(v float64) decimal.Number {
	if math.IsNaN(v) || v < minLogprob || math.IsInf(v, 1) {
		return minLogprob
	}
	return decimal.Number(v)
}

// appendLogprob writes one token of OpenAI's logprobs.content without the closing brace, as
// encoding/json writes the object: keys in order, the bytes as numbers.
func appendLogprob(b, tok []byte, lp float64) []byte {
	b = append(b, `{"bytes":[`...)
	for i, c := range tok {
		if i > 0 {
			b = append(b, ',')
		}
		b = strconv.AppendUint(b, uint64(c), 10)
	}
	b = append(b, `],"logprob":`...)
	n, _ := jsonLogprob(lp).MarshalJSON() // finite: no error
	b = append(append(b, n...), `,"token":`...)
	s, _ := json.Marshal(validUTF8(tok))
	return append(b, s...)
}

// logprobEntry renders one token as OpenAI's logprobs.content element.
func logprobEntry(b, tok []byte, lp *TokenLogprob) []byte {
	b = append(appendLogprob(b, tok, lp.LogProb), `,"top_logprobs":[`...)
	for i, t := range lp.Top {
		if i > 0 {
			b = append(b, ',')
		}
		b = append(appendLogprob(b, t.Bytes, t.LogProb), '}')
	}
	return append(b, "]}"...)
}

// logprobSize: logprobEntry writes at most this. A byte is up to 4 characters among the
// bytes and 6 in the text.
func logprobSize(tok []byte, lp *TokenLogprob) int {
	n := 128 + 10*len(tok)
	for _, t := range lp.Top {
		n += 128 + 10*len(t.Bytes)
	}
	return n
}

// logprobList is the logprobs.content of an answer, or of the next chunk of a stream. It is
// kept as the text that goes out, in memory reserved from the answer's budget.
type logprobList struct {
	ans     *answer
	entries []json.RawMessage
	size    int
	buf     []byte
}

func (l *logprobList) add(tok []byte, lp *TokenLogprob) error {
	most := logprobSize(tok, lp)
	if err := l.ans.take(most); err != nil {
		return err
	}
	if cap(l.buf) > answerStep { // one very long token, not the next ones' too
		l.buf = nil
	}
	l.buf = logprobEntry(l.buf[:0], tok, lp)
	l.entries = append(l.entries, bytes.Clone(l.buf))
	n := min(len(l.buf)+64, most) // and what the slice and the copy cost
	l.ans.give(most - n)
	l.size += n
	return nil
}

func (l *logprobList) clear() {
	l.ans.give(l.size)
	l.entries, l.size = nil, 0
}

// textCost is what a byte of an answer's text may take until it is written: the bytes, the
// text without invalid UTF-8, and that text in JSON, each in a buffer that grows.
const textCost = 16

// callCost: what a token's CALL events add to the calls that are kept.
func callCost(events []CallEvent) int {
	n := 0
	for _, e := range events {
		n += 256 + len(e.Args)
	}
	return n
}

// writeAnswer sends a chat's answer with its log-probabilities in place, piece by piece: they
// are most of it, and are not copied into one text first.
func writeAnswer(w http.ResponseWriter, answer map[string]any, entries []json.RawMessage) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	b, err := json.Marshal(answer)
	if err != nil {
		return
	}
	b = append(b, '\n')
	out := bufio.NewWriterSize(w, 32<<10)
	defer out.Flush()
	if len(entries) > 0 {
		// The first such text is the choice's own: only finish_reason and index come before
		// it, and in a string the quotes would have a backslash.
		at := []byte(`,"logprobs":{"content":[`)
		i := bytes.Index(b, at) + len(at)
		out.Write(b[:i])
		for k, e := range entries {
			if k > 0 {
				out.WriteByte(',')
			}
			if _, err := out.Write(e); err != nil {
				return
			}
		}
		b = b[i:]
	}
	out.Write(b)
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	info, _ := r.Context().Value(ctxKey{}).(*logInfo)
	if info == nil {
		info = &logInfo{}
	}
	if s.draining.Load() {
		s.fail(w, r, errShuttingDown)
		return
	}
	var req chatRequest
	raw, ok := s.decodeRaw(w, r, &req)
	if !ok {
		return
	}
	p, e := s.parseChat(&req)
	if e == nil {
		p.gen.Owner, e = s.ownerOf(r, req.PromptCacheKey)
	}
	ctx, cancel := s.requestTime(r.Context())
	defer cancel()
	if e == nil && req.Receipt != nil && *req.Receipt {
		if e = s.receiptMode(); e == nil {
			p.receipt, e = s.startReceipt(ctx, func() { admitted(r) }, raw, p)
		}
	}
	if e != nil {
		s.fail(w, r, e)
		return
	}
	info.stream = p.stream
	raw, req = nil, chatRequest{} // a request that waits keeps its prompt alone

	early := sseHead{s: s, w: w, r: r, info: info}
	var sign func() error
	if p.stream && p.headFirst() {
		sign = early.sign
	}
	release, ans := s.acquireFor(ctx, r, info, sign, early.refuse)
	if release == nil {
		return
	}
	defer ans.close()
	defer release()

	id, created := newID(), time.Now().Unix()
	if p.stream {
		s.streamChat(ctx, w, r, p, id, created, info, release, ans, early.sent)
		return
	}
	var out []byte
	var pending *TokenLogprob
	logprobs := logprobList{ans: ans}
	var over error // the answer has no more memory
	p.gen.OnLogprobs = func(t *TokenLogprob) { pending = t }
	trim := spaceTrim{p.trimSpace}
	var reasoning strings.Builder
	take := func(ds []toolDelta) {
		for _, d := range ds {
			switch d.kind {
			case 'c':
				out = append(out, d.text...)
			case 'r':
				reasoning.WriteString(d.text)
			}
		}
	}
	done, err := s.eng.Generate(ctx, &p.gen, func(id uint32, b []byte) error {
		p.receipt.token(id)
		p.sent++
		n := len(b)
		if p.tools != nil {
			n += callCost(p.tools.next)
		}
		if over = ans.take(textCost * n); over != nil {
			return over
		}
		if p.tools != nil {
			ds, shown := p.tools.token(b)
			if take(ds); !shown {
				pending = nil
			}
		} else {
			out = append(out, p.cut(&trim, id, b)...)
		}
		if pending != nil {
			over = logprobs.add(b, pending)
			pending = nil
		}
		return over
	})
	release() // the answer is in memory: a slow client must not hold the engine
	p.timeUp(ctx, r, done, err, over)
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if err == nil && done.Stop == stopCancelled {
		err = ctx.Err()
		if over != nil {
			err = over
		} else if err == nil {
			err = errors.New("cancelled")
		}
	}
	if receiptRefused(p.receipt, err) || (err == nil && p.receipt != nil && !p.receipt.complete(done)) {
		s.fail(w, r, errNoPromptIDs)
		return
	}
	if err != nil {
		if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
			info.stop = "cancelled"
			if s.draining.Load() { // cancelled by shutdown, client still there
				s.fail(w, r, errShuttingDown)
				return
			}
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
		s.fail(w, r, s.requestFailure(ctx, err, p))
		return
	}
	reason := finishReason(done.Stop)
	if p.tools != nil {
		var ds []toolDelta
		ds, reason = p.tools.end(done.Stop)
		take(ds)
	}
	info.stop = reason
	s.metrics.Request(http.StatusOK)
	text := validUTF8(out)
	p.receipt.text(text)
	message := map[string]any{"role": "assistant", "content": text}
	if p.tools != nil {
		if len(p.tools.calls) > 0 {
			message["tool_calls"] = p.tools.message()
			if text == "" {
				message["content"] = nil
			}
		}
		if reasoning.Len() > 0 {
			message["reasoning_content"] = reasoning.String()
		}
		if p.tools.notes != "" {
			w.Header().Set(notesHeader, p.tools.says(p.tools.notes))
		}
	}
	choice := map[string]any{
		"index":         0,
		"message":       message,
		"finish_reason": reason,
	}
	if p.logprobs {
		choice["logprobs"] = map[string]any{"content": []any{}, "refusal": nil} // writeAnswer puts them in
	}
	answer := map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": p.model,
		"choices": []map[string]any{choice},
		"usage":   usage(done),
	}
	if p.receipt != nil {
		answer["receipt"] = p.receipt.finish(created, reason, p.tools)
	}
	writeAnswer(w, answer, logprobs.entries)
}

func usage(d *Done) map[string]any {
	u := map[string]any{"prompt_tokens": d.NPrompt, "completion_tokens": d.NGen, "total_tokens": d.NPrompt + d.NGen}
	if d.Kept { // of the request's own owner, or 0: another one's is never looked at (keep.go)
		u["prompt_tokens_details"] = map[string]any{"cached_tokens": d.Cached}
	}
	return u
}

// sseChunk renders one chat.completion.chunk event.
func sseChunk(id string, created int64, model string, delta map[string]any, finish any, usage any) []byte {
	chunk := map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model}
	if delta != nil {
		chunk["choices"] = []map[string]any{{"index": 0, "delta": delta, "finish_reason": finish}}
	} else {
		chunk["choices"] = []any{}
	}
	if usage != nil {
		chunk["usage"] = usage
	}
	b, _ := json.Marshal(chunk)
	return append(append([]byte("data: "), b...), '\n', '\n')
}

// sseChunkLogprobs is a content chunk whose choice carries logprobs.content.
func sseChunkLogprobs(id string, created int64, model, text string, entries []json.RawMessage) []byte {
	if entries == nil {
		entries = []json.RawMessage{}
	}
	b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
		"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": text},
			"logprobs": map[string]any{"content": entries, "refusal": nil}, "finish_reason": nil}}})
	return append(append([]byte("data: "), b...), '\n', '\n')
}

// sseReceipt is the chunk that carries the receipt, after every other one: no
// choices, as the usage chunk.
func sseReceipt(id string, created int64, model string, receipt json.RawMessage) []byte {
	b, _ := json.Marshal(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
		"choices": []any{}, "receipt": receipt})
	return append(append([]byte("data: "), b...), '\n', '\n')
}

var sseDone = []byte("data: [DONE]\n\n")

// sseError is the event of an error whose stream has begun.
func sseError(e *apiError) []byte {
	b, _ := json.Marshal(map[string]any{"error": map[string]any{"message": e.msg, "type": e.typ, "code": e.code}})
	return append(append([]byte("data: "), b...), '\n', '\n')
}

// setSSE: the headers of a stream.
func setSSE(h http.Header) {
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("Connection", "keep-alive")
	h.Set("X-Accel-Buffering", "no")
}

// headFirst: a stream's head goes out before the engine has said anything. With a grammar the engine may
// still refuse the schema, and with a receipt the request, both with a plain 400.
func (p *parsedChat) headFirst() bool { return p.gen.Grammar == nil && p.receipt == nil }

// sseHead is the head of a stream whose request still waits for the engine: from signAfter on the
// client sees that somebody is there. After that a refusal is an event of the stream.
type sseHead struct {
	s    *Server
	w    http.ResponseWriter
	r    *http.Request
	info *logInfo
	sent bool
}

// sign sends the head, once, and a comment, which every SSE client passes over. Whatever can be refused by
// now is refused before that, with a status of its own.
func (h *sseHead) sign() error {
	if !h.sent {
		if !h.s.eng.Ready() {
			return h.s.engineFailure(h.r.Context(), errEngineUnavailable)
		}
		if h.s.draining.Load() {
			return errShuttingDown
		}
		setSSE(h.w.Header())
		h.w.WriteHeader(http.StatusOK)
		h.sent = true
	}
	if w, ok := h.w.(*statusWriter); ok { // the slot may come at any moment: no long wait for this client
		defer func(t time.Duration) { w.timeout = t }(w.timeout)
		w.timeout = min(w.timeout, signWrite)
	}
	if _, err := h.w.Write([]byte(": waiting\n\n")); err != nil {
		return err
	}
	return http.NewResponseController(h.w).Flush()
}

func (h *sseHead) refuse(e *apiError) {
	if !h.sent {
		h.s.fail(h.w, h.r, e)
		return
	}
	h.info.errCode = e.code
	h.s.metrics.Request(e.status)
	_, _ = h.w.Write(append(sseError(e), sseDone...))
}

func (s *Server) streamChat(ctx context.Context, w http.ResponseWriter, r *http.Request, p *parsedChat,
	id string, created int64, info *logInfo, release func(), ans *answer, begun bool) {
	rc := http.NewResponseController(w)
	// The engine writes into q and never waits on the client's socket: a
	// writer goroutine drains q to the connection. A client that stops
	// reading costs its own buffer (bounded) and, at the limit, its own
	// request, not the engine. With a grammar the head waits for the first
	// token, so that a schema the engine refuses is still a plain 400; with a
	// receipt too, which the engine may not be able to give.
	var q *sseQueue
	headSent := false
	head := func() error {
		headSent = true
		if !begun { // (sseHead)
			setSSE(w.Header())
			if p.tools != nil && p.tools.notes != "" {
				w.Header().Set(notesHeader, p.tools.says(p.tools.notes))
			}
			w.WriteHeader(http.StatusOK)
		}
		q = newSSEQueue(ans, func(b []byte) error {
			if _, err := w.Write(b); err != nil {
				return err
			}
			return rc.Flush()
		})
		return q.push(sseChunk(id, created, p.model, map[string]any{"role": "assistant", "content": ""}, nil, nil))
	}
	send := func(b []byte) error {
		if !headSent {
			if err := head(); err != nil {
				return err
			}
		}
		return q.push(b)
	}
	finish := func() { // after the engine is done: release it, then drain
		release()
		if q != nil {
			q.close()
		}
	}
	defer finish()
	if p.headFirst() {
		if err := head(); err != nil {
			info.errCode = "client_closed"
			s.metrics.Request(499)
			return
		}
	}
	var u utf8Stream
	// With logprobs every content chunk carries the entries of the tokens
	// whose text it ends: a token that stops inside a UTF-8 sequence waits
	// for the next one.
	var pending *TokenLogprob
	logprobs := logprobList{ans: ans}
	var over error // the answer has no more memory
	content := func(text string) []byte {
		if !p.logprobs {
			return sseChunk(id, created, p.model, map[string]any{"content": text}, nil, nil)
		}
		b := sseChunkLogprobs(id, created, p.model, text, logprobs.entries)
		logprobs.clear()
		return b
	}
	p.gen.OnLogprobs = func(t *TokenLogprob) { pending = t }
	trim := spaceTrim{p.trimSpace}
	pass := func(ds []toolDelta) error {
		for _, d := range ds {
			b := []byte(nil)
			if d.kind == 'c' {
				p.receipt.text(d.text)
				b = content(d.text)
			} else {
				b = sseChunk(id, created, p.model, p.tools.delta(d), nil, nil)
			}
			if err := send(b); err != nil {
				return err
			}
		}
		return nil
	}
	done, err := s.eng.Generate(ctx, &p.gen, func(id uint32, b []byte) error {
		p.receipt.token(id)
		p.sent++
		if p.tools != nil {
			// a stream keeps the calls for the receipt, and white space until more follows
			if over = ans.take(2*len(b) + 2*callCost(p.tools.next)); over != nil {
				return over
			}
			ds, shown := p.tools.token(b)
			if shown && pending != nil {
				over = logprobs.add(b, pending)
			}
			if pending = nil; over != nil {
				return over
			}
			return pass(ds)
		}
		if pending != nil {
			over = logprobs.add(b, pending)
			if pending = nil; over != nil {
				return over
			}
		}
		if text := u.push(p.cut(&trim, id, b)); text != "" {
			p.receipt.text(text)
			return send(content(text))
		}
		return nil
	})
	release() // the rest goes from memory
	p.timeUp(ctx, r, done, err, over)
	if done != nil {
		s.metrics.Generation(done)
		info.promptTokens, info.genTokens = int(done.NPrompt), int(done.NGen)
	}
	if r.Context().Err() != nil && !errors.Is(ctx.Err(), context.DeadlineExceeded) {
		info.stop = "cancelled"
		if s.draining.Load() { // cancelled by shutdown: tell the client if it is still there
			info.errCode = errShuttingDown.code
			s.metrics.Request(errShuttingDown.status)
			_ = send(sseError(errShuttingDown))
			_ = send(sseDone)
			return
		}
		info.errCode = "client_closed"
		s.metrics.Request(499)
		return
	}
	if err == nil && done.Stop == stopCancelled {
		if err = ctx.Err(); over != nil {
			err = over
		}
		if err == nil { // a write to the client failed, or it fell too far behind
			info.errCode, info.stop = "client_closed", "cancelled"
			if q != nil && errors.Is(q.failure(), errClientTooSlow) {
				info.errCode = "client_too_slow"
			}
			s.metrics.Request(499)
			return
		}
	}
	if receiptRefused(p.receipt, err) && !headSent {
		s.fail(w, r, errNoPromptIDs)
		return
	}
	if err != nil && !headSent { // nothing sent yet (a grammar request): a plain error answer
		s.fail(w, r, s.requestFailure(ctx, err, p))
		return
	}
	if err != nil {
		e := s.engineFailure(ctx, err)
		info.errCode = e.code
		s.metrics.Request(e.status)
		_ = send(sseError(e))
		_ = send(sseDone)
		return
	}
	reason := finishReason(done.Stop)
	if p.tools != nil {
		var ds []toolDelta
		ds, reason = p.tools.end(done.Stop)
		_ = pass(ds)
	}
	if text := u.flush(); text != "" || len(logprobs.entries) > 0 {
		p.receipt.text(text)
		_ = send(content(text))
	}
	info.stop = reason
	s.metrics.Request(http.StatusOK)
	_ = send(sseChunk(id, created, p.model, map[string]any{}, reason, nil))
	if p.includeUsage {
		_ = send(sseChunk(id, created, p.model, nil, nil, usage(done)))
	}
	if p.receipt != nil && p.receipt.complete(done) {
		_ = send(sseReceipt(id, created, p.model, p.receipt.finish(created, reason, p.tools)))
	}
	_ = send(sseDone)
}
