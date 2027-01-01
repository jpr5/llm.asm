package main

// tie replay RECEIPT REQUEST: run a request again with its receipt's settings and
// say match or no match (docs/RECEIPTS.md).

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"io"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/stdout"
	"math"
	"math/big"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/shown"
)

const receiptSpec = "replay-receipt/0"

// receiptFields are compared in this order. The names of the model and the context
// length may differ between two servers that give the same answer, so they are not here; nor is the file with the model's guessing
// layer (model.mtp_sha256), which changes no answer.
var receiptFields = []string{"spec", "arithmetic", "mode", "engine.name", "engine.version", "engine.commit", "model.sha256",
	"steering.sha256", "steering.content_sha256", "steering.alpha", "steering.layers",
	"model.ple_sha256", "settings.temperature", "settings.top_p", "settings.seed", "settings.max_tokens",
	"settings.thinking", "settings.reasoning_effort", "settings.prompt_date",
	"settings.kv", "prompt.tokens", "prompt.sha256",
	"output.tokens", "output.sha256", "output.finish_reason", "output.text_sha256", "output.stop_sha256", "output.reasoning_sha256", "output.calls_sha256"}

// decideFields are those of a receipt of /v1/decide.
var decideFields = []string{"spec", "route", "arithmetic", "mode", "engine.name", "engine.version", "engine.commit", "model.sha256",
	"steering.sha256", "steering.content_sha256", "steering.alpha", "steering.layers",
	"model.ple_sha256", "settings.prompt_date", "settings.kv", "prompt.tokens", "output.decisions", "output.decisions_sha256"}

// receiptKind is what differs between the receipts of the two routes: what the answer is made of, the fields that count
// it and hold its fingerprint, and all that are compared.
type receiptKind struct {
	route, of, count, sum string
	fields                []string
}

var (
	chatKind   = &receiptKind{"/v1/chat/completions", "output tokens", "output.tokens", "output.sha256", receiptFields}
	decideKind = &receiptKind{"/v1/decide", "decisions", "output.decisions", "output.decisions_sha256", decideFields}
)

// kindOf a receipt; nil: one for a route that this tool doesn't know.
func kindOf(rec any) *receiptKind {
	switch route := field(rec, "route"); {
	case route == nil:
		return chatKind
	case equal(route, decideKind.route):
		return decideKind
	}
	return nil
}

var receiptMayLack = []string{"steering.sha256", "steering.content_sha256", "steering.alpha", "steering.layers", // a model that nothing steers
	"model.ple_sha256", "settings.reasoning_effort", "settings.prompt_date",
	"output.text_sha256",                                                   // up to v0.8.6
	"output.stop_sha256", "output.reasoning_sha256", "output.calls_sha256"} // an answer without them

var receiptWhy = map[string]string{
	"arithmetic":  "exact mode's arithmetic is defined differently there: replay on the release that made the receipt",
	"engine":      "replay on the release that made the receipt",
	"model":       "not the model file the receipt was made with",
	"prompt":      "the model read other tokens: another chat template",
	"steering":    "the two answers are from a model steered differently, or only one was steered at all (docs/STEERING.md)",
	"settings.kv": "start the server with TIE_ENGINE_ARGS=--kv and the receipt's value",
}

// correctedAt: the release that corrected an error in an arithmetic version without a
// new number (docs/EXACT.md, "Corrections to 0.1").
var correctedAt = map[string][3]int{"tie-exact/0.1": {0, 8, 6}}

var (
	releaseOf = regexp.MustCompile(`^v?(\d+)\.(\d+)\.(\d+)`)
	exact0    = regexp.MustCompile(`^tie-exact/0\.\d+$`)
	kvName    = regexp.MustCompile(`^[a-z0-9_]+$`)
)

// corrected is what to say when the two receipts' tokens differ, and one engine is
// from before a correction and the other is not.
func corrected(rec, now any) string {
	arithmetic := plain(field(rec, "arithmetic"))
	at, ok := correctedAt[arithmetic]
	if !ok || !equal(field(rec, "arithmetic"), field(now, "arithmetic")) {
		return ""
	}
	before := func(r any) bool {
		m := releaseOf.FindStringSubmatch(plain(field(r, "engine.version")))
		if m == nil {
			return false
		}
		var v [3]int
		for i := range v {
			v[i], _ = strconv.Atoi(m[i+1]) // too long a number: the largest int
		}
		return slices.Compare(v[:], at[:]) < 0
	}
	old := before(rec)
	if old == before(now) {
		return ""
	}
	on := "that release or a later one"
	if old {
		on = "the release that made it, " + plain(field(rec, "engine.version"))
	}
	return fmt.Sprintf("  this alone does not mean that the receipt or the answer was changed: release %d.%d.%d corrected errors of %s, and an\n"+
		"  answer that hit one gives other tokens since then. Replay it on %s to be sure\n"+
		"  (docs/EXACT.md, \"Corrections to 0.1\")", at[0], at[1], at[2], arithmetic, on)
}

// cutShort is what to say when the replay's answer ended because that server's context was full, and the receipt's
// server had a longer one: then the answer isn't checked to its end, which is no sign of a change.
func cutShort(rec, now any) string {
	n := func(r any, f string) float64 {
		x, ok := number(field(r, f))
		if !ok {
			return 0
		}
		v, _ := x.Float64()
		return v
	}
	had, has := n(rec, "settings.context"), n(now, "settings.context")
	if has <= 0 || had <= has || n(now, "prompt.tokens")+n(now, "output.tokens") < has || n(now, "output.tokens") >= n(rec, "output.tokens") ||
		plain(field(now, "output.finish_reason")) != "length" {
		return ""
	}
	return fmt.Sprintf("  this alone does not mean that the receipt or the answer was changed: the replay's answer ended where that server's\n"+
		"  context of %.0f tokens was full, and the receipt's server had %.0f. Start the server with TIE_CTX_LEN=%.0f. If it still\n"+
		"  takes fewer, its memory or the model file's own context is the limit (docs/RECEIPTS.md)", has, had, had)
}

// answerChoices are an answer's choices, as they are; none for a stream's chunks, which have no message.
func answerChoices(answer any) []any {
	v := field(answer, "choices")
	if v == nil {
		return nil
	}
	choices, ok := v.([]any)
	if !ok {
		return []any{v} // like no answer of a server's: it differs from every one
	}
	if !slices.ContainsFunc(choices, func(c any) bool { return !isChunk(c) }) {
		return nil
	}
	return choices
}

// isChunk: a choice with a delta and nothing beside it that a program could show as the answer.
func isChunk(c any) bool {
	o, ok := c.(*object)
	return ok && slices.Contains(o.keys, "delta") && !slices.ContainsFunc(o.keys, func(k string) bool {
		return !slices.Contains([]string{"index", "delta", "finish_reason", "logprobs"}, k)
	})
}

// withoutIDs: calls without their ids, which the server makes up anew for each answer.
func withoutIDs(calls any) any {
	list, ok := calls.([]any)
	if !ok {
		return calls
	}
	out := make([]any, len(list))
	for i, c := range list {
		if o, ok := c.(*object); ok {
			n := &object{at: map[string]any{}}
			for _, k := range o.keys {
				if _, text := o.get(k).(string); k != "id" || !text {
					n.set(k, o.get(k))
				}
			}
			c = n
		}
		out[i] = c
	}
	return out
}

// firstChanged finds the first thing in which two answers' choices differ, the text before all others. Whether there is one
// is said by itself: a name is for the message alone, and whoever wrote the answer chose it.
func firstChanged(have, want []any) (name string, changed bool) {
	for i := range max(len(have), len(want)) {
		at := ""
		if i > 0 {
			at = fmt.Sprintf("choices[%d].", i)
		}
		if i >= len(have) || i >= len(want) {
			return fmt.Sprintf("choices[%d]", i), true
		}
		h, ok1 := have[i].(*object)
		w, ok2 := want[i].(*object)
		if !ok1 || !ok2 {
			return fmt.Sprintf("choices[%d]", i), true
		}
		if k, changed := messageChanged(h, w); changed {
			return at + k, true
		}
		if !sameMember(h, w, "finish_reason") {
			return at + "finish_reason", true
		}
		// what else a program could show. The log-probabilities aren't asked for again, and a note says so
		for _, k := range slices.Sorted(slices.Values(h.keys)) {
			if !slices.Contains([]string{"index", "message", "finish_reason", "logprobs"}, k) && !sameMember(h, w, k) {
				return fmt.Sprintf("choices[%d].%s", i, k), true
			}
		}
	}
	return "", false
}

// messageChanged is firstChanged for the messages of two choices.
func messageChanged(have, want *object) (name string, changed bool) {
	h, ok1 := have.get("message").(*object)
	w, ok2 := want.get("message").(*object)
	if !ok1 || !ok2 {
		return "message", !sameMember(have, want, "message")
	}
	if !sameMember(h, w, "content") {
		return "text", true
	}
	for _, k := range slices.Sorted(slices.Values(slices.Concat(h.keys, w.keys))) {
		if k == "tool_calls" {
			_, inHave := h.at[k]
			_, inWant := w.at[k]
			if inHave == inWant && equal(withoutIDs(h.get(k)), withoutIDs(w.get(k))) {
				continue
			}
		} else if sameMember(h, w, k) {
			continue
		}
		if k == "" || k == "text" { // the text is the message's content
			k = "message." + dump(k, ", ", ": ")
		}
		return k, true
	}
	return "", false
}

// sameMember: both have it, with the same value, or neither has it.
func sameMember(a, b *object, k string) bool {
	x, inA := a.at[k]
	y, inB := b.at[k]
	return inA == inB && equal(x, y)
}

// loadReceipt reads the receipt, and what the answer says when the file is the whole answer: a chat's choices, or the
// decisions of /v1/decide. noWords: the file is an answer, or a part of one, with nothing in it to compare.
func loadReceipt(path string) (receipt *object, says []any, decided *verify.Decisions, noWords bool, err error) {
	var b []byte
	if path == "-" {
		b, err = io.ReadAll(os.Stdin)
	} else {
		b, err = os.ReadFile(path)
	}
	if err != nil {
		return nil, nil, nil, false, err
	}
	v, err := readOnce(b)
	if err != nil {
		return nil, nil, nil, false, fmt.Errorf("%s: %v", path, err)
	}
	choices, inAnswer := answerChoices(v), false
	rec, _ := v.(*object)
	top := rec
	if rec != nil {
		for _, k := range rec.keys { // Go's programs read "Choices" as choices, and would show that
			if k != "choices" && strings.EqualFold(k, "choices") {
				return nil, nil, nil, false, fmt.Errorf("%s: the answer is under %s, and not under choices", path, dump(k, ", ", ": "))
			}
		}
	}
	if rec != nil && !slices.Contains(rec.keys, "spec") {
		rec, _ = rec.get("receipt").(*object)
		inAnswer = true
	}
	if rec == nil || !slices.Contains(rec.keys, "spec") {
		return nil, nil, nil, false, fmt.Errorf("%s holds no receipt", path)
	}
	if spec, ok := rec.get("spec").(string); spec != receiptSpec {
		if spec = plain(rec.get("spec")); ok {
			spec = "'" + spec + "'"
		}
		return nil, nil, nil, false, fmt.Errorf("%s: receipt format %s; this tool reads '%s'", path, spec, receiptSpec)
	}
	kind := kindOf(rec)
	if kind == nil {
		return nil, nil, nil, false, fmt.Errorf("%s: a receipt for %s, which this tool doesn't know", path, dump(field(rec, "route"), ", ", ": "))
	}
	for _, f := range kind.fields {
		if !slices.Contains(receiptMayLack, f) && field(rec, f) == nil {
			return nil, nil, nil, false, fmt.Errorf("%s: the receipt has no %s", path, f)
		}
	}
	if kind == decideKind {
		if decided, err = verify.ReadDecisions(b); err != nil {
			return nil, nil, nil, false, fmt.Errorf("%s: %v", path, err)
		}
		return rec, nil, decided, inAnswer && decided == nil, nil
	}
	for _, k := range top.keys {
		if strings.EqualFold(k, "decisions") && inAnswer {
			return nil, nil, nil, false, fmt.Errorf("%s: it has %s, which a chat's receipt doesn't cover", path, dump(k, ", ", ": "))
		}
	}
	return rec, choices, nil, inAnswer && len(choices) == 0, nil
}

// replayBody is the request again, with every setting as the receipt has it.
func replayBody(raw []byte, rec *object) ([]byte, error) {
	v, err := readJSON(raw)
	if err != nil {
		return nil, err
	}
	body, ok := v.(*object)
	if !ok {
		return nil, errors.New("it is no JSON object")
	}
	for _, k := range []string{"model", "max_completion_tokens", "chat_template_kwargs", "stream", "stream_options", "logprobs", "top_logprobs", "reasoning_effort", "prompt_cache_key"} {
		body.drop(k)
	}
	s := rec.get("settings").(*object) // loadReceipt has read fields of it
	if kindOf(rec) == decideKind {
		body.drop("prompt_date")
		if v, ok := s.at["prompt_date"]; ok {
			body.set("prompt_date", v)
		}
		body.set("receipt", true)
		return []byte(dump(body, ", ", ": ")), nil
	}
	for _, k := range []string{"temperature", "top_p", "seed", "max_tokens"} {
		body.set(k, s.get(k))
	}
	body.set("think", s.get("thinking"))
	body.set("receipt", true)
	for _, k := range []string{"reasoning_effort", "prompt_date"} {
		if v, ok := s.at[k]; ok {
			body.set(k, v)
		}
	}
	return []byte(dump(body, ", ", ": ")), nil
}

type replayer struct {
	url, token, engine, model, ple, mtp, server, save string
	plain                                             bool           // --plain-http
	own                                               *x509.CertPool // of the server that local has started
	steer                                             steerFlags
}

// ownCertificate makes a key and a certificate for the server that local starts, in dir, and gives what a
// client has to trust to talk to that server and to no other.
func ownCertificate(dir string) (*x509.CertPool, error) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return nil, err
	}
	now := time.Now()
	t := &x509.Certificate{SerialNumber: big.NewInt(1), Subject: pkix.Name{CommonName: "tie replay"}, IPAddresses: []net.IP{net.IPv4(127, 0, 0, 1)},
		NotBefore: now.Add(-time.Hour), NotAfter: now.Add(7 * 24 * time.Hour),
		KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
	der, err := x509.CreateCertificate(rand.Reader, t, t, &key.PublicKey, key)
	if err != nil {
		return nil, err
	}
	priv, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		return nil, err
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		return nil, err
	}
	for name, b := range map[string]*pem.Block{"tls.crt": {Type: "CERTIFICATE", Bytes: der}, "tls.key": {Type: "PRIVATE KEY", Bytes: priv}} {
		if err := os.WriteFile(filepath.Join(dir, name), pem.EncodeToMemory(b), 0o600); err != nil {
			return nil, err
		}
	}
	pool := x509.NewCertPool()
	pool.AddCert(cert)
	return pool, nil
}

// freePort is an address on this machine that nobody has now.  Whoever gives it on has to be ready for its being taken.
var freePort = func() (string, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	defer l.Close()
	return l.Addr().String(), nil
}

// local starts the Go server with the given engine and model on a free local port. stop ends it.
//
// The port is free when it is chosen, and another program on this machine can take it before the server
// does. So the server gets a certificate made for this one start, and nothing is asked or
// told before whoever answers has shown that it has the key.
// If somebody else has it by then, another port is tried: two replays at once choose the same one now and then.
func (a *replayer) local(kv string) (url string, stop func(), err error) {
	for range 5 {
		if url, stop, err = a.localAt(kv); !errors.As(err, new(portTaken)) {
			break
		}
	}
	return
}

// portTaken: another program has the port that was free when it was chosen
type portTaken string

func (at portTaken) Error() string {
	return "another program on this machine answers at " + string(at) + ", the port that the server was to have: try again"
}

func (a *replayer) localAt(kv string) (url string, stop func(), err error) {
	server := a.server
	if server == "" {
		dir := ownBuild()
		if dir == "" {
			return "", nil, errors.New("--engine needs --server, the server to start with it: this tie wasn't made in a checkout, where the two are side by side (make server tie)")
		}
		server = filepath.Join(dir, "server", "server")
	}
	files := []string{server, a.engine, a.model}
	if a.ple != "" {
		files = append(files, a.ple)
	}
	if a.mtp != "" {
		files = append(files, a.mtp)
	}
	for _, f := range files {
		if !exists(f) {
			return "", nil, fmt.Errorf("%s not found (make server; make)", f)
		}
	}
	if !kvName.MatchString(kv) { // it goes on the engine's command line
		return "", nil, fmt.Errorf("the receipt's settings.kv is %s: no such cache", dump(kv, ", ", ": "))
	}
	addr, err := freePort()
	if err != nil {
		return "", nil, err
	}
	if !strings.ContainsRune(server, filepath.Separator) {
		server = "." + string(filepath.Separator) + server // the file that was looked at, not one in PATH
	}
	keys, err := os.MkdirTemp("", "tie-replay-") // for this user alone
	if err != nil {
		return "", nil, err
	}
	clean := func() { os.RemoveAll(keys) }
	defer func() {
		if err != nil {
			clean()
		}
	}()
	if a.own, err = ownCertificate(keys); err != nil {
		return "", nil, err
	}
	secret := make([]byte, 32)
	if _, err = rand.Read(secret); err != nil {
		return "", nil, err
	}
	a.token = hex.EncodeToString(secret) // the server's own, and not the user's for some other server
	c := exec.Command(server, "-listen", addr, "-engine", a.engine, "-model", a.model, "-exact", "-engine-args", "--exact --kv "+kv)
	if a.ple != "" {
		c.Args = append(c.Args, "-ple", a.ple)
	}
	if a.mtp != "" {
		c.Args = append(c.Args, "-mtp", a.mtp)
	}
	if a.steer.file != "" {
		c.Args = append(c.Args, "-steering", "1", "-steer", a.steer.file, "-steer-alpha", a.steer.alpha)
	}
	c.Env = slices.DeleteFunc(os.Environ(), func(e string) bool {
		k, _, _ := strings.Cut(e, "=")
		return slices.Contains([]string{"TIE_API_KEY", "TIE_API_KEY_FILE", "TIE_NO_API_KEY", "TIE_ENGINE_ARGS", "TIE_PLE_PATH", "TIE_MTP_PATH", "TIE_STEERING", "TIE_STEER", "TIE_STEER_ALPHA", "TIE_STEER_DIR", "TIE_STEER_DEFAULT", "TIE_STEER_MAX", "TIE_TLS_CERT", "TIE_TLS_KEY", "TIE_TLS_CLIENT_CA", "TIE_API_KEY"}, k)
	})
	c.Env = append(c.Env, "TIE_API_KEY="+a.token, "TIE_TLS_CERT="+filepath.Join(keys, "tls.crt"), "TIE_TLS_KEY="+filepath.Join(keys, "tls.key"))
	var stderr bytes.Buffer
	c.Stderr = &stderr
	if err = c.Start(); err != nil {
		return "", nil, err
	}
	ended := make(chan struct{})
	go func() { c.Wait(); close(ended) }()
	stop = func() {
		if c.Process.Signal(syscall.SIGTERM) != nil {
			c.Process.Kill()
		}
		<-ended
		clean()
	}
	url = "https://" + addr
	look := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{TLSClientConfig: &tls.Config{RootCAs: a.own}, DisableKeepAlives: true},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	for {
		resp, e := look.Get(url + "/readyz")
		if e == nil {
			resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return url, stop, nil
			}
		}
		if notTLS, cert := new(tls.RecordHeaderError), new(tls.CertificateVerificationError); errors.As(e, notTLS) || errors.As(e, &cert) {
			stop()
			return "", nil, portTaken(addr)
		}
		select {
		case <-ended:
			if strings.Contains(strings.ToLower(stderr.String()), "address already in use") {
				return "", nil, portTaken(addr)
			}
			s := []rune(strings.TrimSpace(stderr.String()))
			return "", nil, fmt.Errorf("the server stopped: %s", string(s[max(0, len(s)-600):]))
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// ask sends the request and returns the answer.
func (a *replayer) ask(url, route string, body []byte) (any, error) {
	req, err := http.NewRequest("POST", strings.TrimRight(url, "/")+route, bytes.NewReader(body))
	if err != nil {
		return nil, shown.Error(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Cache-Control", "no-cache") // the whole prompt read anew: nothing kept from another request has a part in it
	if a.token != "" {
		if err := openWay(url, a.plain); err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+a.token)
	}
	c := newClient(false).http
	c.Timeout = time.Hour
	if a.own != nil {
		c.Transport.(*http.Transport).TLSClientConfig.RootCAs = a.own
	} else if f := os.Getenv("SSL_CERT_FILE"); f != "" { // Go looks at it by itself, but not on a Mac
		b, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(b) {
			return nil, fmt.Errorf("SSL_CERT_FILE: %s has no certificate", f)
		}
		c.Transport.(*http.Transport).TLSClientConfig.RootCAs = pool
	}
	c.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse } // the token stays here
	resp, err := c.Do(req)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", shown.URL(url), shown.Error(err))
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, fmt.Errorf("%s: %v", url, err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("the server refused the replay (%d): %s", resp.StatusCode, strings.TrimSpace(strings.ToValidUTF8(string(b), "\ufffd")))
	}
	v, err := readJSON(b)
	if err != nil {
		return nil, fmt.Errorf("the server's answer: %v", err)
	}
	return v, nil
}

func cmdReplay(args []string) (bool, error) {
	fs := flag.NewFlagSet("replay", flag.ExitOnError)
	fs.Usage = func() {
		fmt.Fprintln(fs.Output(), "usage: tie replay RECEIPT REQUEST --url URL [--token T] [--model FILE] [--ple FILE] [--mtp FILE] [--save FILE]\n"+
			"       tie replay RECEIPT REQUEST --engine ASM-LLM --model FILE [--ple FILE] [--mtp FILE] [--server SERVER] [--save FILE]\n"+
			"RECEIPT: the receipt, or the answer that carried it (- : stdin); REQUEST: the request body as sent")
		fs.PrintDefaults()
	}
	var a replayer
	oneVar(fs, &a.url, "url", "the server to ask")
	fs.StringVar(&a.token, "token", settings.Get("TIE_API_KEY"), "bearer token (env TIE_API_KEY)")
	fs.BoolVar(&a.plain, "plain-http", false, plainHelp)
	oneVar(fs, &a.engine, "engine", "an asm-llm binary: start the server here with it")
	oneVar(fs, &a.model, "model", "the model file: with --engine the one to run, with --url one that the receipt has to name")
	oneVar(fs, &a.ple, "ple", "the same for the PLE table, a Qwen4 model's second file")
	oneVar(fs, &a.mtp, "mtp", "the same for the file with the model's guessing layer; a replay without it gives the same answer")
	oneVar(fs, &a.steer.file, "steer", "the steering file: with --engine the one to steer with, with --url one that the receipt has to name")
	oneVar(fs, &a.server, "server", "with --engine: the server binary (default, for a tie that make wrote to build/: build/server/server)")
	oneVar(fs, &a.save, "save", "write the replay's own receipt")
	var files []string
	for fs.Parse(args); fs.NArg() > 0; fs.Parse(args) { // options before, between and after the two files
		files, args = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	switch {
	case len(files) != 2:
		return false, errors.New("replay needs two files: RECEIPT REQUEST")
	case a.url != "" && (a.engine != "" || a.server != ""):
		return false, errors.New("--engine and --server start a server here, --url asks one that runs: give one of them")
	case a.server != "" && a.engine == "":
		return false, errors.New("--server needs --engine")
	}
	return a.run(files[0], files[1])
}

// without is a JSON object's text without one of its members.
func without(body []byte, key string) ([]byte, error) {
	v, err := readJSON(body)
	if err != nil {
		return nil, err
	}
	o, ok := v.(*object)
	if !ok {
		return nil, errors.New("it is no JSON object")
	}
	o.drop(key)
	return []byte(dump(o, ", ", ": ")), nil
}

// steering holds the steering file at hand to the receipt's, before anything runs.
func (a *replayer) steering(rec *object, receipt string) (bool, error) {
	sum := field(rec, "steering.sha256")
	if a.steer.file == "" {
		if sum != nil && a.url == "" {
			stdout.Printf("NO MATCH: steering: %s is from a steered model: file %s, alpha %s, layers %s\n  without that file the answer can't be made again: --steer FILE\n", receipt,
				plain(sum), plain(field(rec, "steering.alpha")), plain(field(rec, "steering.layers")))
			return false, nil
		}
		return true, nil
	}
	if sum == nil {
		stdout.Printf("NO MATCH: steering: --steer is given, and %s is from a model that nothing steered\n", receipt)
		return false, nil
	}
	a.steer.alpha = plain(field(rec, "steering.alpha")) // the receipt's: the file's own may be another
	_, i, err := a.steer.read()
	if err != nil {
		return false, fmt.Errorf("--steer: %v", err)
	}
	for _, f := range [][2]string{{"sha256", i.SHA256}, {"content_sha256", i.Content}, {"alpha", string(i.Alpha)}, {"layers", i.Layers}} {
		if want := field(rec, "steering."+f[0]); !equal(want, f[1]) && plain(want) != f[1] {
			stdout.Printf("NO MATCH: steering.%s: the receipt has %s, %s has %s\n  not the steering the receipt was made with\n", f[0], plain(want), a.steer.file, f[1])
			return false, nil
		}
	}
	return true, nil
}

// run says whether they match; an error means that the replay could not be run.
func (a *replayer) run(receipt, request string) (bool, error) {
	say := func(format string, v ...any) { stdout.Printf(format+"\n", v...) }
	js := func(v any) string { return dump(v, ", ", ": ") }
	rec, choices, decided, noWords, err := loadReceipt(receipt)
	if err != nil {
		return false, err
	}
	kind := kindOf(rec)
	raw, err := os.ReadFile(request)
	if err != nil {
		return false, err
	}
	h := sha256.Sum256(raw)
	if got, want := hex.EncodeToString(h[:]), field(rec, "input.sha256"); !equal(got, want) {
		say("NO MATCH: input.sha256: the receipt has %s, %s has %s", plain(want), request, got)
		say("  not the request the receipt was made for (it must be the body as sent, byte for byte)")
		return false, nil
	}
	// the files at hand: with --url, what the server says of its own proves nothing about them
	for _, f := range []struct{ name, file string }{{"model.sha256", a.model}, {"model.ple_sha256", a.ple}, {"model.mtp_sha256", a.mtp}} {
		if f.file == "" {
			continue
		}
		if st, err := os.Stat(f.file); err != nil || !st.Mode().IsRegular() {
			return false, fmt.Errorf("%s not found", f.file)
		}
		got, err := sumOf(f.file, a.model, a.ple)
		if err != nil {
			return false, err
		}
		if want := field(rec, f.name); !equal(got, want) {
			has := "none"
			if want != nil && want != "" {
				has = plain(want)
			} else if is := field(rec, strings.TrimSuffix(f.name, "_sha256")); f.name != "model.sha256" && is != nil {
				has += " (" + plain(is) + ")"
			}
			say("NO MATCH: %s: the receipt has %s, %s has %s", f.name, has, f.file, got)
			say("  not the file the receipt was made with")
			return false, nil
		}
	}
	if ok, err := a.steering(rec, receipt); !ok || err != nil {
		return ok, err
	}
	body, err := replayBody(raw, rec)
	if err != nil {
		return false, fmt.Errorf("%s: %v", request, err)
	}
	url := a.url
	if url == "" { // the server that is started here steers every request as the receipt says, so the request doesn't choose
		if body, err = without(body, "steering"); err != nil {
			return false, fmt.Errorf("%s: %v", request, err)
		}
		if a.engine == "" || a.model == "" {
			return false, errors.New("replay needs --url, or --engine and --model")
		}
		var stop func()
		if url, stop, err = a.local(plain(field(rec, "settings.kv"))); err != nil {
			return false, err
		}
		defer stop()
	}
	answer, err := a.ask(url, kind.route, body)
	if err != nil {
		return false, err
	}
	now, ok := field(answer, "receipt").(*object)
	if !ok {
		return false, errors.New("the server's answer has no receipt (a release from before receipts?)")
	}
	if a.save != "" {
		if err := os.WriteFile(a.save, []byte(dump(now, ",", ":")), 0o644); err != nil {
			return false, err
		}
	}
	for _, f := range kind.fields {
		want, have := field(rec, f), field(now, f)
		if f == "output.text_sha256" && (want == nil || have == nil) {
			continue // one of the two releases does not write it
		}
		if equal(want, have) {
			continue
		}
		say("NO MATCH: %s: the receipt has %s, the replay %s", f, js(want), js(have))
		group, _, _ := strings.Cut(f, ".")
		why := receiptWhy[f]
		if why == "" {
			why = receiptWhy[group]
		}
		if f == "arithmetic" && (exact0.MatchString(plain(want)) || exact0.MatchString(plain(have))) {
			why += "\n  a version 0.N is from before the final release: the arithmetic can change in any release, and an " +
				"answer replays only on the same 0.N"
		}
		if f == "engine.version" {
			const compiled = "an image whose engine or server somebody compiled, not release"
			if v, own := strings.CutSuffix(plain(want), verify.OwnMark); own {
				why = fmt.Sprintf("the receipt is from %s %s's: replay with that image", compiled, v)
			} else if v, own := strings.CutSuffix(plain(have), verify.OwnMark); own {
				why += fmt.Sprintf(".  The server is %s %s's", compiled, v)
			}
		}
		if why != "" {
			say("  %s", why)
		}
		same := equal(field(rec, kind.sum), field(now, kind.sum))
		if group != "output" {
			say("  the %s are %s", kind.of, map[bool]string{true: "the same", false: "different"}[same])
		}
		if c := corrected(rec, now); !same && c != "" {
			say("%s", c)
		}
		if c := cutShort(rec, now); !same && c != "" {
			say("%s", c)
		}
		return false, nil
	}
	text := ""
	if len(choices) > 0 {
		if f, changed := firstChanged(choices, answerChoices(answer)); changed {
			f = printable(f)
			say("NO MATCH: %s: the replay's tokens are the receipt's, but its %s is not the one in %s", f, f, receipt)
			say("  the receipt holds the tokens' fingerprint, not the text: the answer was changed after it was made")
			return false, nil
		}
		text = ", and the same text"
	}
	if decided != nil {
		if !equal(decided.SHA256, field(rec, kind.sum)) {
			say("NO MATCH: decisions: the replay's are the receipt's, but those in %s are others", receipt)
			say("  the answer was changed after it was made")
			return false, nil
		}
		text = ", and the answer has the same"
	}
	say("MATCH: %s %s, sha256 %s%s", plain(field(rec, kind.count)), kind.of, plain(field(rec, kind.sum)), text)
	switch {
	case noWords && kind == decideKind:
		say("  note: there are no decisions in %s to compare", receipt)
	case noWords:
		say("  note: only the tokens were compared: there is no text in %s", receipt)
	}
	if slices.ContainsFunc(choices, func(c any) bool { return field(c, "logprobs") != nil }) {
		say("  note: the log-probabilities in %s were not compared", receipt)
	}
	asked, _ := readJSON(raw) // replayBody has read it
	asks := [][2]string{{"prompt_date", "prompt_date"}, {"temperature", "temperature"}, {"top_p", "top_p"}, {"seed", "seed"}, {"max_tokens", "max_tokens"},
		{"max_completion_tokens", "max_tokens"}, {"think", "thinking"}}
	if kind == decideKind {
		asks = asks[:1]
	}
	for _, k := range asks {
		want, have := field(asked, k[0]), field(rec, "settings."+k[1])
		if want != nil && !equal(want, have) && !nearly(want, have) {
			say("  note: the request asks for %s %s, and the answer was made with %s", k[0], js(want), js(have))
		}
	}
	if a.url != "" && a.model == "" {
		say("  note: that it ran this model file is the server's word: --model FILE compares yours with the receipt")
	} else if ple := field(rec, "model.ple_sha256"); a.url != "" && ple != nil && ple != "" && a.ple == "" {
		say("  note: that it ran this PLE table is the server's word: --ple FILE compares yours with the receipt")
	}
	if mtp := field(rec, "model.mtp_sha256"); mtp != nil && mtp != "" && a.mtp == "" {
		say("  note: it was made with a guessing layer from a file of its own, sha256 %s: that changes no answer, and --mtp FILE compares yours with the receipt", plain(mtp))
	}
	if slices.Contains(rec.keys, "signature") {
		say("  note: a replay does not check the receipt's signature: tie verify --receipt does")
	}
	if equal(field(rec, "engine.version"), "unknown") || equal(field(rec, "engine.commit"), "unknown") {
		say("  note: the server does not know its version or commit, so the engines were not compared in full")
	}
	return true, nil
}

// nearly: the engine's floats have 32 bits.
func nearly(want, have any) bool {
	w, ok := want.(json.Number)
	if !ok || !isFloat(w) {
		return false
	}
	x, ok1 := number(want)
	y, ok2 := number(have)
	if !ok1 || !ok2 {
		return false
	}
	a, _ := x.Float64()
	b, _ := y.Float64()
	return math.Abs(a-b) <= 1e-6*math.Abs(a)
}
