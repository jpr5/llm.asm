// Command server is the HTTP front end for the asm-llm engine: it runs
// `asm-llm --worker` as a supervised child and serves an OpenAI-compatible
// chat completions API. Standard library only; built with -tags attest it adds go-tpm
// and go-sev-guest for attestation (attest.go, on where the machine can prove something).
package main

import (
	"context"
	"crypto/tls"
	"crypto/x509"
	"errors"
	"flag"
	"fmt"
	"io"
	stdlog "log"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// Config: every flag also reads an environment variable (flag wins).
type Config struct {
	Listen             string
	EnginePath         string
	EngineRun          string
	EngineArgs         string
	Exact              bool        // TIE_EXACT / -exact: never turn on --fast-prompt by itself
	DefaultMode        string      // ENGINE_DEFAULT_MODE: the image's mode when the user chose none (the GPU container: fast); empty: by the CPU
	PromptMode         string      // exact, fast, fast-prompt or fast-native, as chosen at start (choosePromptMode)
	Verify             bool        // TIE_VERIFY / -verify: 1 (default) or 0, the model check at start (modelcheck.go)
	modelFiles         []modelFile // the model's files as they were at start (receipt.go)
	ModelCheck         string      // its result: verified, unverified or off
	ModelPath          string
	ModelName          string
	PLEPath            string // a Qwen4 model's PLE table (ple.go); empty: none
	SteerPath          string // the steering file (steer.go); empty: none
	SteerAlpha         string // its strength; empty: the file's own
	steering           *steering
	DraftModel         string // speculative decoding: the draft model's file (off when empty)
	DraftK             int    // drafts per verify pass
	DraftPMin          float64
	DraftAdapt         bool // pick the drafts per pass by measured time (DRAFT_K the most)
	Threads            int
	Workers            int
	Slots              int
	SlotsAuto          bool // SLOTS=auto, as in the NVIDIA container: 4, or what the engine makes of it
	CtxLen             int
	QueueSize          int
	MaxConns           int            // open connections (connlimit.go)
	TrustedProxies     []netip.Prefix // load balancers whose X-Forwarded-For names the client (client.go)
	MaxPending         int            // requests that may be read and parsed at once; 0: Workers*Slots+pendingBodies
	RequestTimeout     time.Duration
	QueueTimeout       time.Duration // 0: RequestTimeout counts the wait too (clock.go)
	ShutdownTimeout    time.Duration
	StartupTimeout     time.Duration
	startupSet         bool // StartupTimeout was given (startupTimeout)
	ctxSet             bool // CtxLen was given
	CancelTimeout      time.Duration
	WriteTimeout       time.Duration
	MaxBodyBytes       int64
	AnswerMemory       int64 // bytes that all answers together may keep (budget.go); 0: answerMemory
	MaxMessages        int
	DefaultMaxTokens   int
	DefaultTemperature float64
	DefaultTopP        float64
	RetryAfter         int
	LogFormat          string
	TLSCert            string
	TLSKey             string
	TLSClientCA        string
	TLSReload          time.Duration
	APIKey             string // the bearer token itself, from -api-key or the file
	APIKeyFile         string
	NoAPIKey           bool   // NO_API_KEY: no bearer token, on purpose
	PromptCache        string // PROMPT_CACHE: for whom the start of a prompt is kept (keep.go)
	KevHead            string // head file of a Kev model: enables POST /v1/systemone
	BuildManifest      string // build manifest of the image (tie build): served at GET /v1/build
	Attest             bool   // TIE_ATTEST=1: measure at start, serve GET /v1/attestation, or don't start (attest.go)
	AttestTry          bool   // TIE_ATTEST not set: the same where the machine can prove something, and start in any case (attest_auto.go)
	AttestTPM          string // TPM device
	AttestPlatform     string // auto, azure (vTPM + HCL report), sev-snp (/dev/sev-guest), tdx (configfs-tsm), nitrotpm (AWS), google-vtpm (Google, NVIDIA)
	AttestEventLog     string // google-vtpm: the firmware's boot log
	AttestTSM          string // configfs-tsm report entry for tdx, "" = make them
	AttestPCR          int    // PCR the measurements are extended into (8..15)
	AttestOpen         bool   // GET /v1/attestation without the token
	AttestMachineFile  string // the secret that the machine was started with (attest.MachineBinding)
	AttestMachine      []byte // what is in it, read by startAttestation

	attesting bool              // this start attests: findProof's answer
	sums      map[string][]byte // the sha256 of the model's files, by path, where this start attests (modelcheck.go)
}

func env(name, def string) string {
	if v, ok := os.LookupEnv(name); ok {
		return v
	}
	return def
}

// errNoAttest: TIE_ATTEST on a server built without -tags attest.
var errNoAttest = errors.New("this server was built without attestation (go build -tags attest has it, and so do the images)")

// errNoReceipts: TIE_RECEIPTS, a setting of old builds.
var errNoReceipts = errors.New(`TIE_RECEIPTS is no longer a setting: a request asks for its receipt ("receipt": true), and a server with TIE_ATTEST=1 signs it (docs/RECEIPTS.md)`)

// emptyProtection: a setting that protects the server, given but empty (a
// secret that did not arrive, a variable the shell does not have), is an error
// and never means "off". Without a bearer token on purpose: NO_API_KEY=1.
func emptyProtection(c Config, given map[string]bool) error {
	for _, p := range []struct{ flag, env, v, without string }{
		{"api-key", "API_KEY", c.APIKey, "set NO_API_KEY=1 to serve everyone who reaches the port"},
		{"api-key-file", "API_KEY_FILE", c.APIKeyFile, "set NO_API_KEY=1 to serve everyone who reaches the port"},
		{"tls-cert", "TLS_CERT", c.TLSCert, "leave it out to serve plain HTTP"},
		{"tls-key", "TLS_KEY", c.TLSKey, "leave it out to serve plain HTTP"},
		{"tls-client-ca", "TLS_CLIENT_CA", c.TLSClientCA, "leave it out to ask nobody for a client certificate"},
		{"attest-machine-secret-file", "ATTEST_MACHINE_SECRET_FILE", c.AttestMachineFile, "leave it out to attest without it"},
	} {
		if p.v != "" || c.NoAPIKey && (p.env == "API_KEY" || p.env == "API_KEY_FILE") {
			continue
		}
		name := p.env
		if given[p.flag] {
			name = "-" + p.flag
		} else if _, set := os.LookupEnv(p.env); !set {
			continue
		}
		return fmt.Errorf("%s is given but empty, so the server does not start (did a secret not arrive?): give it a value, or %s", name, p.without)
	}
	if c.NoAPIKey && (c.APIKey != "" || c.APIKeyFile != "") {
		return errors.New("NO_API_KEY=1 (-no-api-key) and a token are both given: leave one of them out")
	}
	return nil
}

func parseConfig(args []string, out io.Writer) (Config, bool, error) {
	var c Config
	fs := flag.NewFlagSet("server", flag.ContinueOnError)
	fs.SetOutput(out)
	str := func(p *string, name, envName, def, usage string) {
		fs.StringVar(p, name, env(envName, def), usage+" (env "+envName+")")
	}
	var ints = map[string]*int{}
	num := func(p *int, name, envName string, def int, usage string) {
		ints[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %d)", usage, envName, def), func(s string) error {
			v, err := atoiAuto(envName, s)
			*p = v
			return err
		})
	}
	durs := map[string]*time.Duration{}
	dur := func(p *time.Duration, name, envName string, def time.Duration, usage string) {
		durs[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %s)", usage, envName, def), func(s string) error {
			v, err := time.ParseDuration(s)
			*p = v
			return err
		})
	}
	flts := map[string]*float64{}
	flt := func(p *float64, name, envName string, def float64, usage string) {
		flts[envName] = p
		*p = def
		fs.Func(name, fmt.Sprintf("%s (env %s, default %g)", usage, envName, def), func(s string) error {
			v, err := strconv.ParseFloat(s, 64)
			*p = v
			return err
		})
	}
	var maxBody, answers int
	str(&c.Listen, "listen", "LISTEN", ":8080", "listen address")
	str(&c.EnginePath, "engine", "ENGINE_PATH", "/asm-llm", "asm-llm binary")
	str(&c.EngineRun, "engine-run", "ENGINE_RUN", "", "runner prefix for the engine, e.g. 'qemu-aarch64 -cpu max'")
	str(&c.EngineArgs, "engine-args", "ENGINE_ARGS", "", "extra engine flags, e.g. --fast-prompt (x86 with AMX)")
	str(&c.DefaultMode, "default-mode", "ENGINE_DEFAULT_MODE", "", "the engine's mode when neither -exact nor a mode flag in -engine-args names one: exact, fast, fast-prompt or fast-native; empty: chosen by the CPU. Set by images whose engine does not run on the CPU")
	fs.BoolVar(&c.Exact, "exact", envTrue("TIE_EXACT"), "keep the engine's exact mode on Intel CPUs with AMX, AMD CPUs with AVX-512 VNNI and x86 CPUs without AVX-512 VNNI, where the server otherwise adds --fast-prompt (Intel with AMX) or --fast-native (env TIE_EXACT=1)")
	str(&c.ModelPath, "model", "MODEL_PATH", "/model/model.asmbin", ".asmbin model")
	str(&c.PLEPath, "ple", "PLE_PATH", "", "PLE table (n-gram embeddings, a second GGUF file) of a Qwen4 model, the engine's --ple; needed by one, refused with any other model")
	str(&c.SteerPath, "steer", "TIE_STEER", "", "steering file of a Qwen3 model (docs/STEERING.md): a direction that is taken out of the residual stream after some layers. It is named in receipts, in evidence and in /v1/models")
	str(&c.SteerAlpha, "steer-alpha", "TIE_STEER_ALPHA", "", "strength of -steer, in place of the file's own; 1 takes the direction out, 0 changes nothing")
	fs.BoolVar(&c.Verify, "verify", !envFalse("TIE_VERIFY"), "model check at start: compare the model file with its check file (MODEL_PATH.crc, one CRC32C per block) when there is one and refuse a damaged file; -verify=0 (env TIE_VERIFY=0) skips it")
	fs.BoolVar(&c.DraftAdapt, "draft-adapt", envTrue("DRAFT_ADAPT"), "with a draft model: per pass, propose the number of tokens (0 to DRAFT_K) that has cost the least time per written token so far, 0 being the model alone (env DRAFT_ADAPT=1)")
	str(&c.DraftModel, "draft-model", "DRAFT_MODEL_PATH", "", "draft model for speculative decoding of greedy requests (a small model of the same tokenizer, e.g. Qwen3-0.6B for Qwen3-8B); the text is the target's own. Off when empty")
	str(&c.ModelName, "model-name", "MODEL_NAME", "", "model id served by the API (default qwen3-0.6b; a Llama 3.x or Qwen2 GGUF file: its file name without .gguf)")
	str(&c.LogFormat, "log-format", "LOG_FORMAT", "text", "log format: text or json")
	str(&c.TLSCert, "tls-cert", "TLS_CERT", "", "certificate file (PEM, leaf first); with -tls-key the server serves HTTPS")
	str(&c.TLSKey, "tls-key", "TLS_KEY", "", "private key file (PEM) of -tls-cert")
	str(&c.TLSClientCA, "tls-client-ca", "TLS_CLIENT_CA", "", "CA file (PEM): require a client certificate signed by it (needs -tls-cert and -tls-key)")
	str(&c.APIKeyFile, "api-key-file", "API_KEY_FILE", "", "file with the bearer token (its first line); not together with -api-key")
	str(&c.KevHead, "kev-head", "KEV_HEAD", "", "head file of a Kev decision model (written by export_weights.py --kev as MODEL.kev): enables POST /v1/systemone")
	str(&c.BuildManifest, "build-manifest", "BUILD_MANIFEST", "/licenses/BUILD.JSON", "build manifest written by tie build, served at GET /v1/build; a missing file: 404")
	fs.BoolVar(&c.Attest, "attest", envTrue("TIE_ATTEST"), "measure the engine, server, build manifest and model at start, serve GET /v1/attestation and sign replay receipts, or don't start. Not given: do so if this machine can prove it, and start in any case. -attest=false or TIE_ATTEST=0: don't. It takes (an SEV-SNP or Intel TDX confidential VM: Azure's vTPM, or SNP reports and TD quotes on AWS and Google Cloud; or an AWS instance's NitroTPM; or a Google Cloud VM with an NVIDIA GPU; docs/ATTESTATION.md) (env TIE_ATTEST=1)")
	str(&c.AttestTPM, "attest-tpm", "ATTEST_TPM", "/dev/tpmrm0", "TPM device for -attest")
	str(&c.AttestPlatform, "attest-platform", "ATTEST_PLATFORM", "auto", "-attest evidence: auto (on arm64 nitrotpm; on x86-64 tdx or sev-snp when the guest gives such reports, else azure), azure (the vTPM of an Azure confidential VM, AMD or Intel), sev-snp (SNP reports from /dev/sev-guest: AWS, Google Cloud), tdx (Intel TDX quotes from configfs-tsm: Google Cloud), nitrotpm (an AWS instance's NitroTPM: signed by AWS, not a confidential VM), google-vtpm (a Google Cloud VM with an NVIDIA GPU in confidential mode: Google says that this VM booted this, and NVIDIA says that this GPU is genuine; never chosen by auto. PRIVACY: Google's certificate names the project and the VM in clear text, to everyone who gets the evidence)")
	str(&c.AttestEventLog, "attest-event-log", "ATTEST_EVENT_LOG", "/sys/kernel/security/tpm0/binary_bios_measurements", "google-vtpm: the firmware's boot log")
	str(&c.AttestTSM, "attest-tsm", "ATTEST_TSM", "", "tdx: directory of one configfs-tsm report entry made beforehand and mounted here (a container); default: the server makes entries in /sys/kernel/config/tsm/report")
	fs.BoolVar(&c.AttestOpen, "attest-open", envTrue("ATTEST_OPEN"), "GET /v1/attestation needs no token, so that a client can check the server before it sends one. Whoever reaches the port then sees the evidence: the build manifest, the digests, the machine's id on Azure, the project on google-vtpm (env ATTEST_OPEN=1)")
	str(&c.AttestMachineFile, "attest-machine-secret-file", "ATTEST_MACHINE_SECRET_FILE", "", "file with a secret of 64 hex digits that whoever started this machine keeps: it is measured together with the TLS key, so that they can tell this machine from another (needs -attest and -tls-cert)")
	// not through str: the usage text shows a default, and the token must not appear there
	c.APIKey = os.Getenv("API_KEY")
	fs.Func("api-key", "bearer token: require 'Authorization: Bearer <token>' except on /healthz and /readyz (env API_KEY)", func(v string) error {
		c.APIKey = v
		return nil
	})
	proxies := os.Getenv("TRUSTED_PROXIES")
	fs.StringVar(&proxies, "trusted-proxies", proxies, "load balancers in front, as addresses or ranges with commas between them (10.0.0.0/8,192.0.2.7): their X-Forwarded-For says which client a request is from, for the turns that clients take when the queue is full. Without it all that comes from one address is one client (env TRUSTED_PROXIES)")
	fs.BoolVar(&c.NoAPIKey, "no-api-key", envTrue("NO_API_KEY"), "run without a bearer token on purpose: everyone who reaches the port can use the server. Without a token, a client CA or this the server does not start (env NO_API_KEY=1)")
	str(&c.PromptCache, "prompt-cache", "PROMPT_CACHE", keepByToken, "for whom a GPU keeps the start of a prompt, so that the next message of a chat is answered sooner: token (all requests with the same token and client certificate, or without either from the same address: they can find out, by the time an answer takes, how each other's prompts begin, unless they send a prompt_cache_key of their own), key (only requests with a prompt_cache_key) or off")
	num(&c.Threads, "threads", "THREADS", 0, "engine threads (-t) per worker, 0 = automatic: one per usable CPU, or per CPU of each worker's group; at most 64")
	num(&c.Workers, "workers", "WORKERS", 1, "engine workers, each a process pinned to its own share of the usable CPUs; requests run on as many workers at once")
	num(&c.Slots, "slots", "SLOTS", 4, "requests each worker runs side by side (engine --slots), decoding them together; engines without batched decode (Qwen3.5, 4-bit weights, ARM without i8mm or in exact mode, x86 AVX1) run one. Each busy slot holds a KV cache of up to ctx tokens")
	num(&c.DraftK, "draft-k", "DRAFT_K", 6, "tokens the draft model proposes per verify pass (1..15)")
	num(&c.CtxLen, "ctx", "CTX_LEN", 0, "context length (KV cache) in tokens; 0 or auto: as long as the memory allows for every slot at once, up to the model's own; a number is lowered to the model's own and to what the free memory holds of its KV cache; READY and /v1/models report it. Not given, with -workers above 1 or a draft model: 8192, since several engines load at once and none sees what the others will take")
	num(&c.AttestPCR, "attest-pcr", "ATTEST_PCR", 15, "PCR (8..15) that -attest extends with the measurements")
	num(&c.QueueSize, "queue", "QUEUE_SIZE", defaultQueue(cgroupMemFiles), "requests that may wait for the engine (8 in a container with less than 2 GiB)")
	num(&c.MaxPending, "max-pending", "MAX_PENDING", 0, "requests whose bodies may be read and parsed at once, before they reach the queue; as many as the queue holds wait for that, more are answered 503 unread (0 = workers*slots + 4)")
	num(&c.MaxConns, "max-connections", "MAX_CONNECTIONS", 2048, "open connections; one more takes the place of the one that has waited longest without a request in work")
	num(&maxBody, "max-body", "MAX_BODY_BYTES", 1<<20, "maximum request body size")
	num(&answers, "answer-memory", "ANSWER_MEMORY", 0, "bytes that all answers together may keep in memory until their clients have them; one answer may take a quarter of it, or 64 MiB if that is more, and one client half (0 = 256 MiB, or an eighth of the container's memory if that is less)")
	num(&c.MaxMessages, "max-messages", "MAX_MESSAGES", 256, "maximum messages per request")
	num(&c.DefaultMaxTokens, "default-max-tokens", "DEFAULT_MAX_TOKENS", 4096, "max_tokens when the request has none; such an answer also ends, as at its length, when request-timeout is over")
	num(&c.RetryAfter, "retry-after", "RETRY_AFTER", 1, "the least Retry-After on 503 and 429, in seconds; it is the wait that there would be, 60 at most, once answers have been timed")
	flt(&c.DraftPMin, "draft-p-min", "DRAFT_P_MIN", 0.6, "the draft stops proposing at a token it gives a probability below this (0..1; 0 = always DRAFT_K tokens)")
	flt(&c.DefaultTemperature, "default-temperature", "DEFAULT_TEMPERATURE", 0, "temperature when the request has none (0 = greedy, as the CLI)")
	flt(&c.DefaultTopP, "default-top-p", "DEFAULT_TOP_P", 0.95, "top_p when the request has none (as the CLI)")
	dur(&c.RequestTimeout, "request-timeout", "REQUEST_TIMEOUT", workMost, "how long a request may work from the moment it has the engine; when given without queue-timeout, the wait in the queue counts too")
	dur(&c.QueueTimeout, "queue-timeout", "QUEUE_TIMEOUT", waitMost, "how long a request may wait in the queue")
	dur(&c.ShutdownTimeout, "shutdown-timeout", "SHUTDOWN_TIMEOUT", 25*time.Second, "time to finish in-flight requests on SIGTERM")
	dur(&c.StartupTimeout, "startup-timeout", "ENGINE_STARTUP_TIMEOUT", 2*time.Minute, "time for the engine to load the model; when not given, the default plus the time to read the model's files at 50 MB/s")
	dur(&c.CancelTimeout, "cancel-timeout", "ENGINE_CANCEL_TIMEOUT", 10*time.Second, "time for the engine to stop after a cancel before it is killed")
	dur(&c.WriteTimeout, "write-timeout", "WRITE_TIMEOUT", 30*time.Second, "time a piece of an answer (up to 64 KiB) may wait for the client to read, and what a whole answer may take beyond its time at 16 KiB a second; after it the connection is dropped and its request cancelled")
	dur(&c.TLSReload, "tls-reload", "TLS_RELOAD", 30*time.Second, "how often the certificate and key files are checked for a change")
	healthcheck := fs.Bool("healthcheck", false, "probe GET /readyz on the listen port and exit 0 (ready) or 1")

	// environment for the numeric settings, before flags override them
	for name, p := range ints {
		if v, ok := os.LookupEnv(name); ok {
			if name == "CTX_LEN" && v == "" { // as not given: an image's or a chart's empty setting
				continue
			}
			c.ctxSet = c.ctxSet || p == &c.CtxLen
			n, err := atoiAuto(name, v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = n
		}
	}
	requestSet, queueSet := false, false
	for name, p := range durs {
		if v, ok := os.LookupEnv(name); ok {
			d, err := time.ParseDuration(v)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = d
			c.startupSet = c.startupSet || p == &c.StartupTimeout
			requestSet, queueSet = requestSet || p == &c.RequestTimeout, queueSet || p == &c.QueueTimeout
		}
	}
	for name, p := range flts {
		if v, ok := os.LookupEnv(name); ok {
			f, err := strconv.ParseFloat(v, 64)
			if err != nil {
				return c, false, fmt.Errorf("%s=%q: %v", name, v, err)
			}
			*p = f
		}
	}
	if err := fs.Parse(args); err != nil {
		return c, false, err
	}
	given := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { given[f.Name] = true })
	c.startupSet = c.startupSet || given["startup-timeout"]
	if (requestSet || given["request-timeout"]) && !queueSet && !given["queue-timeout"] && c.QueueTimeout > 0 {
		c.QueueTimeout = 0 // the operator's one limit for both
	}
	if c.ctxSet = c.ctxSet || given["ctx"]; !c.ctxSet && (c.Workers > 1 || c.DraftModel != "") {
		c.CtxLen = severalCtx
	}
	if err := emptyProtection(c, given); err != nil {
		return c, false, err
	}
	if fs.NArg() > 0 {
		return c, false, fmt.Errorf("unexpected arguments: %v", fs.Args())
	}
	if err := clearSwitches(); err != nil {
		return c, false, err
	}
	c.AttestTry = attestBuilt && !c.Attest && !given["attest"] && !envFalse("TIE_ATTEST")
	var err error
	if c.TrustedProxies, err = parseProxies(proxies); err != nil {
		return c, false, fmt.Errorf("trusted-proxies (TRUSTED_PROXIES): %v", err)
	}
	c.MaxBodyBytes, c.AnswerMemory = int64(maxBody), int64(answers)
	if c.ModelName == "" {
		c.ModelName = modelNameFor(c.ModelPath)
	}
	if c.Slots == slotsAuto { // the queue follows what the engine reports
		c.Slots, c.SlotsAuto = 4, true
	}
	switch {
	case c.Threads < 0 || c.Threads > 64:
		return c, false, errors.New("threads must be 0..64")
	case c.Workers < 1 || c.Workers > 64:
		return c, false, errors.New("workers must be 1..64")
	case c.Slots < 1 || c.Slots > 16:
		return c, false, errors.New("slots must be 1..16")
	case c.CtxLen < 0:
		return c, false, errors.New("ctx must be >= 1, or auto")
	case c.DraftK < 1 || c.DraftK > maxDraft:
		return c, false, fmt.Errorf("draft-k must be 1..%d", maxDraft)
	case !(c.DraftPMin >= 0 && c.DraftPMin <= 1):
		return c, false, errors.New("draft-p-min must be 0..1")
	case c.QueueSize < 0:
		return c, false, errors.New("queue must be >= 0")
	case c.MaxConns < 1:
		return c, false, errors.New("max-connections must be >= 1")
	case c.MaxPending < 0:
		return c, false, errors.New("max-pending must be >= 0")
	case c.MaxBodyBytes < 1024:
		return c, false, errors.New("max-body must be >= 1024")
	case c.AnswerMemory != 0 && c.AnswerMemory < leastAnswerMemory:
		return c, false, fmt.Errorf("answer-memory must be 0 or >= %d", leastAnswerMemory)
	case c.MaxMessages < 1:
		return c, false, errors.New("max-messages must be >= 1")
	case c.DefaultMaxTokens < 1 || c.DefaultMaxTokens > 8192:
		return c, false, errors.New("default-max-tokens must be 1..8192")
	case c.DefaultTemperature < 0 || c.DefaultTemperature > 2:
		return c, false, errors.New("default-temperature must be 0..2")
	case !(c.DefaultTopP > 0 && c.DefaultTopP <= 1):
		return c, false, errors.New("default-top-p must be in (0, 1]")
	case c.QueueTimeout < 0 || (queueSet || given["queue-timeout"]) && c.QueueTimeout == 0 || c.RequestTimeout <= 0 || c.ShutdownTimeout <= 0 || c.StartupTimeout <= 0 || c.CancelTimeout <= 0 || c.WriteTimeout <= 0:
		return c, false, errors.New("timeouts must be positive")
	case c.DefaultMode != "" && userMode("--"+c.DefaultMode) != c.DefaultMode:
		return c, false, errors.New("default-mode must be exact, fast, fast-prompt or fast-native")
	case c.PromptCache != keepByKey && c.PromptCache != keepByToken && c.PromptCache != keepOff:
		return c, false, errors.New("prompt-cache must be key, token or off")
	case c.LogFormat != "text" && c.LogFormat != "json":
		return c, false, errors.New("log-format must be text or json")
	case (c.TLSCert == "") != (c.TLSKey == ""):
		return c, false, errors.New("tls-cert and tls-key must be given together")
	case c.TLSClientCA != "" && c.TLSCert == "":
		return c, false, errors.New("tls-client-ca needs tls-cert and tls-key")
	case c.TLSReload < time.Second:
		return c, false, errors.New("tls-reload must be >= 1s")
	case c.APIKey != "" && c.APIKeyFile != "":
		return c, false, errors.New("api-key and api-key-file must not be given together")
	case envTrue("TIE_RECEIPTS"):
		return c, false, errNoReceipts
	case c.Attest && !attestBuilt:
		return c, false, errNoAttest
	case c.KevHead != "" && !kevBuilt:
		return c, false, errNoKev
	case c.DraftModel != "" && !draftBuilt:
		return c, false, errNoDraft
	case c.AttestPlatform != "auto" && c.AttestPlatform != "azure" && c.AttestPlatform != "sev-snp" && c.AttestPlatform != "tdx" && c.AttestPlatform != "nitrotpm" && c.AttestPlatform != "google-vtpm":
		return c, false, errors.New("attest-platform must be auto, azure, sev-snp, tdx, nitrotpm or google-vtpm")
	case c.AttestPCR < 8 || c.AttestPCR > 15:
		return c, false, errors.New("attest-pcr must be 8..15")
	case (c.AttestOpen || c.AttestMachineFile != "") && !c.Attest:
		return c, false, errors.New("attest-open and attest-machine-secret-file need -attest (TIE_ATTEST=1)")
	case c.AttestMachineFile != "" && c.TLSCert == "":
		return c, false, errors.New("attest-machine-secret-file needs tls-cert: it is measured with the TLS key")
	}
	if c.APIKeyFile != "" {
		key, err := readAPIKey(c.APIKeyFile)
		if err != nil {
			return c, false, fmt.Errorf("api-key-file: %v", err)
		}
		c.APIKey = key
	}
	if strings.ContainsAny(c.APIKey, " \t\r\n") {
		return c, false, errors.New("api-key must not contain blanks or line breaks")
	}
	return c, *healthcheck, nil
}

func engineArgv(c Config) []string {
	n := c.Threads
	if n == 0 {
		// The engines' automatic rule: one thread per usable CPU (affinity
		// mask and cgroup CPU quota), at least 1, at most 64. Passed
		// explicitly so the count is logged and fixed.
		n = defaultThreads(cpuCount())
	}
	return engineArgvThreads(c, n)
}

func engineArgvThreads(c Config, threads int) []string {
	return engineArgvModel(c, c.ModelPath, threads)
}

func engineArgvModel(c Config, model string, threads int) []string {
	argv := strings.Fields(c.EngineRun)
	ctx := strconv.Itoa(c.CtxLen)
	if c.CtxLen == 0 {
		ctx = "auto"
	}
	argv = append(argv, c.EnginePath, "-m", model, "-c", ctx)
	argv = append(argv, "-t", strconv.Itoa(threads))
	argv = append(argv, strings.Fields(c.EngineArgs)...)
	if c.PLEPath != "" && model == c.ModelPath {
		argv = append(argv, "--ple", c.PLEPath)
	}
	if c.steering != nil && model == c.ModelPath {
		argv = append(argv, "--steer", planPath)
	}
	if c.Slots > 1 {
		n := strconv.Itoa(c.Slots)
		if c.SlotsAuto && strings.HasPrefix(filepath.Base(c.EnginePath), "tie-gpu") {
			n = "auto" // the GPU engine goes by what its card has shown with the model
		}
		argv = append(argv, "--slots", n)
	}
	if c.Workers > 1 { // the engines share the memory their KV caches may take
		argv = append(argv, "--mem-share", strconv.Itoa(c.Workers))
	}
	return append(argv, "--worker")
}

// workerPlan is one engine worker: the CPUs it is pinned to (nil = not
// pinned) and its thread count.
type workerPlan struct {
	CPUs    []int
	Threads int
}

// planWorkers splits the usable CPUs between n workers. cpus is the affinity
// mask (nil = unknown), usable the usable-CPU count (mask and cgroup quota),
// threads the configured -t (0 = automatic). With one worker nothing is
// pinned and the engine keeps the whole mask, as before workers existed.
// With more, the first usable CPUs of the mask are cut into n contiguous
// groups (the first groups get one more CPU when they do not divide evenly)
// and each worker gets threads, or one thread per CPU of its group (at most
// 64): an idle CPU per group costs 10 to 30% of the total. n is capped at
// the number of usable CPUs.
func planWorkers(n int, cpus []int, usable, threads int) []workerPlan {
	if n <= 1 {
		t := threads
		if t == 0 {
			t = defaultThreads(usable)
		}
		return []workerPlan{{Threads: t}}
	}
	pool := cpus
	if usable > 0 && len(pool) > usable {
		pool = pool[:usable]
	}
	total := len(pool)
	if total == 0 { // mask unknown: share the usable count, unpinned
		total = max(1, usable)
	}
	n = min(n, total)
	plans := make([]workerPlan, n)
	off := 0
	for i := range n {
		k := total / n
		if i < total%n {
			k++
		}
		if len(pool) > 0 {
			plans[i].CPUs = pool[off : off+k]
		}
		off += k
		plans[i].Threads = threads
		if threads == 0 {
			plans[i].Threads = min(maxThreads, k)
		}
	}
	return plans
}

// capWorkersByMemory lowers n so that n copies of the model (size bytes)
// fit in 85% of the available memory (avail bytes, 0 = unknown); at least 1.
// A Qwen4 model's PLE table is not in size: the engines map it read-only and
// share its pages.
func capWorkersByMemory(n int, size, avail int64) int {
	if size <= 0 || avail <= 0 {
		return n
	}
	fit := int(avail * 85 / 100 / size)
	return max(1, min(n, fit))
}

// memAvailable is MemAvailable from /proc/meminfo in bytes, 0 if unknown.
func memAvailable() int64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == "MemAvailable:" {
			kb, _ := strconv.ParseInt(f[1], 10, 64)
			return kb * 1024
		}
	}
	return 0
}

// workerMemory: the memory the engines can have, MemAvailable or the
// container's limit where that is lower; 0 if unknown.
func workerMemory(cgroupFiles []string) int64 {
	avail, limit := memAvailable(), cgroupMemLimit(cgroupFiles)
	if limit > 0 && (avail == 0 || limit < avail) {
		return limit
	}
	return avail
}

// loadRate is the slowest disk startupTimeout allows for, in bytes a second.
const loadRate = 50_000_000

// startupTimeout is the time an engine gets to load files: StartupTimeout as
// it was given, or else its default and the time to read them at loadRate. A
// file that is not there adds nothing: the engine says so itself.
func startupTimeout(c Config, files ...string) time.Duration {
	d := c.StartupTimeout
	if c.startupSet {
		return d
	}
	for _, f := range files {
		if f == "" {
			continue
		}
		if st, err := os.Stat(f); err == nil {
			d += time.Duration(st.Size()/loadRate) * time.Second
		}
	}
	return d
}

// probe implements -healthcheck for container HEALTHCHECK without a shell.
// With TLS it asks over HTTPS without verifying the certificate: the probe
// goes to this host's own listener, sends nothing secret and only reads the
// status, and the certificate need not name the loopback address.
func probe(c Config) int {
	host, port, err := net.SplitHostPort(c.Listen)
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	if host == "" || host == "0.0.0.0" || host == "::" {
		host = "127.0.0.1"
	}
	client := &http.Client{Timeout: 3 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	scheme := "http"
	if c.TLSCert != "" {
		scheme = "https"
		client.Transport = &http.Transport{TLSClientConfig: &tls.Config{InsecureSkipVerify: true}}
	}
	resp, err := client.Get(scheme + "://" + net.JoinHostPort(host, port) + "/readyz")
	if err != nil {
		fmt.Fprintln(os.Stderr, "healthcheck:", err)
		return 1
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		fmt.Fprintln(os.Stderr, "healthcheck: status", resp.StatusCode)
		return 1
	}
	return 0
}

func listenOn(cfg Config) func() (net.Listener, error) {
	return func() (net.Listener, error) { return net.Listen("tcp", cfg.Listen) }
}

// readTimeout: a whole request, headers and body, has arrived by then.
const readTimeout = 60 * time.Second

// maxStreams: requests side by side on one HTTP/2 connection, the number that RFC 9113 asks
// for at least. A client with more opens another connection.
const maxStreams = 100

func newHTTPServer(cfg Config, h http.Handler, tlsConf *tls.Config, baseCtx context.Context, log *slog.Logger) *http.Server {
	hs := &http.Server{
		Addr:              cfg.Listen,
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       readTimeout,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    64 << 10,
		BaseContext:       func(net.Listener) context.Context { return baseCtx },
		ConnContext:       connContext,
		TLSConfig:         tlsConf,
		// A client that takes nothing from an HTTP/2 connection is cut off as one on HTTP/1.1
		// is: the deadlines of its streams don't end a write to the socket.
		HTTP2: &http.HTTP2Config{MaxConcurrentStreams: maxStreams, WriteByteTimeout: cfg.WriteTimeout},
	}
	if tlsConf != nil {
		hs.ErrorLog = stdlog.New(tlsErrorLog{log}, "", 0)
	}
	return hs
}

func main() {
	cfg, healthcheck, err := parseConfig(os.Args[1:], os.Stderr)
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(2)
	}
	if healthcheck {
		os.Exit(probe(cfg))
	}
	if err := protected(cfg); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(2)
	}
	var handler slog.Handler = slog.NewTextHandler(os.Stderr, nil)
	if cfg.LogFormat == "json" {
		handler = slog.NewJSONHandler(os.Stderr, nil)
	}
	log := slog.New(handler)
	if n := heapLimit(cgroupMemFiles); n > 0 {
		log.Info("heap soft limit from the container's memory limit", "bytes", n)
	}
	tlsConf, reloader, err := newTLSConfig(cfg, log)
	if err != nil {
		log.Error("tls", "err", err)
		os.Exit(1)
	}

	// the model's files first: the prompt mode reads the model's header
	listen, status := fetchFiles(cfg, tlsConf, log)
	if listen == nil {
		os.Exit(status)
	}
	if err := checkPLE(&cfg, log); err != nil {
		log.Error("PLE table", "err", err)
		os.Exit(1)
	}

	if err := checkSteer(&cfg, log); err != nil {
		log.Error("steering: the server does not start", "err", err)
		os.Exit(1)
	}

	// can this machine prove what runs on it? Then its files are measured before the engine reads the model,
	// and the model's hash does for the model check too
	var asMeasured, headAsMeasured func() error
	noProof := findProof(&cfg)
	if cfg.attesting {
		asMeasured = filesStay(cfg.EnginePath, cfg.ModelPath, cfg.PLEPath, cfg.DraftModel)
		headAsMeasured = filesStay(cfg.KevHead)
		cfg.sums = sumModels(cfg, log)
	}

	// before the engine reads it: a damaged model file stops here
	cfg.modelFiles = statModel(cfg)
	if res, err := checkModels(cfg, log); err != nil {
		log.Error("model check", "err", err)
		os.Exit(1)
	} else {
		cfg.ModelCheck = string(res)
	}

	var why string
	cfg.EngineArgs, cfg.PromptMode, why = choosePromptMode(cfg, runtime.GOARCH, readCPUInfo())
	log.Info("prompt mode", "mode", cfg.PromptMode, "why", why)
	if cfg.Exact && cfg.PromptMode == "exact" {
		// -exact is TIE_EXACT=1 for the engine too: a GPU's starts in fast mode unless its arguments or the
		// variable say otherwise, and without ENGINE_DEFAULT_MODE the arguments don't
		os.Setenv("TIE_EXACT", "1")
	}

	// measured before the engine reads the model
	var att *attDevice
	if cfg.attesting {
		var cert *x509.Certificate
		if reloader != nil {
			cert = reloader.measured(cfg.Attest)
		}
		att, err = startAttestation(cfg, log, cert)
		switch {
		case err == nil:
			defer att.Close()
		case cfg.Attest:
			log.Error("attestation", "err", err)
			os.Exit(1)
		default:
			noProof = "it was tried, and failed: " + err.Error()
			att, asMeasured, headAsMeasured = nil, nil, nil
		}
	}
	if att == nil {
		log.Info("no proof of what runs here", "why", noProof)
	}

	var specStats *SpecStats
	if cfg.DraftModel != "" {
		specStats = &SpecStats{}
		if cfg.Slots > 1 {
			log.Info("speculative decoding: one request per worker", "slots", 1)
			cfg.Slots = 1
		}
	}

	pid1 := os.Getpid() == 1
	reaper := NewReaper(pid1)
	nWorkers := cfg.Workers
	if nWorkers > 1 {
		var size int64
		if st, err := os.Stat(cfg.ModelPath); err == nil {
			size = st.Size()
		}
		if capped := capWorkersByMemory(nWorkers, size, workerMemory(cgroupMemFiles)); capped < nWorkers {
			log.Warn("fewer workers than asked: each holds a copy of the model", "asked", nWorkers, "workers", capped,
				"model_bytes", size)
			nWorkers = capped
		}
	}
	plans := planWorkers(nWorkers, affinityCPUs(), cpuCount(), cfg.Threads)
	var sups []*Supervisor
	var workers []poolWorker
	refused := make(chan string, 1)
	onRefused := func(reason string) {
		select {
		case refused <- reason:
		default: // another worker said so already
		}
	}
	for i, pl := range plans {
		name := ""
		if len(plans) > 1 {
			name = fmt.Sprintf("w%d", i+1)
			log.Info("worker", "worker", name, "cpus", fmt.Sprint(pl.CPUs), "threads", pl.Threads)
		}
		sup := NewSupervisor(SupervisorConfig{
			Argv: engineArgvThreads(cfg, pl.Threads), StartupTimeout: startupTimeout(cfg, cfg.ModelPath, cfg.PLEPath), CancelTimeout: cfg.CancelTimeout,
			StopTimeout: 5 * time.Second, BackoffMin: 500 * time.Millisecond, BackoffMax: 30 * time.Second,
			StableAfter: time.Minute, CPUs: pl.CPUs, Name: name, Slots: cfg.Slots, Unchanged: asMeasured, OnRefused: onRefused, Plan: cfg.steerPlan(),
		}, reaper, log)
		go sup.Run()
		sups = append(sups, sup)
		if cfg.DraftModel != "" {
			dsup, w := startDraft(cfg, sup, pl, name, SupervisorConfig{CancelTimeout: cfg.CancelTimeout, StopTimeout: 5 * time.Second,
				BackoffMin: 500 * time.Millisecond, BackoffMax: 30 * time.Second, StableAfter: time.Minute, Unchanged: asMeasured, OnRefused: onRefused}, reaper, specStats, log)
			sups, workers = append(sups, dsup), append(workers, w)
			continue
		}
		if cfg.Slots > 1 {
			for i := range cfg.Slots {
				workers = append(workers, sup.View(i))
			}
		} else {
			workers = append(workers, sup)
		}
	}
	var eng Engine = sups[0]
	if len(workers) == 1 {
		eng = workers[0]
	}
	if len(workers) > 1 {
		eng = NewPool(workers)
	}

	srv := NewServer(cfg, eng, log)
	srv.att, srv.noProof = att, noProof
	srv.metrics.Spec = specStats
	if cfg.DraftModel != "" {
		log.Info("speculative decoding", "draft", cfg.DraftModel, "k", cfg.DraftK, "p_min", cfg.DraftPMin, "adapt", cfg.DraftAdapt)
	}
	if cfg.KevHead != "" {
		if err = srv.loadKev(cfg, headAsMeasured); err != nil {
			log.Error("kev head", "err", err)
			os.Exit(1)
		}
	}
	if srv.build, err = loadBuildManifest(cfg.BuildManifest); err != nil {
		log.Error("build manifest", "err", err)
		os.Exit(1)
	}
	baseCtx, cancelAll := context.WithCancel(context.Background())
	hs := newHTTPServer(cfg, srv.Handler(), tlsConf, baseCtx, log)
	if reloader != nil {
		go reloader.watch(baseCtx, cfg.TLSReload)
	}
	ln, err := listen()
	if err != nil {
		log.Error("listen", "err", err)
		os.Exit(1)
	}
	log.Info("listening", "addr", ln.Addr().String(), "engine", strings.Join(engineArgvThreads(cfg, plans[0].Threads), " "), "workers", len(plans), "pid1", pid1,
		"tls", tlsConf != nil, "client_certs", cfg.TLSClientCA != "", "api_key", cfg.APIKey != "")
	if apiKeyInClear(cfg) {
		log.Warn("the bearer token crosses the network in clear text: API_KEY is set, TLS is off and the listen address is not loopback")
	}
	if note := sameAddress(cfg); note != "" {
		log.Info(note)
	}
	serveErr := make(chan error, 1)
	go func() { serveErr <- serve(hs, limitConns(ln, cfg.MaxConns)) }()

	sigs := make(chan os.Signal, 2)
	signal.Notify(sigs, syscall.SIGTERM, syscall.SIGINT)
	var cannot string // why no engine here can run the model
	select {
	case cannot = <-refused:
	case sig := <-sigs:
		log.Info("shutting down", "signal", sig.String(), "deadline", cfg.ShutdownTimeout.String())
	case err := <-serveErr:
		log.Error("serve", "err", err)
	}
	// Stop accepting, fail readiness, let in-flight requests finish; at the
	// deadline cancel them (which cancels the engine request), then stop the
	// engine (EOF on its stdin, then SIGTERM, then SIGKILL).
	srv.draining.Store(true)
	ctx, cancel := context.WithTimeout(context.Background(), cfg.ShutdownTimeout)
	if err := hs.Shutdown(ctx); err != nil {
		log.Warn("deadline reached; cancelling in-flight requests")
		cancelAll()
		ctx2, cancel2 := context.WithTimeout(context.Background(), cfg.CancelTimeout+time.Second)
		_ = hs.Shutdown(ctx2)
		cancel2()
		hs.Close()
	}
	cancel()
	cancelAll()
	for _, sup := range sups {
		sup.Stop()
	}
	if cannot != "" { // the last line: what docker logs and kubectl logs show
		if att != nil {
			att.Close()
		}
		log.Error("stopped: the engine does not start with this model and these settings, and starting it again would not help", "reason", cannot)
		os.Exit(1)
	}
	log.Info("stopped")
}

// severalCtx is the context of several engines on one machine (workers, a draft model) when none is
// asked for: they load side by side, so what is free when one of them looks isn't its to take.
const severalCtx = 8192

// slotsAuto is SLOTS=auto before it is settled: no number that anybody can ask for.
const slotsAuto = -1 << 31

// atoiAuto is strconv.Atoi, and "auto" for CTX_LEN is 0 (the engine's -c auto), for SLOTS slotsAuto.
func atoiAuto(name, s string) (int, error) {
	if name == "CTX_LEN" && s == "auto" {
		return 0, nil
	}
	if name == "SLOTS" && s == "auto" {
		return slotsAuto, nil
	}
	return strconv.Atoi(s)
}
