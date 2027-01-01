// Command server is the HTTP front end for the asm-llm engine: it runs
// `asm-llm --worker` as a supervised child and serves an OpenAI-compatible
// chat completions API. Standard library only; built with -tags attest it adds go-tpm
// and go-sev-guest for attestation (attest.go, on where the machine can prove something).
package main

import (
	"cmp"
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
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/nvdriver"
	"llm-asm/server/internal/settings"
)

// Config: every flag also reads an environment variable (flag wins).
type Config struct {
	Listen             string
	EnginePath         string
	EngineRun          string
	EngineArgs         string
	ChatForm           string         // the form of the prompt by name, "": by what the file's chat template writes
	chatForms          map[string]int // a model file's, as the engines number them (chatFormOf)
	preserves          bool           // its chat template knows preserve_thinking
	Exact              bool           // TIE_EXACT / -exact: never turn on --fast-prompt by itself
	DefaultMode        string         // TIE_ENGINE_DEFAULT_MODE: the image's mode when the user chose none (the GPU container: fast); empty: by the CPU
	modeAsked          bool           // TIE_ENGINE_ARGS names a mode
	PromptMode         string         // exact, fast, fast-prompt or fast-native, as chosen at start (choosePromptMode)
	Verify             bool           // TIE_VERIFY / -verify: 1 (default) or 0, the model check at start (modelcheck.go)
	modelFiles         []modelFile    // the model's files as they were at start (receipt.go)
	ModelCheck         string         // its result: verified, unverified or off
	ModelPath          string
	ModelName          string
	AlsoNamed          string // another name that a request may use (ggufname.go), "" with a name of the operator's
	PLEPath            string // a Qwen4 model's PLE table (ple.go); empty: none
	MTPPath            string // the file with the model's guessing layer (mtp.go), if that is one of its own; empty: none
	layerGone          bool   // it was to be downloaded and couldn't be: the server started without it (fetch.go)
	Steering           string // the switch of all that follows, 1 or 0 (steer.go); empty: not given
	SteerPath          string // the steering file; empty: none
	SteerAlpha         string // its strength; empty: the file's own
	SteerDir           string // a folder of steering files that requests choose from; empty: none
	SteerDefault       string // the one that a request gets that doesn't choose; empty: none
	SteerMax           string // the largest strength that a request may ask for; empty: each file's own
	steering           *steering
	steerOff           bool   // files are given, and TIE_STEERING=0
	DraftModel         string // speculative decoding: the draft model's file (off when empty)
	DraftK             int    // drafts per verify pass
	DraftPMin          float64
	DraftAdapt         bool // pick the drafts per pass by measured time (TIE_DRAFT_K the most)
	Threads            int
	Workers            int
	Slots              int
	SlotsAuto          bool // TIE_SLOTS=auto, as in the NVIDIA container: 4, or what the engine makes of it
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
	Split              Split  // TIE_SPLIT...: this machine's place, where the model runs on several (split.go)
	NoAPIKey           bool   // TIE_NO_API_KEY: no bearer token, on purpose
	PromptCache        string // TIE_PROMPT_CACHE: for whom the start of a prompt is kept (keep.go)
	PromptCacheShares  int    // TIE_PROMPT_CACHE_SHARES: credentials that have a share of them each, 0: one, or five where there can be several
	PromptCacheMemory  int    // TIE_PROMPT_CACHE_MEMORY: MiB for the prompts that a CPU engine with one slot keeps, -1: as the memory allows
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

// Split is a machine's place in a group, from TIE_SPLIT, TIE_SPLIT_AT, TIE_SPLIT_LISTEN and TIE_SPLIT_SECRET_FILE.
type Split struct {
	Switch                        string // TIE_SPLITTING: 0 is somebody's word that this machine is in no group
	Place, At, Listen, SecretFile string

	me, n  int // me from 0
	secret []byte
}

// on: the model is split over several machines
func (s *Split) on() bool { return s.Place != "" }

// checkSplit: is the module there that the settings want, and is it switched on?  Without any of them nothing of it runs.
func checkSplit(c *Config) error {
	s, given := &c.Split, ""
	for _, x := range [][2]string{{s.Place, "TIE_SPLIT (-split)"}, {s.At, "TIE_SPLIT_AT (-split-at)"}, {s.Listen, "TIE_SPLIT_LISTEN (-split-listen)"},
		{s.SecretFile, "TIE_SPLIT_SECRET_FILE (-split-secret-file)"}} {
		if x[0] != "" {
			given = x[1]
			break
		}
	}
	switch {
	case s.Switch != "" && s.Switch != "0" && s.Switch != "1":
		return fmt.Errorf("TIE_SPLITTING=%.40q (-splitting) is neither 1, on, nor 0, off", s.Switch)
	case s.Switch == "0" && given != "":
		return errors.New("TIE_SPLITTING=0 (-splitting 0) says that this server runs no part of a model that is split over several machines, and " + given + " is set: one of them has to go")
	case !splitBuilt && (given != "" || s.Switch == "1"):
		return fmt.Errorf("%s is set, and this server was built without splitting: tie build --splitting makes an image that has the module, make SPLITTING=1 its programs. Only the CPU engines have it",
			cmp.Or(given, "TIE_SPLITTING=1 (-splitting 1)"))
	case !splitBuilt:
		return nil
	}
	return s.check(c)
}

func env(name, def string) string {
	if v, ok := settings.Lookup(name); ok {
		return v
	}
	return def
}

// errNoAttest: TIE_ATTEST on a server built without -tags attest.
var errNoAttest = errors.New("this server was built without attestation (go build -tags attest has it, and so do the images)")

// errNoDraft: a setting of the CPU engines, given to a GPU container's server, or a draft model with the Mac's GPU engine (engine.go).
var errNoDraft = errors.New("TIE_DRAFT_MODEL_PATH (-draft-model) is for the CPU engines: a GPU engine takes no draft model. For Qwen4's own drafts on an NVIDIA GPU set TIE_DRAFT=1 (docs/QWEN4.md)")

// errNoReceipts: TIE_RECEIPTS, a setting of old builds.
var errNoReceipts = errors.New(`TIE_RECEIPTS is no longer a setting: a request asks for its receipt ("receipt": true), and a server with TIE_ATTEST=1 signs it (docs/RECEIPTS.md)`)

// emptyProtection: a setting that protects the server, given but empty (a
// secret that did not arrive, a variable the shell does not have), is an error
// and never means "off". Without a bearer token on purpose: TIE_NO_API_KEY=1.
func emptyProtection(c Config, given map[string]bool) error {
	for _, p := range []struct{ flag, env, v, without string }{
		{"api-key", "TIE_API_KEY", c.APIKey, "set TIE_NO_API_KEY=1 to serve everyone who reaches the port"},
		{"api-key-file", "TIE_API_KEY_FILE", c.APIKeyFile, "set TIE_NO_API_KEY=1 to serve everyone who reaches the port"},
		{"tls-cert", "TIE_TLS_CERT", c.TLSCert, "leave it out to serve plain HTTP"},
		{"tls-key", "TIE_TLS_KEY", c.TLSKey, "leave it out to serve plain HTTP"},
		{"tls-client-ca", "TIE_TLS_CLIENT_CA", c.TLSClientCA, "leave it out to ask nobody for a client certificate"},
		{"attest-machine-secret-file", "TIE_ATTEST_MACHINE_SECRET_FILE", c.AttestMachineFile, "leave it out to attest without it"},
	} {
		if p.v != "" || c.NoAPIKey && (p.env == "TIE_API_KEY" || p.env == "TIE_API_KEY_FILE") {
			continue
		}
		name := p.env
		if given[p.flag] {
			name = "-" + p.flag
		} else if _, set := settings.Lookup(p.env); !set {
			continue
		}
		return fmt.Errorf("%s is given but empty, so the server does not start (did a secret not arrive?): give it a value, or %s", name, p.without)
	}
	if c.NoAPIKey && (c.APIKey != "" || c.APIKeyFile != "") {
		return errors.New("TIE_NO_API_KEY=1 (-no-api-key) and a token are both given: leave one of them out")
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
	str(&c.Listen, "listen", "TIE_LISTEN", ":8080", "listen address")
	str(&c.EnginePath, "engine", "TIE_ENGINE_PATH", "/asm-llm", "asm-llm binary")
	str(&c.EngineRun, "engine-run", "TIE_ENGINE_RUN", "", "runner prefix for the engine, e.g. 'qemu-aarch64 -cpu max'")
	str(&c.EngineArgs, "engine-args", "TIE_ENGINE_ARGS", "", "extra engine flags, e.g. --fast-prompt (x86 with AMX)")
	str(&c.ChatForm, "chat-form", "TIE_CHAT_FORM", "", "the form of the prompt, for a GGUF file whose chat template TIE can't match with one of its own although the model was made for it, e.g. Qwen3 or \"Llama 3.1\" (docs/USAGE.md, Chat templates); empty: the one whose text the file's template writes")
	str(&c.DefaultMode, "default-mode", "TIE_ENGINE_DEFAULT_MODE", "", "the engine's mode when neither -exact nor a mode flag in -engine-args names one: exact, fast, fast-prompt or fast-native; empty: chosen by the CPU. Set by images whose engine does not run on the CPU")
	fs.BoolVar(&c.Exact, "exact", envTrue("TIE_EXACT"), "keep the engine's exact mode on Intel CPUs with AMX, AMD CPUs with AVX-512 VNNI and x86 CPUs without AVX-512 VNNI, where the server otherwise adds --fast-prompt (Intel with AMX) or --fast-native (env TIE_EXACT=1)")
	str(&c.ModelPath, "model", "TIE_MODEL_PATH", "/model/model.asmbin", ".asmbin model")
	str(&c.PLEPath, "ple", "TIE_PLE_PATH", "", "PLE table (n-gram embeddings, a second GGUF file) of a Qwen4 or DeepSeek V4.1 model, the engine's --ple; needed by one, refused with any other model")
	str(&c.MTPPath, "mtp", "TIE_MTP_PATH", "", "the model's own guessing layer from a file of its own beside it (mtp-*.gguf), the engine's --mtp: guesses that make a model of Gemma 4, Nemotron 3.5 or Qwen3.5, 3.6 or 3.8 write faster and change no answer. Refused with any other model, and with one whose file has the layer inside (docs/USAGE.md)")
	str(&c.Steering, "steering", "TIE_STEERING", "", "1: steering is on, -steer or -steer-dir say with what; 0: it is off, and the model isn't steered whatever they say. Not given: off, and the server doesn't start with either of them")
	str(&c.SteerPath, "steer", "TIE_STEER", "", "steering file (docs/STEERING.md): a direction that is taken out of the residual stream after some layers. It is named in receipts, in evidence and in /v1/models")
	str(&c.SteerAlpha, "steer-alpha", "TIE_STEER_ALPHA", "", "strength of -steer, in place of the file's own; 1 takes the direction out, 0 changes nothing")
	str(&c.SteerDir, "steer-dir", "TIE_STEER_DIR", "", "folder of steering files, NAME.gguf each, from which a request picks one by its name (\"steering\"), in place of -steer, which steers every request. Clients see the names")
	str(&c.SteerDefault, "steer-default", "TIE_STEER_DEFAULT", "", "with -steer-dir: the name that a request gets that doesn't pick one; empty: it isn't steered")
	str(&c.SteerMax, "steer-max", "TIE_STEER_MAX", "", "with -steer-dir: the largest strength that a request may ask for; empty: each file's own")
	fs.BoolVar(&c.Verify, "verify", !envFalse("TIE_VERIFY"), "model check at start: compare the model file with its check file (TIE_MODEL_PATH.crc, one CRC32C per block) when there is one and refuse a damaged file; -verify=0 (env TIE_VERIFY=0) skips it")
	fs.BoolVar(&c.DraftAdapt, "draft-adapt", envTrue("TIE_DRAFT_ADAPT"), "with a draft model: per pass, propose the number of tokens (0 to TIE_DRAFT_K) that has cost the least time per written token so far, 0 being the model alone (env TIE_DRAFT_ADAPT=1)")
	str(&c.DraftModel, "draft-model", "TIE_DRAFT_MODEL_PATH", "", "draft model for speculative decoding of greedy requests (a small model of the same tokenizer, e.g. Qwen3-0.6B for Qwen3-8B); the text is the target's own. Off when empty")
	str(&c.ModelName, "model-name", "TIE_MODEL_NAME", "", "model id served by the API (default: a GGUF file's name without .gguf, else qwen3-0.6b)")
	str(&c.Split.Switch, "splitting", "TIE_SPLITTING", "", "0: this server runs no part of a model that is split over several machines, and doesn't start with -split; 1, or not given: it does when -split says so. In a server that was built with the module (-tags splitting)")
	str(&c.Split.Place, "split", "TIE_SPLIT", "", "one model on several machines: this one's number and how many there are, 1/2 and 2/2 for two. Machine 1 answers the requests. Each computes its rows of the large matrices, the bytes are those of one machine. The Qwen3 and Llama kind, Qwen's mixtures of experts, Gemma 4 26B and 31B, gpt-oss and DeepSeek V4.1, on CPUs")
	str(&c.Split.At, "split-at", "TIE_SPLIT_AT", "", "with -split: machine 1's address, the same on every machine, with a port if it isn't 7070. What goes between the machines is encrypted (TLS 1.3)")
	str(&c.Split.Listen, "split-listen", "TIE_SPLIT_LISTEN", "", "with -split: where this machine waits for the others; empty: split-at's port, on all interfaces")
	str(&c.Split.SecretFile, "split-secret-file", "TIE_SPLIT_SECRET_FILE", "", "with -split: a file of 32 to 4096 random bytes, 64 hexadecimal digits or the code of tie serve, the same on every machine: who doesn't have them can't join")
	str(&c.LogFormat, "log-format", "TIE_LOG_FORMAT", "text", "log format: text or json")
	str(&c.TLSCert, "tls-cert", "TIE_TLS_CERT", "", "certificate file (PEM, leaf first); with -tls-key the server serves HTTPS")
	str(&c.TLSKey, "tls-key", "TIE_TLS_KEY", "", "private key file (PEM) of -tls-cert")
	str(&c.TLSClientCA, "tls-client-ca", "TIE_TLS_CLIENT_CA", "", "CA file (PEM): require a client certificate signed by it (needs -tls-cert and -tls-key)")
	str(&c.APIKeyFile, "api-key-file", "TIE_API_KEY_FILE", "", "file with the bearer token (its first line); not together with -api-key")
	str(&c.KevHead, "kev-head", "TIE_KEV_HEAD", "", "head file of a Kev decision model (written by export_weights.py --kev as MODEL.kev): enables POST /v1/systemone")
	str(&c.BuildManifest, "build-manifest", "TIE_BUILD_MANIFEST", "/licenses/BUILD.JSON", "build manifest written by tie build, served at GET /v1/build; a missing file: 404")
	fs.BoolVar(&c.Attest, "attest", envTrue("TIE_ATTEST"), "measure the engine, server, build manifest and model at start, serve GET /v1/attestation and sign replay receipts, or don't start. Not given: do so if this machine can prove it, and start in any case. -attest=false or TIE_ATTEST=0: don't. It takes (an SEV-SNP or Intel TDX confidential VM: Azure's vTPM, or SNP reports and TD quotes on AWS and Google Cloud; or an AWS instance's NitroTPM; or a Google Cloud VM with an NVIDIA GPU; docs/ATTESTATION.md) (env TIE_ATTEST=1)")
	str(&c.AttestTPM, "attest-tpm", "TIE_ATTEST_TPM", "/dev/tpmrm0", "TPM device for -attest")
	str(&c.AttestPlatform, "attest-platform", "TIE_ATTEST_PLATFORM", "auto", "-attest evidence: auto (on arm64 nitrotpm; on x86-64 tdx or sev-snp when the guest gives such reports, else azure), azure (the vTPM of an Azure confidential VM, AMD or Intel), sev-snp (SNP reports from /dev/sev-guest: AWS, Google Cloud), tdx (Intel TDX quotes from configfs-tsm: Google Cloud), nitrotpm (an AWS instance's NitroTPM: signed by AWS, not a confidential VM), google-vtpm (a Google Cloud VM with an NVIDIA GPU in confidential mode: Google says that this VM booted this, and NVIDIA says that this GPU is genuine; never chosen by auto. PRIVACY: Google's certificate names the project and the VM in clear text, to everyone who gets the evidence)")
	str(&c.AttestEventLog, "attest-event-log", "TIE_ATTEST_EVENT_LOG", "/sys/kernel/security/tpm0/binary_bios_measurements", "google-vtpm: the firmware's boot log")
	str(&c.AttestTSM, "attest-tsm", "TIE_ATTEST_TSM", "", "tdx: directory of one configfs-tsm report entry made beforehand and mounted here (a container); default: the server makes entries in /sys/kernel/config/tsm/report")
	fs.BoolVar(&c.AttestOpen, "attest-open", envTrue("TIE_ATTEST_OPEN"), "GET /v1/attestation needs no token, so that a client can check the server before it sends one. Whoever reaches the port then sees the evidence: the build manifest, the digests, the machine's id on Azure, the project on google-vtpm (env TIE_ATTEST_OPEN=1)")
	str(&c.AttestMachineFile, "attest-machine-secret-file", "TIE_ATTEST_MACHINE_SECRET_FILE", "", "file with a secret of 64 hex digits that whoever started this machine keeps: it is measured together with the TLS key, so that they can tell this machine from another (needs -attest and -tls-cert)")
	// not through str: the usage text shows a default, and the token must not appear there
	c.APIKey = settings.Get("TIE_API_KEY")
	fs.Func("api-key", "bearer token: require 'Authorization: Bearer <token>' except on /healthz and /readyz (env TIE_API_KEY)", func(v string) error {
		c.APIKey = v
		return nil
	})
	proxies := settings.Get("TIE_TRUSTED_PROXIES")
	fs.StringVar(&proxies, "trusted-proxies", proxies, "load balancers in front, as addresses or ranges with commas between them (10.0.0.0/8,192.0.2.7): their X-Forwarded-For says which client a request is from, for the turns that clients take when the queue is full. Without it all that comes from one address is one client (env TIE_TRUSTED_PROXIES)")
	fs.BoolVar(&c.NoAPIKey, "no-api-key", envTrue("TIE_NO_API_KEY"), "run without a bearer token on purpose: everyone who reaches the port can use the server. Without a token, a client CA or this the server does not start (env TIE_NO_API_KEY=1)")
	str(&c.PromptCache, "prompt-cache", "TIE_PROMPT_CACHE", keepDefault, "for whom the engine keeps the start of a prompt, so that the next message of a chat is answered sooner: client (requests from the same address, or with the same client certificate, that name the same user), token (all requests with the same token, from any address: they can find out, by the time an answer takes, how each other's prompts and system prompts begin), key (as client, and only requests with a prompt_cache_key) or off")
	num(&c.PromptCacheShares, "prompt-cache-shares", "TIE_PROMPT_CACHE_SHARES", 0, "how many clients have a share of the prompts that a CPU engine with one request at a time keeps, each the same: client certificates, or addresses on a server without a token; 1..15, each has 15 divided by it. 0: 1 where all have one token, else 5")
	num(&c.PromptCacheMemory, "prompt-cache-memory", "TIE_PROMPT_CACHE_MEMORY", keepAuto, "MiB that the kept prompts of a CPU engine that runs one request at a time may take, 0: only the last prompt is kept; auto or -1: up to 16 prompts, and half of the memory that is free beside a full context stays free")
	num(&c.Threads, "threads", "TIE_THREADS", 0, "engine threads (-t) per worker, 0 = automatic: one per usable CPU, or per CPU of each worker's group; at most 64")
	num(&c.Workers, "workers", "TIE_WORKERS", 1, "engine workers, each a process pinned to its own share of the usable CPUs; requests run on as many workers at once")
	num(&c.Slots, "slots", "TIE_SLOTS", 4, "requests each worker runs side by side (engine --slots), decoding them together; engines without batched decode (Qwen3.5, 4-bit weights, ARM without i8mm or in exact mode, x86 AVX1) run one. Each busy slot holds a KV cache of up to ctx tokens")
	num(&c.DraftK, "draft-k", "TIE_DRAFT_K", 6, "tokens the draft model proposes per verify pass (1..15)")
	num(&c.CtxLen, "ctx", "TIE_CTX_LEN", 0, "context length (KV cache) in tokens; 0 or auto: as long as the memory allows for every slot at once, up to the model's own; a number is lowered to the model's own and to what the free memory holds of its KV cache; READY and /v1/models report it. Not given, with -workers above 1 or a draft model: 8192, since several engines load at once and none sees what the others will take")
	num(&c.AttestPCR, "attest-pcr", "TIE_ATTEST_PCR", 15, "PCR (8..15) that -attest extends with the measurements")
	num(&c.QueueSize, "queue", "TIE_QUEUE_SIZE", defaultQueue(cgroupMemFiles), "requests that may wait for the engine (8 in a container with less than 2 GiB; 0: nobody waits, who comes while it is busy gets 503)")
	num(&c.MaxPending, "max-pending", "TIE_MAX_PENDING", 0, "requests whose bodies may be read and parsed at once, before they reach the queue; as many as the queue holds wait for that, more are answered 503 unread (0 = workers*slots + 4)")
	num(&c.MaxConns, "max-connections", "TIE_MAX_CONNECTIONS", 2048, "open connections; one more takes the place of the one that has waited longest without a request in work")
	num(&maxBody, "max-body", "TIE_MAX_BODY_BYTES", 0, "maximum request body size; 0: 16 bytes for each token of the context, 1 MiB at least and 16 MiB at most")
	num(&answers, "answer-memory", "TIE_ANSWER_MEMORY", 0, "bytes that all answers together may keep in memory until their clients have them; one answer may take a quarter of it, or 64 MiB if that is more, and one client half (0 = 256 MiB, or an eighth of the container's memory if that is less)")
	num(&c.MaxMessages, "max-messages", "TIE_MAX_MESSAGES", 0, "messages per request at most; 0: as many as the body and the context have room for")
	num(&c.DefaultMaxTokens, "default-max-tokens", "TIE_DEFAULT_MAX_TOKENS", 4096, "max_tokens when the request has none; such an answer also ends, as at its length, when request-timeout is over")
	num(&c.RetryAfter, "retry-after", "TIE_RETRY_AFTER", 1, "the least Retry-After on 503 and 429, in seconds; it is the wait that there would be, 60 at most, once answers have been timed (0: no least one)")
	flt(&c.DraftPMin, "draft-p-min", "TIE_DRAFT_P_MIN", 0.6, "the draft stops proposing at a token it gives a probability below this (0..1; 0 = always TIE_DRAFT_K tokens)")
	flt(&c.DefaultTemperature, "default-temperature", "TIE_DEFAULT_TEMPERATURE", 0, "temperature when the request has none (0 = greedy, as the CLI)")
	flt(&c.DefaultTopP, "default-top-p", "TIE_DEFAULT_TOP_P", 0.95, "top_p when the request has none (as the CLI)")
	dur(&c.RequestTimeout, "request-timeout", "TIE_REQUEST_TIMEOUT", workMost, "how long a request may work from the moment it has the engine; when given without queue-timeout, the wait in the queue counts too")
	dur(&c.QueueTimeout, "queue-timeout", "TIE_QUEUE_TIMEOUT", waitMost, "how long a request may wait in the queue")
	dur(&c.ShutdownTimeout, "shutdown-timeout", "TIE_SHUTDOWN_TIMEOUT", 25*time.Second, "time to finish in-flight requests on SIGTERM")
	dur(&c.StartupTimeout, "startup-timeout", "TIE_ENGINE_STARTUP_TIMEOUT", 2*time.Minute, "time for the engine to load the model; when not given, the default plus the time to read the model's files at 50 MB/s")
	dur(&c.CancelTimeout, "cancel-timeout", "TIE_ENGINE_CANCEL_TIMEOUT", 10*time.Second, "time for the engine to stop after a cancel before it is killed")
	dur(&c.WriteTimeout, "write-timeout", "TIE_WRITE_TIMEOUT", 30*time.Second, "time a piece of an answer (up to 64 KiB) may wait for the client to read, and what a whole answer may take beyond its time at 16 KiB a second; after it the connection is dropped and its request cancelled")
	dur(&c.TLSReload, "tls-reload", "TIE_TLS_RELOAD", 30*time.Second, "how often the certificate and key files are checked for a change")
	healthcheck := fs.Bool("healthcheck", false, "probe GET /readyz on the listen port and exit 0 (ready) or 1")

	// environment for the numeric settings, before flags override them
	for name, p := range ints {
		if v, ok := settings.Lookup(name); ok {
			if name == "TIE_CTX_LEN" && v == "" { // as not given: an image's or a chart's empty setting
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
		if v, ok := settings.Lookup(name); ok {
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
		if v, ok := settings.Lookup(name); ok {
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
	if c.ctxSet = c.ctxSet || given["ctx"]; !c.ctxSet && (c.Workers > 1 || c.DraftModel != "" || c.Split.on()) {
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
		return c, false, fmt.Errorf("trusted-proxies (TIE_TRUSTED_PROXIES): %v", err)
	}
	c.MaxBodyBytes, c.AnswerMemory = int64(maxBody), int64(answers)
	if c.ModelName == "" {
		c.ModelName, c.AlsoNamed = modelNameFor(c.ModelPath), defaultModelName
	}
	if c.Slots == slotsAuto { // the queue follows what the engine reports
		c.Slots, c.SlotsAuto = 4, true
	}
	if err := keepWrong(c); err != nil {
		return c, false, err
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
	case c.MaxBodyBytes != 0 && c.MaxBodyBytes < 1024:
		return c, false, errors.New("max-body must be 0 or >= 1024")
	case c.AnswerMemory != 0 && c.AnswerMemory < leastAnswerMemory:
		return c, false, fmt.Errorf("answer-memory must be 0 or >= %d", leastAnswerMemory)
	case c.MaxMessages < 0:
		return c, false, errors.New("max-messages must be >= 0")
	case c.DefaultMaxTokens < 1:
		return c, false, errors.New("default-max-tokens must be >= 1")
	case c.DefaultTemperature < 0 || c.DefaultTemperature > 2:
		return c, false, errors.New("default-temperature must be 0..2")
	case !(c.DefaultTopP > 0 && c.DefaultTopP <= 1):
		return c, false, errors.New("default-top-p must be in (0, 1]")
	case c.QueueTimeout < 0 || (queueSet || given["queue-timeout"]) && c.QueueTimeout == 0 || c.RequestTimeout <= 0 || c.ShutdownTimeout <= 0 || c.StartupTimeout <= 0 || c.CancelTimeout <= 0 || c.WriteTimeout <= 0:
		return c, false, errors.New("timeouts must be positive")
	case c.DefaultMode != "" && userMode("--"+c.DefaultMode) != c.DefaultMode:
		return c, false, errors.New("default-mode must be exact, fast, fast-prompt or fast-native")
	case !slices.Contains([]string{keepByClient, keepByToken, keepByKey, keepOff}, c.PromptCache):
		return c, false, errors.New("prompt-cache must be client, token, key or off")
	case c.PromptCacheShares < 0 || c.PromptCacheShares > maxShares:
		return c, false, fmt.Errorf("prompt-cache-shares must be 0..%d", maxShares)
	case c.PromptCacheMemory < keepAuto:
		return c, false, errors.New("prompt-cache-memory must be >= 0, or auto")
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
	if err := checkSplit(&c); err != nil {
		return c, false, err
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
	if err := engineArgsAlone(c.EngineArgs); err != nil {
		return c, false, err
	}
	return c, *healthcheck, nil
}

// serverSays are the engine's options that the server gives it, from settings of its own.  The engine takes the last one, and what is checked,
// measured and named in a receipt is the setting's: so TIE_ENGINE_ARGS can't have them.
var serverSays = map[string]string{"-m": "TIE_MODEL_PATH (-model)", "--ple": "TIE_PLE_PATH (-ple)", "--mtp": "TIE_MTP_PATH (-mtp)", "--worker": "nothing: the server always does"}

func engineArgsAlone(args string) error {
	for _, a := range strings.Fields(args) {
		if by, ok := serverSays[a]; ok {
			return fmt.Errorf("TIE_ENGINE_ARGS (-engine-args) has %s, and what says it is %s", a, by)
		}
	}
	return nil
}

func engineArgv(c Config) []string {
	n := c.Threads
	if n == 0 {
		// The engines' automatic rule (defaultThreads). Passed explicitly so
		// the count is logged and fixed.
		n = defaultThreads(cpuCount(), affinityCPUs())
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
	if n := c.chatForms[model]; n > 0 {
		argv = append(argv, "--chat-form", strconv.Itoa(n))
	}
	argv = append(argv, strings.Fields(c.EngineArgs)...)
	if c.PLEPath != "" && model == c.ModelPath {
		argv = append(argv, "--ple", c.PLEPath)
	}
	if c.MTPPath != "" && model == c.ModelPath {
		argv = append(argv, "--mtp", c.MTPPath)
	}
	if n := c.maxRequest(); n > 0 {
		argv = append(argv, "--max-request", strconv.FormatInt(n, 10))
	}
	if c.steering != nil && model == c.ModelPath {
		argv = append(argv, "--steer", planPath)
	}
	gpu := strings.HasPrefix(filepath.Base(c.EnginePath), "tie-gpu")
	keeps := slices.Contains([]string{keepByClient, keepByToken, keepByKey}, c.PromptCache)
	if c.Slots > 1 || keeps && !gpu || c.steering.chosen() { // (a CPU engine says only with --slots whether it keeps prompts)
		n := strconv.Itoa(max(c.Slots, 1))
		if c.SlotsAuto && gpu {
			n = "auto" // the GPU engine goes by what its card has shown with the model
		}
		argv = append(argv, "--slots", n)
	}
	if keeps && !gpu && !strings.HasPrefix(filepath.Base(c.EnginePath), "tie-metal") {
		if c.PromptCacheMemory != keepAuto {
			argv = append(argv, "--keep-mem", strconv.Itoa(c.PromptCacheMemory))
		}
		if n := c.shares(); n > 1 { // (1 is the engine's own)
			argv = append(argv, "--keep-shares", strconv.Itoa(n))
		}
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
// With more, the CPUs of the mask are cut into n contiguous
// groups (the first groups get one more CPU when they do not divide evenly)
// and each worker gets threads, or one thread per CPU of its group (at most
// 64): an idle CPU per group costs 10 to 30% of the total. n is capped at
// the number of usable CPUs. Under a quota below the mask (docker run
// --cpus) nothing is pinned: every container of the machine would choose
// the same CPUs.
func planWorkers(n int, cpus []int, usable, threads int) []workerPlan {
	if n <= 1 {
		t := threads
		if t == 0 {
			t = defaultThreads(usable, cpus)
		}
		return []workerPlan{{Threads: t}}
	}
	pool := cpus
	if usable > 0 && len(pool) > usable { // a quota: so much time, but on which CPUs only the kernel knows
		pool = nil
	}
	total := len(pool)
	if total == 0 { // share the usable count, unpinned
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
			plans[i].Threads = defaultThreads(k, plans[i].CPUs)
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

// maxStreams: requests side by side on one HTTP/2 connection (of which there are maxHTTP2). A client with more waits, or
// opens another one.
const maxStreams = 64

// maxHead: a request's head, as in the images without an operating system. HTTP/2 counts 32 bytes more for each field.
const maxHead = 16 << 10

func newHTTPServer(cfg Config, h http.Handler, tlsConf *tls.Config, baseCtx context.Context, log *slog.Logger) *http.Server {
	hs := &http.Server{
		Addr:              cfg.Listen,
		Handler:           h,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       readTimeout,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    maxHead,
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
	unknown := settings.Unknown(os.Environ())
	if err != nil {
		if errors.Is(err, flag.ErrHelp) {
			os.Exit(0)
		}
		fmt.Fprintln(os.Stderr, "server:", err)
		if unknown != "" { // (perhaps that's why)
			fmt.Fprintln(os.Stderr, "server:", unknown)
		}
		os.Exit(2)
	}
	if healthcheck {
		os.Exit(probe(cfg))
	}
	if err := protected(cfg); err != nil && cfg.Split.me == 0 {
		fmt.Fprintln(os.Stderr, "server:", err)
		if unknown != "" {
			fmt.Fprintln(os.Stderr, "server:", unknown)
		}
		os.Exit(2)
	}
	var handler slog.Handler = slog.NewTextHandler(os.Stderr, nil)
	if cfg.LogFormat == "json" {
		handler = slog.NewJSONHandler(os.Stderr, nil)
	}
	log := slog.New(handler)
	if unknown != "" {
		log.Warn(unknown)
	}
	if n := heapLimit(cgroupMemFiles); n > 0 {
		log.Info("heap soft limit from the container's memory limit", "bytes", n)
	}
	if old := nvdriver.Old(nvdriver.Loaded()); old != "" {
		log.Warn("this machine's GPU driver is old: update it", "why", old)
	}
	tlsConf, reloader, err := newTLSConfig(cfg, log)
	if err != nil {
		log.Error("tls", "err", err)
		os.Exit(1)
	}

	// the model's files first: the prompt mode reads the model's header
	listen, status := fetchFiles(&cfg, tlsConf, log)
	if listen == nil {
		os.Exit(status)
	}
	if err := checkPLE(&cfg, log); err != nil {
		log.Error("PLE table", "err", err)
		os.Exit(1)
	}
	if err := checkMTP(&cfg); err != nil {
		log.Error("guessing layer", "err", err)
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
	if cfg.Split.on() {
		noProof = "the model runs on several machines, and the proof would name one of them"
		cfg.sums = sumModels(cfg, log)
	}
	if cfg.attesting {
		parts, stay := partsStay(cfg), filesStay(append(cfg.allFiles(), cfg.EnginePath)...)
		asMeasured = func() error { return cmp.Or(parts(), stay()) }
		headAsMeasured = filesStay(cfg.KevHead)
		cfg.sums = sumModels(cfg, log)
		for _, m := range []string{cfg.ModelPath, cfg.DraftModel} {
			if _, err := cfg.modelSum(m); err != nil {
				log.Error("attestation", "err", err)
				os.Exit(1)
			}
		}
	}

	// before the engine reads it: a damaged model file stops here
	cfg.modelFiles = statModel(cfg)
	if res, err := checkModels(cfg, log); err != nil {
		log.Error("model check", "err", err)
		os.Exit(1)
	} else {
		cfg.ModelCheck = string(res)
	}
	cfg.chatForms = map[string]int{}
	for path, asked := range map[string]string{cfg.ModelPath: cfg.ChatForm, cfg.DraftModel: ""} {
		if path == "" {
			continue
		}
		n, err := chatFormOf(path, asked, log)
		if err != nil {
			log.Error("chat template", "err", err)
			os.Exit(1)
		}
		cfg.chatForms[path] = n
	}
	if text, err := ggufText(cfg.ModelPath, "tokenizer.chat_template"); err == nil {
		cfg.preserves = strings.Contains(text, "preserve_thinking")
	}

	var why string
	cfg.modeAsked = userMode(cfg.EngineArgs) != ""
	cfg.EngineArgs, cfg.PromptMode, why = choosePromptMode(cfg, runtime.GOARCH, readCPUInfo())
	log.Info("prompt mode", "mode", cfg.PromptMode, "why", why)
	if cfg.Exact && cfg.PromptMode == "exact" {
		// -exact is TIE_EXACT=1 for the engine too: a GPU's starts in fast mode unless its arguments or the
		// variable say otherwise, and without TIE_ENGINE_DEFAULT_MODE the arguments don't
		settings.Set("TIE_EXACT", "1")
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
	var split *splitJoin
	if cfg.Split.on() {
		if split, err = cfg.Split.joiner(cfg, log); err != nil {
			log.Error("split", "err", err)
			os.Exit(1)
		}
		defer split.close()
	}
	nWorkers := cfg.Workers
	if nWorkers > 1 {
		var size int64
		for _, p := range modelparts.There(cfg.partsOf(cfg.ModelPath)) {
			if st, err := os.Stat(p); err == nil {
				size += st.Size()
			}
		}
		if capped := capWorkersByMemory(nWorkers, size, workerMemory(cgroupMemFiles)); capped < nWorkers {
			log.Warn("fewer workers than asked: each holds a copy of the model", "asked", nWorkers, "workers", capped,
				"model_bytes", size)
			nWorkers = capped
		}
	}
	plans := planWorkers(nWorkers, affinityCPUs(), cpuCount(), cfg.Threads)
	if split != nil {
		leaveOne(plans, cpuCount(), cfg.Threads)
		log.Info("split: this server passes on what the engines say to each other", "cpus", cpuCount(), "threads", plans[0].Threads)
	}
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
			Argv: engineArgvThreads(cfg, pl.Threads), Model: cfg.ModelPath, MaxRequest: cfg.maxRequest(), StartupTimeout: startupTimeout(cfg, append(modelparts.There(cfg.partsOf(cfg.ModelPath)), cfg.PLEPath, cfg.MTPPath)...), CancelTimeout: cfg.CancelTimeout,
			StopTimeout: 5 * time.Second, BackoffMin: 500 * time.Millisecond, BackoffMax: 30 * time.Second,
			StableAfter: time.Minute, CPUs: pl.CPUs, Name: name, Slots: cfg.Slots, Drafts: cfg.DraftModel != "", Unchanged: asMeasured, OnRefused: onRefused, Plan: cfg.steerPlan(), Needs: cfg.steerNeeds(), Split: split,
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
	srv.metrics.drafts(specStats)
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
	answers := srv.Handler()
	if split != nil && split.follows {
		answers = followHandler(cfg, sups[0])
	}
	hs := newHTTPServer(cfg, answers, tlsConf, baseCtx, log)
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
		log.Warn("the bearer token crosses the network in clear text: TIE_API_KEY is set, TLS is off and the listen address is not loopback")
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
		if exactInstead(cfg, att != nil, sups) {
			log.Warn("the engine does not start with this model in the image's default mode: starting it in exact mode", "mode", cfg.PromptMode, "reason", cannot)
			settings.Set("TIE_MODE_REFUSED", cannot)
			self, err := os.Executable()
			if err == nil {
				err = syscall.Exec(self, os.Args, os.Environ())
			}
			log.Error("starting again in exact mode", "err", err)
		}
		if att != nil {
			att.Close()
		}
		if first := settings.Get("TIE_MODE_REFUSED"); first != "" && cfg.PromptMode == "exact" {
			log.Error("the engine started in neither mode", "mode", cfg.DefaultMode, "reason", first)
		}
		log.Error("stopped: the engine does not start with this model and these settings, and starting it again would not help", "reason", cannot)
		os.Exit(1)
	}
	log.Info("stopped")
}

// severalCtx is the context of several engines on one machine (workers, a draft model) when none is
// asked for: they load side by side, so what is free when one of them looks isn't its to take.
const severalCtx = 8192

// slotsAuto is TIE_SLOTS=auto before it is settled: no number that anybody can ask for.
const slotsAuto = -1 << 31

// TIE_PROMPT_CACHE.
const (
	keepByClient = "client" // requests of one client, and with the same key if they send one (the default)
	keepByToken  = "token"  // requests with the same credentials, from any address
	keepByKey    = "key"    // as client, and only those with a prompt_cache_key
	keepOff      = "off"
)

// keepAuto is TIE_PROMPT_CACHE_MEMORY=auto: the engine goes by the memory that is free.
const keepAuto = -1

// maxShares: one place for each (keep_many.inc KM_MAX - 1); severalShares: the shares of a server whose clients have
// credentials of their own, three places for each.
const maxShares, severalShares = 15, 5

// steerSetting is the first setting of steering that is given, the switch aside; empty: none.
func (c *Config) steerSetting() string {
	for _, s := range [][2]string{{c.SteerPath, "TIE_STEER (-steer)"}, {c.SteerDir, "TIE_STEER_DIR (-steer-dir)"}, {c.SteerAlpha, "TIE_STEER_ALPHA (-steer-alpha)"},
		{c.SteerDefault, "TIE_STEER_DEFAULT (-steer-default)"}, {c.SteerMax, "TIE_STEER_MAX (-steer-max)"}} {
		if s[0] != "" {
			return s[1]
		}
	}
	return ""
}

// shares is TIE_PROMPT_CACHE_SHARES, settled: with a token and no client certificates all clients are one.
func (c Config) shares() int {
	switch {
	case c.PromptCacheShares > 0:
		return c.PromptCacheShares
	case c.APIKey != "" && c.TLSClientCA == "":
		return 1
	}
	return severalShares
}

// atoiAuto is strconv.Atoi, and "auto" for TIE_CTX_LEN is 0 (the engine's -c auto), for TIE_SLOTS slotsAuto, for TIE_PROMPT_CACHE_MEMORY keepAuto.
func atoiAuto(name, s string) (int, error) {
	if name == "TIE_CTX_LEN" && s == "auto" {
		return 0, nil
	}
	if name == "TIE_PROMPT_CACHE_MEMORY" && s == "auto" {
		return keepAuto, nil
	}
	if name == "TIE_SLOTS" && s == "auto" {
		return slotsAuto, nil
	}
	return strconv.Atoi(s)
}
