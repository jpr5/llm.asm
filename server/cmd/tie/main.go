// Command tie checks a TIE server's attestation (docs/ATTESTATION.md)
// and the replay receipts an attesting server signs (docs/RECEIPTS.md).
//
//	tie start azure|google|aws --model M [--dry-run]     (start.go)
//	tie list [CLOUD], tie stop NAME [--dry-run], tie verify NAME
//	tie verify --attest URL [--token T] [--manifest BUILD.JSON] [--insecure-tls] [--save DIR]
//	                  [--tls-key HEX] [--receipt FILE [--request FILE]] [expectations]
//	tie verify --url URL | --image IMAGE [--rerun] | --model FILE [--manifest BUILD.JSON]     (verify_image.go)
//	tie replay RECEIPT REQUEST --url URL | --engine ASM-LLM --model FILE     (replay.go)
//	tie build MODEL.gguf --name NAME --base REPO --license FILE     (build.go)
//	tie serve MODEL.gguf [--split 1/2 --at ADDRESS]     (serve.go)
//	tie check MODEL.gguf, tie raw-memory MODEL.gguf ARCH     (check.go)
//	tie chip [--bench]     (chip.go)
//	tie offline --evidence FILE --nonce HEX [--tls-key HEX] [--at TIME] [expectations]
//	tie verify --receipt FILE --evidence DIR [--request FILE] [--at DATE] [expectations]
//	tie gpu --report FILE [--nonce HEX] [--at TIME] [--json] [--fetch-certs [--save FILE] | --nvidia-collateral FILE]
//
// verify --receipt FILE --evidence DIR checks a signed receipt, or the whole answer
// that carried it, against evidence saved from the server start that made it
// (verify --attest --save DIR, or the evidence file itself), offline.
//
// verify --attest URL --receipt FILE checks it against evidence that it asks the server
// for now. For one without a signature, of the no-OS image, it asks for evidence
// for this receipt; with --save, --evidence then checks it offline too.
//
// gpu checks a report signed by an NVIDIA GPU, on its own (gpu.go).
//
// Over https the server's measured TLS key must be the key of the
// connection the evidence came over. Expectations: --engine-sha256 H,
// --server-sha256 H, --model FILE or --model-sha256 H, --ple FILE or --ple-sha256 H, --mtp FILE or --mtp-sha256 H, --draft-sha256 H, --kev-sha256 H, --snp-measurement H (repeatable), --pcr N=H
// (repeatable), --attest-platform P (repeatable; default: the confidential
// VMs, so not nitrotpm or google-vtpm), --allow-no-platform, --fetch-certs; for Intel TDX,
// --tdx-measurement H and --rtmr N=H (repeatable) and --collateral FILE, and
// --fetch-certs fetches Intel's collateral, without which the TCB status is
// not checked (a warning says so; tdx.go); for a GPU's report, --nvidia-collateral FILE,
// or --fetch-certs to get it from NVIDIA (nvidia.go); for the bare-metal
// image, --efi BOOTX64.EFI or --image-digest H (repeatable; PCR 4, on tdx RTMR1) and
// --config LLM.CFG (one without api_key=: the image refuses a token in its
// measured LLM.CFG and reads TIE_API_KEY from the user data). With --fetch-certs and --save, a VCEK fetched from AMD
// is saved with the evidence.
// Exit status 0 when every check passes, 1 when one fails, 2 on usage errors, 3 when --rerun had
// nothing to run and the rest passed.
package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"flag"
	"fmt"
	"io"
	"llm-asm/server/internal/settings"
	"llm-asm/server/internal/stdout"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/imagebuild"
	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/nvrim"
	"llm-asm/server/internal/shown"
)

// The options. What was asked for is checked or refused: a value that is empty (a
// shell variable nobody set), a second value for an option that takes one, and
// anything left on the command line are errors, never passed over.

var errEmpty = errors.New("it is empty")

type list []string

func (l *list) String() string { return strings.Join(*l, ",") }
func (l *list) Set(v string) error {
	if strings.TrimSpace(v) == "" {
		return errEmpty
	}
	*l = append(*l, v)
	return nil
}

type one struct {
	v   *string
	set bool
}

func (o *one) String() string {
	if o.v == nil {
		return ""
	}
	return *o.v
}
func (o *one) Set(v string) error {
	if strings.TrimSpace(v) == "" {
		return errEmpty
	}
	if o.set {
		return errors.New("it is given twice")
	}
	*o.v, o.set = v, true
	return nil
}

func oneVar(fs *flag.FlagSet, p *string, name, usage string) { fs.Var(&one{v: p}, name, usage) }

func oneOf(fs *flag.FlagSet, name, usage string) *string {
	p := new(string)
	oneVar(fs, p, name, usage)
	return p
}

// parse stops at the first thing that is no option, and flag drops the rest,
// options among them.
func parse(fs *flag.FlagSet, args []string) error {
	fs.Parse(args)
	if fs.NArg() > 0 {
		return fmt.Errorf("%q is no option: it and what follows it would not be checked", fs.Arg(0))
	}
	return nil
}

// pins reads N=HEX values, each N once and one that there is: 0 to most.
func pins(name string, l list, most int) (map[int]string, error) {
	m := map[int]string{}
	for _, p := range l {
		n, v, ok := strings.Cut(p, "=")
		i, err := strconv.Atoi(n)
		if !ok || err != nil || v == "" {
			return nil, fmt.Errorf("--%s %q: want N=HEX", name, p)
		} else if i < 0 || i > most {
			return nil, fmt.Errorf("--%s %q: there are 0 to %d", name, p, most)
		} else if _, err := hex.DecodeString(v); err != nil {
			return nil, fmt.Errorf("--%s %q: want N=HEX", name, p)
		}
		if _, twice := m[i]; twice {
			return nil, fmt.Errorf("--%s: %d is given twice", name, i)
		}
		m[i] = v
	}
	return m, nil
}

type common struct {
	manifest              string
	engine, server, model string
	ple, mtp, draft, kev  string
	modelFile, pleFile    string
	mtpFile               string
	steer                 steerExpect
	snp, pcrs, platforms  list
	bases                 list
	efis, images          list
	config, expectFile    string
	noPlatform, fetch     bool
	needGPU               bool
	jsonOut               bool
	nvidia                string
	machine, secretFile   string
	tdx                   tdxFlags
}

func (c *common) flags(fs *flag.FlagSet) {
	oneVar(fs, &c.manifest, "manifest", "expected build manifest (BUILD.JSON); default: the one the server serves")
	oneVar(fs, &c.engine, "engine-sha256", "expected sha256 of the engine binary")
	oneVar(fs, &c.server, "server-sha256", "expected sha256 of the server binary")
	oneVar(fs, &c.model, "model-sha256", "expected sha256 of the model file; needed when the manifest names no model")
	oneVar(fs, &c.modelFile, "model", "the model file you expect: its sha256 is compared")
	oneVar(fs, &c.pleFile, "ple", "the PLE table you expect, a Qwen4 model's second file")
	oneVar(fs, &c.ple, "ple-sha256", "expected sha256 of the PLE table, a Qwen4 model's second file; needed when the manifest does not name it")
	oneVar(fs, &c.mtpFile, "mtp", "the file with the model's guessing layer that you expect (mtp-*.gguf)")
	oneVar(fs, &c.mtp, "mtp-sha256", "expected sha256 of the file with the model's guessing layer")
	c.steer.flags(fs)
	oneVar(fs, &c.draft, "draft-sha256", "expected sha256 of the draft model")
	oneVar(fs, &c.kev, "kev-sha256", "expected sha256 of the Kev head")
	fs.Var(&c.snp, "snp-measurement", "accepted SEV-SNP launch measurement, hex (repeatable); without it only the ones TIE has seen pass on Azure, elsewhere a warning")
	fs.Var(&c.pcrs, "pcr", "pinned PCR value N=HEX (repeatable; nitrotpm: SHA-384 values)")
	fs.Var(&c.bases, "pcr-base", "accepted value of the measurement PCR before the server started, hex (repeatable); needed for a server that hasn't measured it itself, unless it is zero")
	fs.Var(&c.platforms, "attest-platform", "accept this platform and no other: azure-sev-snp, sev-snp, azure-tdx, tdx, nitrotpm or google-vtpm (repeatable; default: the confidential VMs, so not nitrotpm, which AWS vouches for, or google-vtpm, which Google and NVIDIA do)")
	fs.BoolVar(&c.noPlatform, "allow-no-platform", false, "accept evidence without a platform report (a TPM simulator; proves nothing about hardware)")
	fs.BoolVar(&c.fetch, "fetch-certs", false, "AMD SEV-SNP: fetch a missing VCEK and the revocation list from AMD's key distribution service; Intel TDX: fetch Intel's collateral and check the TCB status and revocation; a GPU's report: fetch NVIDIA's reference values and revocation answers")
	fs.BoolVar(&c.needGPU, "need-gpu", false, "fail unless an NVIDIA GPU in the machine has signed a report, too")
	fs.BoolVar(&c.jsonOut, "json", false, "print the checks as JSON")
	fs.Var(&c.efis, "efi", "bare metal: the BOOTX64.EFI expected in PCR 4 or, on Google Cloud's TDX, RTMR1 (repeatable)")
	fs.Var(&c.images, "image-digest", "bare metal: accepted Authenticode digest of BOOTX64.EFI, hex: SHA-256 (PCR 4) or SHA-384 (RTMR1) (repeatable)")
	oneVar(fs, &c.config, "config", "bare metal: the expected LLM.CFG")
	oneVar(fs, &c.expectFile, "expect", "bare metal: the boot image, the LLM.CFG and the build manifest expected, in one file (tie expect writes it), in place of --efi, --image-digest, --config and --manifest")
	oneVar(fs, &c.machine, "machine-id", "the machine it has to be, as the cloud names it, and not the server: on Azure the VM's vmId, on AWS (nitrotpm) the instance's id, on Google Cloud (tdx, google-vtpm) PROJECTNUMBER/ZONE/INSTANCEID")
	oneVar(fs, &c.secretFile, "machine-secret", "file with the secret that the machine was started with (TIE_ATTEST_MACHINE_SECRET_FILE), or the server.json that tie start keeps: shows that this is that machine")
	nvidiaFlag(fs, &c.nvidia)
	c.tdx.flags(fs)
}

func (c *common) expect(nonce []byte) (verify.Expect, error) {
	for _, f := range []struct {
		name, file string
		sum        *string
	}{{"model", c.modelFile, &c.model}, {"ple", c.pleFile, &c.ple}, {"mtp", c.mtpFile, &c.mtp}} {
		if f.file == "" {
			continue
		}
		if *f.sum != "" {
			return verify.Expect{}, fmt.Errorf("give --%s or --%s-sha256, one of them", f.name, f.name)
		}
		var err error
		if *f.sum, err = sumOf(f.file, c.modelFile, c.pleFile); err != nil {
			return verify.Expect{}, fmt.Errorf("--%s: %v", f.name, err)
		}
	}
	e := verify.Expect{Nonce: nonce, EngineSHA256: c.engine, ServerSHA256: c.server, ModelSHA256: c.model,
		FileSHA256: map[string]string{"ple": c.ple, "mtp": c.mtp, "draft": c.draft, "kev": c.kev}, SNPMeasurements: c.snp, Platforms: c.platforms,
		AllowNoPlatform: c.noPlatform, NeedGPU: c.needGPU, FetchCerts: c.fetch, MachineID: c.machine}
	if err := c.steer.expect(&e); err != nil {
		return e, err
	}
	for _, h := range c.bases {
		if b, err := hex.DecodeString(h); err != nil || len(b) != 32 && len(b) != 48 {
			return e, fmt.Errorf("--pcr-base %s: want a SHA-256 or a SHA-384 register's value, hex", h)
		}
		e.PCRBases = append(e.PCRBases, h)
	}
	if c.secretFile != "" {
		var err error
		if e.MachineSecret, err = attest.ReadMachineSecret(c.secretFile); err != nil {
			return e, fmt.Errorf("--machine-secret: %v", err)
		}
	}
	if c.manifest != "" {
		b, err := os.ReadFile(c.manifest)
		if err != nil {
			return e, err
		}
		e.Manifest = b
	}
	config := func(name string, b []byte) error {
		if err := verify.CheckBareMetalConfig(b); err != nil {
			return fmt.Errorf("--%s: %v", name, err)
		}
		s := sha256.Sum256(b)
		e.ConfigSHA256 = hex.EncodeToString(s[:])
		return nil
	}
	if c.expectFile != "" {
		for _, o := range []struct {
			name string
			set  bool
		}{{"efi", len(c.efis) > 0}, {"image-digest", len(c.images) > 0}, {"config", c.config != ""}, {"manifest", c.manifest != ""}} {
			if o.set {
				return e, fmt.Errorf("give --expect or --%s, one of them: the file has that in it", o.name)
			}
		}
		b, err := os.ReadFile(c.expectFile)
		if err != nil {
			return e, err
		}
		x, err := verify.ParseImageExpect(b)
		if err != nil {
			return e, fmt.Errorf("--expect %s: %v", c.expectFile, err)
		}
		e.ImageDigests, e.Manifest, e.ImageHTTPS = x.Digests(), []byte(x.Manifest), &x.HTTPS
		if err := config("expect", []byte(x.Config)); err != nil {
			return e, err
		}
	}
	for _, p := range c.platforms {
		if !slices.Contains(attest.Platforms, p) {
			return e, fmt.Errorf("--attest-platform %q: one of %s", p, strings.Join(attest.Platforms, ", "))
		}
	}
	for _, d := range c.images {
		if b, err := hex.DecodeString(d); err != nil || len(b) != 32 && len(b) != 48 {
			return e, fmt.Errorf("--image-digest %s: want a SHA-256 or a SHA-384, hex", d)
		}
		e.ImageDigests = append(e.ImageDigests, d)
	}
	https := 0
	for _, f := range c.efis {
		program, err := os.ReadFile(f)
		if err != nil {
			return e, fmt.Errorf("--efi %s: %v", f, err)
		}
		d, err := verify.ImageDigests(program)
		if err != nil {
			return e, fmt.Errorf("--efi %s: %v", f, err)
		}
		if verify.HasHTTPS(program) {
			https++
		}
		e.ImageDigests = append(e.ImageDigests, d...)
	}
	if len(c.efis) > 0 && len(c.images) == 0 && (https == 0 || https == len(c.efis)) { // the same for each image accepted
		yes := https > 0
		e.ImageHTTPS = &yes
	}
	if c.config != "" {
		b, err := os.ReadFile(c.config)
		if err != nil {
			return e, err
		}
		if err := config("config", b); err != nil {
			return e, err
		}
	}
	var err error
	if e.PCRs, err = pins("pcr", c.pcrs, 23); err != nil {
		return e, err
	}
	return e, nil
}

// cmdExpect prints the file that --expect takes (scripts/gpu/image.sh keeps it beside the image).
func cmdExpect(args []string) (bool, error) {
	fs := flag.NewFlagSet("expect", flag.ExitOnError)
	efi := oneOf(fs, "efi", "the image's BOOTX64.EFI")
	config := oneOf(fs, "config", "its LLM.CFG")
	manifest := oneOf(fs, "manifest", "its BUILD.JSON")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	if *efi == "" || *config == "" || *manifest == "" {
		return false, errors.New("expect needs --efi, --config and --manifest: the files that are in the image")
	}
	cb, err := os.ReadFile(*config)
	if err != nil {
		return false, err
	}
	mb, err := os.ReadFile(*manifest)
	if err != nil {
		return false, err
	}
	e, err := verify.NewImageExpect(*efi, cb, mb)
	if err != nil {
		return false, err
	}
	b, err := e.JSON()
	if err == nil {
		_, err = stdout.Std.Write(b)
	}
	return err == nil, err
}

// sumOf is the SHA-256 of a file; the model's is one over those of all its files, if it is in several.
func sumOf(name, model, ple string) (string, error) {
	if name == model {
		return modelparts.SHA256(model, ple)
	}
	return fileSHA256(name)
}

func fileSHA256(name string) (string, error) {
	f, err := os.Open(name)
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

func say(format string, a ...any) { fmt.Fprintf(os.Stderr, format+"\n", a...) }

// first takes a word in front of the options.
func first(args []string) (string, []string) {
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		return args[0], args[1:]
	}
	return "", args
}

// interruptible ends with Ctrl-C.
func interruptible() (context.Context, context.CancelFunc) {
	return signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
}

// A release sets both (scripts/dist/tie-program.sh).
var version, commit = "", ""

// cmdVersion also names the images that tie start may run.
func cmdVersion() error {
	v := "tie, built from source"
	if version != "" {
		v = "tie " + version + ", commit " + commit
	}
	stdout.Println(v)
	return showImages()
}

func usage() {
	fmt.Fprint(os.Stderr, `tie: a TIE server of your own on a confidential VM, and the proof of what it runs

  tie start CLOUD --model MODEL     create one (azure, google or aws), check it, ask it a question
  tie list [CLOUD]                  what start made that is still there
  tie stop NAME                     delete one, and show that nothing is left
  tie verify NAME                   check one again

  tie verify --attest URL           check any TIE server
  tie verify --receipt FILE --evidence DIR    check a saved answer, without a network
  tie verify --url URL | --image IMAGE | --model FILE    check a server, an image or a file against its build manifest
  tie replay ANSWER REQUEST --url URL         ask again, and see that the same answer comes
  tie expect --efi FILE --config FILE --manifest FILE    what a no-OS image has to prove, for --expect
  tie offline, tie gpu              check saved evidence, or a GPU's report, on its own
  tie build MODEL.gguf --name NAME --base REPO --license FILE    a container image of a model of your own
  tie serve MODEL.gguf [--split 1/2 --at ADDRESS]    a server on this machine, or one machine's part of a model on several
  tie check MODEL.gguf              whether the engine takes a model file, and what is wrong with it
  tie steer FILE                    what a steering file does, or why it is refused
  tie chip [--bench]                what the engine makes of this machine's CPU, and how fast each of its kernels is
  tie version                       this program's release, and the images it can start

start and stop take --dry-run: they show the commands and change nothing in the cloud.
tie COMMAND --help lists a command's options.
`)
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	if s := settings.Unknown(os.Environ()); s != "" {
		fmt.Fprintln(os.Stderr, "tie:", s)
	}
	var ok bool
	var err error
	switch os.Args[1] {
	case "version":
		ok, err = true, cmdVersion()
	case "start":
		ok, err = cmdStart(os.Args[2:])
	case "list":
		ok, err = cmdList(os.Args[2:])
	case "stop":
		ok, err = cmdStop(os.Args[2:])
	case "verify":
		if name, rest := first(os.Args[2:]); name != "" {
			ok, err = verifyNamed(name, rest)
		} else {
			ok, err = cmdVerify(rest)
		}
	case "replay":
		ok, err = cmdReplay(os.Args[2:])
	case "build":
		ok, err = cmdBuild(os.Args[2:])
	case "chip":
		ok, err = cmdChip(os.Args[2:])
	case "check":
		ok, err = cmdCheck(os.Args[2:])
	case "raw-memory":
		ok, err = cmdRawMemory(os.Args[2:])
	case "offline":
		ok, err = cmdOffline(os.Args[2:])
	case "expect":
		ok, err = cmdExpect(os.Args[2:])
	case "serve":
		ok, err = cmdServe(os.Args[2:])
	case "steer":
		ok, err = cmdSteer(os.Args[2:])
	case "gpu":
		ok, err = cmdGPU(os.Args[2:])
	default:
		usage()
	}
	var refused *imagebuild.Refused // a line for each problem, each made printable already
	if errors.As(err, &refused) {
		fmt.Fprintln(os.Stderr, "tie:", err)
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "tie:", printable(err.Error()))
		os.Exit(2)
	}
	if err := stdout.Missing(); err != nil {
		fmt.Fprintln(os.Stderr, "tie:", printable(err.Error()))
		ok = false
	}
	if !ok {
		os.Exit(1)
	}
}

var jsonOut bool

// showTo is where checks are printed: tie start reads them first.
var showTo io.Writer = stdout.Std

func show(title string, r *verify.Result) {
	if jsonOut {
		b, _ := json.Marshal(map[string]any{"section": title, "checks": r.Checks})
		fmt.Fprintln(showTo, string(b))
		return
	}
	fmt.Fprintln(showTo, title)
	for _, c := range r.Checks {
		fmt.Fprintf(showTo, "  %-4s %s\n", c.Status, printable(c.What))
	}
}

// printable keeps what a server wrote from acting on the terminal or passing for
// lines of this program: control characters are shown as escapes, and a line has
// an end.
func printable(s string) string {
	const most = 4000
	if len(s) > most {
		s = s[:most] + "…"
	}
	if strings.IndexFunc(s, func(r rune) bool { return !unicode.IsPrint(r) }) < 0 && utf8.ValidString(s) {
		return s
	}
	q := strconv.Quote(s)
	return strings.ReplaceAll(q[1:len(q)-1], `\"`, `"`)
}

// client: one connection's worth of TLS state. peer is the key (TLSKeyDigest)
// of the server certificate of every TLS handshake, which must not change.
type client struct {
	http *http.Client
	peer []byte
	cert *x509.Certificate // the last one
	err  error
	// plain: the user has said --plain-http (openWay)
	plain bool
}

func newClient(insecure bool) *client {
	c := &client{}
	tc := &tls.Config{InsecureSkipVerify: insecure, VerifyConnection: func(cs tls.ConnectionState) error {
		k := attest.TLSKeyDigest(cs.PeerCertificates[0])
		if c.peer != nil && !bytes.Equal(c.peer, k) {
			c.err = fmt.Errorf("the server's TLS key changed between connections")
			return c.err
		}
		c.peer, c.cert = k, cs.PeerCertificates[0]
		return nil
	}}
	// a redirect could lead from https to plain http, token and all, and the
	// evidence would not have come over the connection whose key is checked
	c.http = &http.Client{Timeout: 10 * time.Minute, CheckRedirect: func(r *http.Request, _ []*http.Request) error {
		return fmt.Errorf("the server redirects to %s: give --attest the server itself", r.URL.Redacted())
	}, Transport: &http.Transport{TLSClientConfig: tc, ForceAttemptHTTP2: true}}
	return c
}

// openWay: a token goes to another machine only encrypted, unless the user has said --plain-http.  Whoever reads it on the way can use the server.
func openWay(address string, plain bool) error {
	u, err := url.Parse(address)
	if err != nil {
		return err
	}
	ip, _ := netip.ParseAddr(u.Hostname())
	if strings.EqualFold(u.Scheme, "https") || plain || ip.IsLoopback() || strings.EqualFold(u.Hostname(), "localhost") {
		return nil
	}
	return fmt.Errorf("%s is plain HTTP, so the token could be read on the way, and whoever reads it can use the server.  It was not sent.  Use https if the server has it, or add --plain-http", u.Host)
}

func (c *client) request(method, url, token string, body []byte) ([]byte, error) {
	return c.requestContext(context.Background(), method, url, token, body)
}

func (c *client) requestContext(ctx context.Context, method, url, token string, body []byte) ([]byte, error) {
	req, err := http.NewRequestWithContext(ctx, method, url, bytes.NewReader(body))
	if err != nil {
		return nil, shown.Error(err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		if err := openWay(url, c.plain); err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := c.http.Do(req)
	if err = shown.Error(err); err != nil {
		var unk x509.UnknownAuthorityError
		if errors.As(err, &unk) {
			return nil, fmt.Errorf("%v (a self-signed certificate: --insecure-tls; the attestation then checks the key)", err)
		}
		return nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(io.LimitReader(resp.Body, 64<<20))
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		err := fmt.Errorf("%s %s: %s: %s", method, url, resp.Status, strings.TrimSpace(string(b)))
		var said struct {
			Error struct{ Code, Message string }
		}
		if resp.StatusCode == http.StatusNotFound && json.Unmarshal(b, &said) == nil && said.Error.Code == "no_proof" {
			return nil, &noProof{err, said.Error.Message}
		}
		if resp.StatusCode == http.StatusUnauthorized {
			err = fmt.Errorf("%w: %v", errUnauthorized, err)
		}
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode == http.StatusServiceUnavailable && resp.Header.Get("Retry-After") != "" {
			s, _ := strconv.Atoi(resp.Header.Get("Retry-After"))
			err = &heldBack{err, time.Duration(min(max(s, 1), 3600)) * time.Second}
		}
		return nil, err
	}
	return b, nil
}

var errUnauthorized = errors.New("the server wants its token (--token, or TIE_API_KEY)")

// noProof: the server answers that it has no evidence, and why.
type noProof struct {
	error
	why string
}

// heldBack: not now, but again in after. A server gives strangers only so much evidence,
// and a no-OS image none while it works on a request, or before its TPM has its certificate.
type heldBack struct {
	error
	after time.Duration
}

// patience is how long tie verify asks again without the token.
var patience = 30 * time.Second

const plainHelp = "for a server without HTTPS on another machine: send the token although it can be read on the way"

// cmdVerify: a server (--attest), or a receipt against saved evidence (--evidence).
func cmdVerify(args []string) (bool, error) { return verifyWith(args, nil) }

// verifyWith: known is the key (TLSKeyDigest) of an https server that has passed already. It gets the
// token at once, for what it doesn't tell strangers, and a server with another key gets nothing.
func verifyWith(args []string, known []byte) (bool, error) { return verifyPeer(args, known, nil) }

// verifyPeer is verifyWith, and peer gets the key of the https server that has passed, from the connection that it passed over.
func verifyPeer(args []string, known []byte, peer *[]byte) (bool, error) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	var c common
	c.flags(fs)
	url := oneOf(fs, "attest", "the server's URL")
	token := fs.String("token", settings.Get("TIE_API_KEY"), "bearer token (env TIE_API_KEY)")
	insecure := fs.Bool("insecure-tls", false, "https: accept a certificate no CA signed (self-signed); its key is still checked against the attestation. The token goes out only to a key that has passed, or that --tls-key names")
	keyHex := oneOf(fs, "tls-key", "the server's TLS key, if you know it (sha256 of the certificate's SubjectPublicKeyInfo, hex): a server with another gets nothing. With --evidence: the key it was fetched over; default the one that --save kept beside it")
	save := oneOf(fs, "save", "directory to write the evidence and nonce into")
	recFile := oneOf(fs, "receipt", "a receipt, or the whole answer that carried it. With --attest the server has to be the one that made it, not started again since")
	reqFile := oneOf(fs, "request", "with --receipt: the request body as sent, checked against the receipt")
	evFile := oneOf(fs, "evidence", "with --receipt, without a network: the directory --save wrote, or an evidence file, of the server start that made the receipt")
	at := oneOf(fs, "at", "with --evidence: "+atHelp+", for nitrotpm the document's own time")
	plain := fs.Bool("plain-http", false, plainHelp)
	var p plainVerify
	p.flags(fs)
	if err := parse(fs, args); err != nil {
		return false, err
	}
	jsonOut = c.jsonOut
	given := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { given[f.Name] = true })
	if p.wanted(given) {
		if err := verifyOptions(given); err != nil {
			return false, err
		}
		p.plain = *plain
		return p.run(&c, *token)
	}
	if *keyHex != "" {
		k, err := hex.DecodeString(strings.TrimSpace(*keyHex))
		if err != nil || len(k) != sha256.Size {
			return false, errors.New("--tls-key: want 64 hex digits")
		}
		if known != nil && !bytes.Equal(known, k) {
			return false, errors.New("--tls-key is not the key that has passed")
		}
		known = k
	}
	switch {
	case *url != "" && (*evFile != "" || *at != ""):
		return false, errors.New("--evidence and --at go with --receipt alone: --attest asks the server for new evidence")
	case *evFile != "":
		if *recFile == "" {
			return false, errors.New("--evidence needs --receipt FILE (tie offline checks evidence on its own)")
		}
		if *save != "" || *insecure {
			return false, errors.New("--save and --insecure-tls need --attest URL")
		}
		if err := verifyOptions(given); err != nil {
			return false, err
		}
		return verifySaved(&c, *recFile, *reqFile, *evFile, *at, known)
	case *url == "" && *recFile != "":
		return false, errors.New("--receipt needs --evidence DIR, what tie verify --attest URL --save DIR wrote, or --attest URL")
	case *url == "":
		return false, errors.New("what to check: NAME, --attest URL, --receipt FILE --evidence DIR, --url URL, --image IMAGE, or --model FILE --manifest BUILD.JSON")
	}
	base := strings.TrimRight(*url, "/")
	https := strings.HasPrefix(strings.ToLower(base), "https://")
	if known != nil && !https {
		return false, errors.New("--tls-key needs an https address")
	}
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return false, err
	}
	rec, request, err := receiptFiles(*recFile, *reqFile)
	if err != nil {
		return false, err
	}
	if err := verifyOptions(given); err != nil {
		return false, err
	}
	ask := base + "/v1/attestation?nonce=" + hex.EncodeToString(nonce)
	if rec != nil {
		if _, _, err := attest.SplitReceipt(rec); errors.Is(err, attest.ErrUnsigned) {
			b, _ := attest.ReceiptBytes(rec) // as SplitReceipt has read it
			h := sha256.Sum256(b)
			ask += "&receipt=" + hex.EncodeToString(h[:])
		} else if err != nil {
			return false, err
		}
	}
	cl := newClient(*insecure)
	cl.peer, cl.plain = known, *plain
	first := "" // a server that a CA vouches for may have the token, any other has to ask for it
	if https && (!*insecure || known != nil) {
		first = *token
	}
	end := time.Now().Add(patience)
	raw, err := cl.request("GET", ask, first, nil)
	var held *heldBack
	for errors.As(err, &held) && time.Until(end) >= held.after {
		time.Sleep(held.after)
		raw, err = cl.request("GET", ask, first, nil)
	}
	if (errors.Is(err, errUnauthorized) || errors.As(err, &held)) && *token != first {
		if https && *insecure && known == nil { // who would get it isn't known yet
			if e := c.passes(cl, base); e != nil {
				return false, fmt.Errorf("%w.  The token was not sent, because nothing shows whose server this is: %v.  "+
					"Start the server with TIE_ATTEST_OPEN=1 and say which machine it is (--machine-id or --machine-secret), "+
					"or give the server's key (--tls-key), or use a certificate that an authority signed", err, e)
			}
		}
		raw, err = cl.request("GET", ask, *token, nil)
	}
	var none *noProof
	if errors.As(err, &none) {
		show("attestation "+base, &verify.Result{Checks: []verify.Check{{Status: "FAIL", What: "the server gives a proof: " + none.why}}})
		verdict(false)
		return false, nil
	}
	if err != nil {
		return false, err
	}
	ev, raw, err := c.evidence(raw)
	if err != nil {
		return false, err
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	if *save != "" { // before anything else can fail
		if err := saveEvidence(*save, raw, nonce, exp); err != nil {
			return false, fmt.Errorf("--save: %v", err)
		}
	}
	nv, err := c.collateral(&exp, ev, "")
	if err != nil {
		return false, err
	}
	if https {
		exp.TLSKey = hex.EncodeToString(cl.peer)
	}
	var res *verify.Result
	if rec != nil {
		res = verify.VerifyReceipt(rec, request, ev, exp)
	} else {
		res = verify.Verify(ev, exp)
	}
	if !https {
		res.Checks = append(res.Checks, verify.Check{Status: "warn", What: plainHTTP})
		if slices.ContainsFunc(ev.Events, func(e attest.Event) bool { return e.Name == "tls" }) {
			res.Checks = append(res.Checks, verify.Check{Status: "FAIL", What: "the server has HTTPS, with a key that it measured, and this connection is plain HTTP: somebody in between passes its evidence on (use https)"})
		}
	}
	show("attestation "+base, res)
	if *save != "" {
		if err := errors.Join(saveEvidence(*save, raw, nonce, exp), saveNVIDIA(*save, nv)); err != nil {
			return false, fmt.Errorf("--save: %v", err)
		}
	}
	ok := res.OK()
	if *save != "" {
		if err := saveCertificate(*save, cl.cert, ok && whose(exp)); err != nil {
			return false, fmt.Errorf("--save: %v", err)
		}
	}
	verdict(ok)
	if ok && peer != nil {
		*peer = cl.peer
	}
	return ok, nil
}

// passes: the server that cl is connected to gives evidence to strangers, and it passes, for the
// machine that the caller named. After that cl talks to no other key, so this one may have the token.
func (c *common) passes(cl *client, base string) error {
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return err
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return err
	}
	if !whose(exp) {
		return errors.New("neither --machine-id nor --machine-secret says which machine it has to be")
	}
	raw, err := cl.request("GET", base+"/v1/attestation?nonce="+hex.EncodeToString(nonce), "", nil)
	if err != nil {
		return errors.New("it gives a stranger no evidence")
	}
	ev, _, err := c.evidence(raw)
	if err != nil {
		return err
	}
	if _, err := c.collateral(&exp, ev, ""); err != nil {
		return err
	}
	exp.TLSKey = hex.EncodeToString(cl.peer)
	for _, k := range verify.Verify(ev, exp).Checks {
		if k.Status == "FAIL" {
			return fmt.Errorf("its evidence doesn't pass: %s", k.What)
		}
	}
	return nil
}

// evidence reads a server's evidence, and with --fetch-certs gets the certificates that a no-OS image
// leaves out. raw is then the evidence with them, as it is saved.
func (c *common) evidence(raw []byte) (*attest.Evidence, []byte, error) {
	ev, err := attest.ReadEvidence(raw)
	if err != nil {
		return nil, nil, fmt.Errorf("evidence: %v", err)
	}
	fill := func(get func() error) {
		if err := get(); err != nil {
			fmt.Fprintln(os.Stderr, "tie:", printable(err.Error()))
		} else if b, err := json.Marshal(ev); err == nil {
			raw = b
		}
	}
	if c.fetch && ev.Platform != nil && ev.Platform.VCEK == "" { // from AMD
		fill(func() error { return verify.FillVCEK(ev) })
	}
	if c.fetch && ev.Platform != nil && ev.Platform.Type == attest.PlatformGoogleVTPM && ev.Platform.Chain == "" &&
		(len(c.platforms) == 0 || slices.Contains(c.platforms, attest.PlatformGoogleVTPM)) { // from Google, and not for a server that has to be somewhere else
		fill(func() error { return verify.FillGoogleCA(ev, fetchGoogleCA) })
	}
	return ev, raw, nil
}

// collateral is what Intel, AMD and NVIDIA say beside the evidence: kept in dir, given, or fetched.
func (c *common) collateral(exp *verify.Expect, ev *attest.Evidence, dir string) (*nvrim.Collateral, error) {
	if err := c.tdx.expect(exp, ev, dir, c.fetch); err != nil {
		return nil, err
	}
	if err := amdRevocation(exp, ev, dir, c.fetch); err != nil {
		return nil, err
	}
	nv, err := nvidia(ev.GPU, c.nvidia, dir, c.fetch, exp.Now)
	if nv != nil {
		exp.GPUReference = nv
	}
	return nv, err
}

// savedKey is the key of the connection that the evidence in file came over, as saveEvidence kept it; "" if it kept none.
func savedKey(file string) (string, error) {
	if filepath.Base(file) != "evidence.json" {
		return "", nil
	}
	b, err := os.ReadFile(filepath.Join(filepath.Dir(file), "tls-key.hex"))
	if errors.Is(err, os.ErrNotExist) {
		return "", nil
	}
	return strings.TrimSpace(string(b)), err
}

// plainHTTP is the same for evidence and for a receipt, so that tie start says it once.
const plainHTTP = "plain HTTP: what goes over this connection, the token too, can be read on the way, and only a signed receipt ties an answer to the attested server: somebody in between could have passed this proof on and answer in its place (use https where the server has it)"

// receiptFiles reads the receipt and the request, nil for one not given.
func receiptFiles(receipt, request string) (rec, req []byte, err error) {
	if receipt == "" {
		if request != "" {
			err = errors.New("--request goes with --receipt")
		}
		return nil, nil, err
	}
	if rec, err = os.ReadFile(receipt); err == nil && request != "" {
		req, err = os.ReadFile(request)
	}
	return rec, req, err
}

// saveEvidence writes what the offline checks need. A TLS key of an earlier run
// in dir goes when this one had none: it would be read as this evidence's.
func saveEvidence(dir string, raw, nonce []byte, exp verify.Expect) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "evidence.json"), raw, 0o644); err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dir, "nonce.hex"), []byte(hex.EncodeToString(nonce)+"\n"), 0o644); err != nil {
		return err
	}
	if err := saveCollateral(dir, exp.TDXCollateral); err != nil {
		return err
	}
	if err := saveAMD(dir, exp.AMDRevocation); err != nil {
		return err
	}
	key := filepath.Join(dir, "tls-key.hex")
	if exp.TLSKey != "" {
		return os.WriteFile(key, []byte(exp.TLSKey+"\n"), 0o644)
	}
	if err := os.Remove(key); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

// certificate is the name of what saveCertificate writes.
const certificate = "server.crt"

// whose: the check was told which machine it has to be. If not, a machine of somebody else's that
// runs the same has passed too, and its certificate isn't one to trust.
func whose(e verify.Expect) bool { return e.MachineID != "" || len(e.MachineSecret) > 0 }

// saveCertificate writes the certificate of a server that has passed (ok), for programs that take
// one to trust in a file. An authority's isn't written: whoever has its key could pass for
// any other server too. An older one goes: the server's key is new at every start.
func saveCertificate(dir string, cert *x509.Certificate, ok bool) error {
	file := filepath.Join(dir, certificate)
	if ok && cert != nil && !cert.IsCA {
		return os.WriteFile(file, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: cert.Raw}), 0o644)
	}
	if err := os.Remove(file); err != nil && !os.IsNotExist(err) {
		return err
	}
	return nil
}

func verdict(ok bool) {
	if jsonOut {
		return
	}
	if ok {
		fmt.Fprintln(showTo, "verified")
	} else {
		fmt.Fprintln(showTo, "NOT verified")
	}
}

func cmdOffline(args []string) (bool, error) {
	fs := flag.NewFlagSet("offline", flag.ExitOnError)
	var c common
	c.flags(fs)
	evFile := oneOf(fs, "evidence", "evidence JSON (GET /v1/attestation)")
	nonceHex := oneOf(fs, "nonce", "the nonce it was asked with, hex")
	at := oneOf(fs, "at", atHelp)
	tlsKey := oneOf(fs, "tls-key", "the TLS key (sha256 of the certificate's SubjectPublicKeyInfo, hex) the evidence was fetched over")
	if err := parse(fs, args); err != nil {
		return false, err
	}
	jsonOut = c.jsonOut
	nonce, err := hex.DecodeString(strings.TrimSpace(*nonceHex))
	if err != nil || len(nonce) < attest.MinNonce || len(nonce) > attest.MaxNonce || *evFile == "" { // what a server takes
		return false, fmt.Errorf("--evidence and --nonce (16 to 64 bytes of hex) are required")
	}
	raw, err := os.ReadFile(*evFile)
	if err != nil {
		return false, err
	}
	ev, err := attest.ReadEvidence(raw)
	if err != nil {
		return false, fmt.Errorf("evidence: %v", err)
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	if exp.Now, err = parseAt(*at); err != nil {
		return false, err
	}
	exp.TLSKey, exp.Saved = strings.TrimSpace(*tlsKey), true
	if exp.TLSKey == "" {
		if exp.TLSKey, err = savedKey(*evFile); err != nil {
			return false, err
		}
	}
	if _, err := c.collateral(&exp, ev, filepath.Dir(*evFile)); err != nil {
		return false, err
	}
	res := verify.Verify(ev, exp)
	if exp.TLSKey == "" {
		res.Checks = append(res.Checks, verify.Check{Status: "warn", What: "TLS key NOT compared: nothing shows which server's connection this came over (--tls-key, from tls-key.hex)"})
	}
	show("attestation "+*evFile, res)
	ok := res.OK()
	verdict(ok)
	return ok, nil
}

const atHelp = "check the certificates and Intel's collateral as of this day (YYYY-MM-DD) or time (2026-12-22T21:00:00Z), when the evidence was saved, if one has expired since; default now"

// parseAt reads --at; the zero time for "".
func parseAt(s string) (time.Time, error) {
	if s == "" {
		return time.Time{}, nil
	}
	for _, f := range []string{time.DateOnly, time.RFC3339} {
		if t, err := time.Parse(f, s); err == nil {
			return t, nil
		}
	}
	return time.Time{}, fmt.Errorf("--at %q: want YYYY-MM-DD, or a time as 2026-12-22T21:00:00Z", s)
}

// verifySaved checks a receipt against saved evidence, offline.
func verifySaved(c *common, recFile, reqFile, evFile, at string, key []byte) (bool, error) {
	rec, request, err := receiptFiles(recFile, reqFile)
	if err != nil {
		return false, err
	}
	if st, err := os.Stat(evFile); err == nil && st.IsDir() {
		evFile = filepath.Join(evFile, "evidence.json")
	}
	raw, err := os.ReadFile(evFile)
	if err != nil {
		return false, err
	}
	ev, err := attest.ReadEvidence(raw)
	if err != nil {
		return false, fmt.Errorf("evidence: %v", err)
	}
	exp, err := c.expect(nil)
	if err != nil {
		return false, err
	}
	if exp.Now, err = parseAt(at); err != nil {
		return false, err
	}
	if exp.TLSKey = hex.EncodeToString(key); key == nil {
		if exp.TLSKey, err = savedKey(evFile); err != nil {
			return false, err
		}
	}
	if _, err := c.collateral(&exp, ev, filepath.Dir(evFile)); err != nil {
		return false, err
	}
	res := verify.VerifyReceipt(rec, request, ev, exp)
	show("receipt "+recFile+", evidence "+evFile, res)
	ok := res.OK()
	verdict(ok)
	return ok, nil
}
