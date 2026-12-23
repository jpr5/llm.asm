// Command tie-attest checks a TIE server's attestation (docs/ATTESTATION.md)
// and the replay receipts an attesting server signs (docs/RECEIPTS.md).
// scripts/tie verify --attest and --receipt run it.
//
//	tie-attest verify --url URL [--token T] [--manifest BUILD.JSON] [--insecure-tls] [--save DIR] [expectations]
//	tie-attest offline --evidence FILE --nonce HEX [--tls-key HEX] [--at TIME] [expectations]
//	tie-attest receipt --receipt FILE --evidence DIR [--request FILE] [--at DATE] [expectations]
//	tie-attest gpu --report FILE [--nonce HEX] [--at TIME] [--json]
//
// receipt checks a signed receipt, or the whole answer that carried it,
// against evidence saved from the server start that made it (verify --save
// DIR, or the evidence file itself), offline.
//
// gpu checks a report signed by an NVIDIA GPU, on its own (gpu.go).
//
// Over https the server's measured TLS key must be the key of the
// connection the evidence came over. Expectations: --engine-sha256 H,
// --server-sha256 H, --snp-measurement H (repeatable), --pcr N=H
// (repeatable), --attest-platform P (repeatable; default: the confidential
// VMs, so not nitrotpm), --allow-no-platform, --fetch-certs; for Intel TDX,
// --tdx-measurement H and --rtmr N=H (repeatable) and --collateral FILE, and
// --fetch-certs fetches Intel's collateral, without which the TCB status is
// not checked (a warning says so; tdx.go); for the bare-metal
// image, --efi BOOTX64.EFI or --image-digest H (repeatable; PCR 4) and
// --config LLM.CFG (one without token=: the image refuses a token in its
// measured LLM.CFG and reads TIE_TOKEN from the user data). With --fetch-certs and --save, a VCEK fetched from AMD
// is saved with the evidence.
// Exit status 0 when every check passes, 1 when one fails, 2 on usage errors.
package main

import (
	"bytes"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
)

type list []string

func (l *list) String() string     { return strings.Join(*l, ",") }
func (l *list) Set(v string) error { *l = append(*l, v); return nil }

type common struct {
	manifest, engine, server string
	snp, pcrs, platforms     list
	efis, images             list
	config                   string
	noPlatform, fetch        bool
	jsonOut                  bool
	tdx                      tdxFlags
}

func (c *common) flags(fs *flag.FlagSet) {
	fs.StringVar(&c.manifest, "manifest", "", "expected build manifest (BUILD.JSON); default: the one the server serves")
	fs.StringVar(&c.engine, "engine-sha256", "", "expected sha256 of the engine binary")
	fs.StringVar(&c.server, "server-sha256", "", "expected sha256 of the server binary")
	fs.Var(&c.snp, "snp-measurement", "accepted SEV-SNP launch measurement, hex (repeatable); without it only the ones TIE has seen pass on Azure, elsewhere a warning")
	fs.Var(&c.pcrs, "pcr", "pinned PCR value N=HEX (repeatable; nitrotpm: SHA-384 values)")
	fs.Var(&c.platforms, "attest-platform", "accept this platform and no other: azure-sev-snp, sev-snp, azure-tdx, tdx or nitrotpm (repeatable; default: the confidential VMs, so not nitrotpm, which AWS vouches for)")
	fs.BoolVar(&c.noPlatform, "allow-no-platform", false, "accept evidence without a platform report (a TPM simulator; proves nothing about hardware)")
	fs.BoolVar(&c.fetch, "fetch-certs", false, "fetch a missing VCEK from AMD's key distribution service; Intel TDX: fetch Intel's collateral and check the TCB status and revocation")
	fs.BoolVar(&c.jsonOut, "json", false, "print the checks as JSON")
	fs.Var(&c.efis, "efi", "bare metal: the BOOTX64.EFI expected in PCR 4 (repeatable)")
	fs.Var(&c.images, "image-digest", "bare metal: accepted Authenticode sha256 of BOOTX64.EFI, hex (repeatable)")
	fs.StringVar(&c.config, "config", "", "bare metal: the expected LLM.CFG")
	c.tdx.flags(fs)
}

func (c *common) expect(nonce []byte) (verify.Expect, error) {
	e := verify.Expect{Nonce: nonce, EngineSHA256: c.engine, ServerSHA256: c.server, SNPMeasurements: c.snp, Platforms: c.platforms,
		AllowNoPlatform: c.noPlatform, FetchCerts: c.fetch, PCRs: map[int]string{}}
	if c.manifest != "" {
		b, err := os.ReadFile(c.manifest)
		if err != nil {
			return e, err
		}
		e.Manifest = b
	}
	for _, p := range c.platforms {
		if !slices.Contains(attest.Platforms, p) {
			return e, fmt.Errorf("--attest-platform %q: one of %s", p, strings.Join(attest.Platforms, ", "))
		}
	}
	e.ImageDigests = append(e.ImageDigests, c.images...)
	for _, f := range c.efis {
		d, err := verify.ImageDigestFile(f)
		if err != nil {
			return e, fmt.Errorf("--efi %s: %v", f, err)
		}
		e.ImageDigests = append(e.ImageDigests, d)
	}
	if c.config != "" {
		b, err := os.ReadFile(c.config)
		if err != nil {
			return e, err
		}
		if err := verify.CheckBareMetalConfig(b); err != nil {
			return e, fmt.Errorf("--config %s: %v", c.config, err)
		}
		s := sha256.Sum256(b)
		e.ConfigSHA256 = hex.EncodeToString(s[:])
	}
	for _, p := range c.pcrs {
		n, v, ok := strings.Cut(p, "=")
		i, err := strconv.Atoi(n)
		if !ok || err != nil {
			return e, fmt.Errorf("--pcr %q: want N=HEX", p)
		}
		e.PCRs[i] = v
	}
	return e, nil
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: tie-attest verify --url URL [options] | tie-attest offline --evidence FILE --nonce HEX [options] | "+
		"tie-attest receipt --receipt FILE --evidence DIR [options] | tie-attest gpu --report FILE [--nonce HEX]")
	os.Exit(2)
}

func main() {
	if len(os.Args) < 2 {
		usage()
	}
	var ok bool
	var err error
	switch os.Args[1] {
	case "verify":
		ok, err = cmdVerify(os.Args[2:])
	case "offline":
		ok, err = cmdOffline(os.Args[2:])
	case "receipt":
		ok, err = cmdReceipt(os.Args[2:])
	case "gpu":
		ok, err = cmdGPU(os.Args[2:])
	default:
		usage()
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "tie-attest:", err)
		os.Exit(2)
	}
	if !ok {
		os.Exit(1)
	}
}

var jsonOut bool

func show(title string, r *verify.Result) {
	if jsonOut {
		b, _ := json.Marshal(map[string]any{"section": title, "checks": r.Checks})
		fmt.Println(string(b))
		return
	}
	fmt.Println(title)
	for _, c := range r.Checks {
		fmt.Printf("  %-4s %s\n", c.Status, c.What)
	}
}

// client: one connection's worth of TLS state. peer is the key (TLSKeyDigest)
// of the server certificate of every TLS handshake, which must not change.
type client struct {
	http *http.Client
	peer []byte
	err  error
}

func newClient(insecure bool) *client {
	c := &client{}
	tc := &tls.Config{InsecureSkipVerify: insecure, VerifyConnection: func(cs tls.ConnectionState) error {
		k := attest.TLSKeyDigest(cs.PeerCertificates[0])
		if c.peer != nil && !bytes.Equal(c.peer, k) {
			c.err = fmt.Errorf("the server's TLS key changed between connections")
			return c.err
		}
		c.peer = k
		return nil
	}}
	c.http = &http.Client{Timeout: 10 * time.Minute, Transport: &http.Transport{TLSClientConfig: tc, ForceAttemptHTTP2: true}}
	return c
}

func (c *client) request(method, url, token string, body []byte) ([]byte, error) {
	req, err := http.NewRequest(method, url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	resp, err := c.http.Do(req)
	if err != nil {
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
		return nil, fmt.Errorf("%s %s: %s: %s", method, url, resp.Status, strings.TrimSpace(string(b)))
	}
	return b, nil
}

func cmdVerify(args []string) (bool, error) {
	fs := flag.NewFlagSet("verify", flag.ExitOnError)
	var c common
	c.flags(fs)
	url := fs.String("url", "", "server URL")
	token := fs.String("token", os.Getenv("TIE_TOKEN"), "bearer token (env TIE_TOKEN)")
	insecure := fs.Bool("insecure-tls", false, "https: accept a certificate no CA signed (self-signed); its key is still checked against the attestation, but the token is sent before that check")
	save := fs.String("save", "", "directory to write the evidence and nonce into")
	fs.Parse(args)
	jsonOut = c.jsonOut
	if *url == "" {
		return false, fmt.Errorf("--url is required")
	}
	base := strings.TrimRight(*url, "/")
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return false, err
	}
	cl := newClient(*insecure)
	raw, err := cl.request("GET", base+"/v1/attestation?nonce="+hex.EncodeToString(nonce), *token, nil)
	if err != nil {
		return false, err
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		return false, fmt.Errorf("evidence: %v", err)
	}
	if c.fetch && ev.Platform != nil && ev.Platform.VCEK == "" {
		// the bare-metal image serves no VCEK: fetched here from AMD, and
		// saved with the evidence so it can be checked offline
		if err := verify.FillVCEK(&ev); err != nil {
			fmt.Fprintln(os.Stderr, "tie-attest:", err)
		} else if b, err := json.Marshal(&ev); err == nil {
			raw = b
		}
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	if err := c.tdx.expect(&exp, &ev, "", c.fetch); err != nil {
		return false, err
	}
	https := strings.HasPrefix(strings.ToLower(base), "https://")
	if https {
		exp.TLSKey = hex.EncodeToString(cl.peer)
	}
	res := verify.Verify(&ev, exp)
	if !https {
		res.Checks = append(res.Checks, verify.Check{Status: "warn", What: "plain HTTP: nothing ties this connection to the attested server (use https to check its TLS key)"})
	}
	show("attestation "+base, res)
	if *save != "" {
		os.MkdirAll(*save, 0o755)
		os.WriteFile(filepath.Join(*save, "evidence.json"), raw, 0o644)
		os.WriteFile(filepath.Join(*save, "nonce.hex"), []byte(hex.EncodeToString(nonce)+"\n"), 0o644)
		if err := saveCollateral(*save, exp.TDXCollateral); err != nil {
			return false, err
		}
		if https {
			os.WriteFile(filepath.Join(*save, "tls-key.hex"), []byte(exp.TLSKey+"\n"), 0o644)
		}
	}
	ok := res.OK()
	verdict(ok)
	return ok, nil
}

func verdict(ok bool) {
	if jsonOut {
		return
	}
	if ok {
		fmt.Println("verified")
	} else {
		fmt.Println("NOT verified")
	}
}

func cmdOffline(args []string) (bool, error) {
	fs := flag.NewFlagSet("offline", flag.ExitOnError)
	var c common
	c.flags(fs)
	evFile := fs.String("evidence", "", "evidence JSON (GET /v1/attestation)")
	nonceHex := fs.String("nonce", "", "the nonce it was asked with, hex")
	at := fs.String("at", "", atHelp)
	tlsKey := fs.String("tls-key", "", "the TLS key (sha256 of the certificate's SubjectPublicKeyInfo, hex) the evidence was fetched over")
	fs.Parse(args)
	jsonOut = c.jsonOut
	nonce, err := hex.DecodeString(strings.TrimSpace(*nonceHex))
	if err != nil || *evFile == "" {
		return false, fmt.Errorf("--evidence and --nonce (hex) are required")
	}
	raw, err := os.ReadFile(*evFile)
	if err != nil {
		return false, err
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		return false, err
	}
	exp, err := c.expect(nonce)
	if err != nil {
		return false, err
	}
	if exp.Now, err = parseAt(*at); err != nil {
		return false, err
	}
	exp.TLSKey = strings.TrimSpace(*tlsKey)
	if err := c.tdx.expect(&exp, &ev, filepath.Dir(*evFile), c.fetch); err != nil {
		return false, err
	}
	res := verify.Verify(&ev, exp)
	show("attestation "+*evFile, res)
	ok := res.OK()
	verdict(ok)
	return ok, nil
}

const atHelp = "check the certificates as of this day (YYYY-MM-DD) or time (2026-12-22T21:00:00Z), when the evidence was saved, if one has expired since; default now"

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

func cmdReceipt(args []string) (bool, error) {
	fs := flag.NewFlagSet("receipt", flag.ExitOnError)
	var c common
	c.flags(fs)
	recFile := fs.String("receipt", "", "the receipt, or the whole answer that carried it")
	evFile := fs.String("evidence", "", "the directory verify --save wrote, or an evidence file, of the server start that made the receipt")
	reqFile := fs.String("request", "", "the request body as sent: checked against the receipt")
	at := fs.String("at", "", atHelp+", for nitrotpm the document's own time")
	fs.Parse(args)
	jsonOut = c.jsonOut
	if *recFile == "" || *evFile == "" {
		return false, fmt.Errorf("--receipt and --evidence are required")
	}
	rec, err := os.ReadFile(*recFile)
	if err != nil {
		return false, err
	}
	var request []byte
	if *reqFile != "" {
		if request, err = os.ReadFile(*reqFile); err != nil {
			return false, err
		}
	}
	if st, err := os.Stat(*evFile); err == nil && st.IsDir() {
		*evFile = filepath.Join(*evFile, "evidence.json")
	}
	raw, err := os.ReadFile(*evFile)
	if err != nil {
		return false, err
	}
	var ev attest.Evidence
	if err := json.Unmarshal(raw, &ev); err != nil {
		return false, fmt.Errorf("evidence: %v", err)
	}
	exp, err := c.expect(nil)
	if err != nil {
		return false, err
	}
	if exp.Now, err = parseAt(*at); err != nil {
		return false, err
	}
	if err := c.tdx.expect(&exp, &ev, filepath.Dir(*evFile), c.fetch); err != nil {
		return false, err
	}
	res := verify.VerifyReceipt(rec, request, &ev, exp)
	show("receipt "+*recFile+", evidence "+*evFile, res)
	ok := res.OK()
	verdict(ok)
	return ok, nil
}
