//go:build tpmsim

package verify

// The no-OS image on a stand-in for Azure's Intel TDX, under QEMU (make
// test-baremetal-azure-x86). NOT A CONFIDENTIAL VM. The image is the one that is
// shipped. This test is its vTPM, behind QEMU's TPM device (the paravisor of
// azure_sim_test.go: the TCG reference TPM, whose HCL report is made anew when it
// is read), and the Azure host's metadata service, whose quotes the test signer
// signs. The other half, VMBus, is hv_test.py's (make test-hyperv-tdx-x86).

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
)

// emulator serves p as QEMU's external TPM (docs/specs/tpm.rst; the control
// commands of backends/tpm/tpm_ioctl.h) at a unix socket: a control channel, over
// which QEMU hands over the socket for the TPM's commands.
func emulator(t *testing.T, p transport.TPM, mu *sync.Mutex, sock string) {
	l := must(net.Listen("unix", sock))
	t.Cleanup(func() { l.Close() })
	go func() {
		c, err := l.Accept()
		if err != nil {
			return
		}
		defer c.Close()
		u := c.(*net.UnixConn)
		b, oob := make([]byte, 4096), make([]byte, 64)
		for {
			n, on, _, _, err := u.ReadMsgUnix(b, oob)
			if err != nil || n < 4 {
				return
			}
			answer := make([]byte, 4) // a result of 0
			switch cmd := binary.BigEndian.Uint32(b); cmd {
			case 1: // capabilities: all QEMU asks for of a TPM 2.0
				answer = binary.BigEndian.AppendUint32(answer, 0x3FFF)
			case 4: // established flag
				answer = append(answer, 0, 0, 0, 0)
			case 0x10: // the command channel
				m, err := syscall.ParseSocketControlMessage(oob[:on])
				if err != nil || len(m) != 1 {
					return
				}
				fds, err := syscall.ParseUnixRights(&m[0])
				if err != nil || len(fds) != 1 {
					return
				}
				go commands(os.NewFile(uintptr(fds[0]), "tpm"), p, mu)
			case 0x11: // buffer size: what is asked for, or the largest
				size := binary.BigEndian.Uint32(b[4:])
				if size == 0 {
					size = 4096
				}
				for _, v := range []uint32{size, 1024, 4096} {
					answer = binary.BigEndian.AppendUint32(answer, v)
				}
			}
			if _, err := u.Write(answer); err != nil {
				return
			}
		}
	}()
}

func commands(f *os.File, p transport.TPM, mu *sync.Mutex) {
	defer f.Close()
	for {
		b := make([]byte, 10)
		if _, err := io.ReadFull(f, b); err != nil {
			return
		}
		n := binary.BigEndian.Uint32(b[2:])
		if n < 10 || n > 4096 {
			return
		}
		b = append(b, make([]byte, n-10)...)
		if _, err := io.ReadFull(f, b[10:]); err != nil {
			return
		}
		mu.Lock()
		r, err := p.Send(b)
		mu.Unlock()
		if err != nil {
			return
		}
		if _, err := f.Write(r); err != nil {
			return
		}
	}
}

func TestAzureTDXImage(t *testing.T) {
	image := os.Getenv("TIE_CVM_IMAGE")
	if image == "" {
		t.Skip("make test-baremetal-azure-x86 runs it")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	p, _, exp := azureTDX(t)
	exp.TLSKey, exp.Platforms = "", []string{"azure-tdx"}
	exp.ImageDigests = must(ImageDigestsFile(image))
	nonce := hex.EncodeToString(exp.Nonce)

	// the host: the user data, and the quoting service
	var mu, tpm sync.Mutex
	asked, userData := 0, "TIE_TOKEN=secret\n"
	quoted := func(w http.ResponseWriter, quote []byte) {
		json.NewEncoder(w).Encode(map[string]string{"quote": base64.RawURLEncoding.EncodeToString(quote)})
	}
	host := quoted // what it does with a quote
	service := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Metadata") != "true" {
			http.Error(w, "no Metadata header", 400)
			return
		}
		switch r.Method + " " + r.URL.Path {
		case "GET /metadata/instance/compute/userData":
			io.WriteString(w, base64.StdEncoding.EncodeToString([]byte(userData)))
		case "POST /acc/tdquote":
			var q struct{ Report string }
			b, err := io.ReadAll(r.Body)
			if err != nil || json.Unmarshal(b, &q) != nil || r.Header.Get("Content-Type") != "application/json" {
				t.Errorf("quote request: %v, %q", err, b)
			}
			quote, err := p.quoted(must(base64.RawURLEncoding.DecodeString(q.Report)))
			if err != nil {
				t.Error(err)
			}
			mu.Lock()
			asked++
			h := host
			mu.Unlock()
			h(w, quote)
		default:
			http.NotFound(w, r)
		}
	}))
	service.Start()
	t.Cleanup(service.Close)
	does := func(h func(http.ResponseWriter, []byte)) {
		mu.Lock()
		defer mu.Unlock()
		host, asked = h, 0
	}

	start := func(t *testing.T, more string) (*qemuGuest, string) {
		dir := t.TempDir()
		sock := filepath.Join(dir, "tpm")
		emulator(t, p, &tpm, sock)
		writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), []byte(snpManifest()))
		cfg := "mode=server\nmodel=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\n" + more +
			fmt.Sprintf("metadata_addr=10.0.2.2:%d\n", service.Listener.Addr().(*net.TCPAddr).Port)
		m := boot(t, dir, image, cfg, 2, "-chardev", "socket,id=tpm,path="+sock, "-tpmdev", "emulator,id=tpm0,chardev=tpm", "-device", "tpm-crb,tpmdev=tpm0")
		m.token = "secret"
		m.says("http: listening on")
		m.https(t)
		return m, cfg
	}

	h, cfg := start(t, "metadata=azure\n"+receiptCfg())
	exp.ConfigSHA256 = hexSHA(cfg)
	body := h.fetch(ctx, t, nonce, 200)
	var ev attest.Evidence
	if err := json.Unmarshal(body, &ev); err != nil {
		t.Fatal(err)
	}
	// QEMU's firmware loads other drivers than Azure's: refused until they're pinned
	onlyFail(t, verifyBody(t, body, exp), "--pcr 2="+ev.PCRs["2"])
	exp.PCRs = map[int]string{2: ev.PCRs["2"]}
	r := verifyBody(t, body, exp)
	if !r.OK() {
		t.Fatalf("%q", failedChecks(r))
	}
	for _, line := range []string{"platform azure-tdx is an accepted one", "REPORT_DATA covers the runtime data", "HCLAkPub is the key that signed the quote", "platform report is fresh",
		"event log replays to the quoted PCR 15", "boot image is the expected BOOTX64.EFI", "measured LLM.CFG is the expected one"} {
		hasCheck(t, r, "ok", line)
	}
	if r.ModelSHA256 != hexSHA("weights") {
		t.Errorf("model %s", r.ModelSHA256)
	}
	h.between(ctx, t, exp)
	h.fetch(ctx, t, "abcd", 400)
	if h.key != "" { // TIE_ATTEST_OPEN opens the evidence, and nothing but the evidence
		ask := func(h *qemuGuest, method, path, auth string) (int, http.Header, []byte) {
			t.Helper()
			var body io.Reader
			if method == "POST" {
				body = strings.NewReader(`{"messages":[{"role":"user","content":"hello"}]}`)
			}
			req := must(http.NewRequestWithContext(ctx, method, h.url+path, body))
			if auth != "" {
				req.Header.Set("Authorization", auth)
			}
			resp, err := h.client.Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			b, _ := io.ReadAll(resp.Body)
			return resp.StatusCode, resp.Header, b
		}
		evidence := "/v1/attestation?nonce=" + nonce
		closed := func(t *testing.T, h *qemuGuest, auths ...string) {
			t.Helper()
			for _, auth := range auths {
				for _, r := range []string{"POST /v1/chat/completions", "POST /v1/completions", "GET /v1/models", "GET /v1/internal/boot", "GET /v1/internal/power",
					"POST /v1/internal/poweroff", "GET /v1/attestationx", "GET /v1/attestation/", "POST " + evidence} {
					method, path, _ := strings.Cut(r, " ")
					if code, _, b := ask(h, method, path, auth); code != 401 {
						t.Errorf("%s with %q: %d %.200s", r, auth, code, b)
					}
				}
			}
		}
		t.Run("evidence without a token, closed", func(t *testing.T) {
			closed(t, h, "", "Bearer x")
			if code, _, b := ask(h, "GET", evidence, ""); code != 401 {
				t.Errorf("%d %.200s", code, b)
			}
		})
		for _, token := range []string{"TIE_TOKEN=secret\n", ""} {
			t.Run("evidence without a token, open, "+token, func(t *testing.T) {
				userData = token + "TIE_ATTEST_OPEN=1\n"
				defer func() { userData = "TIE_TOKEN=secret\n" }()
				h, cfg := start(t, "metadata=azure\n"+receiptCfg())
				e := exp
				e.ConfigSHA256, e.TLSKey = hexSHA(cfg), h.key
				closed(t, h, "", "Bearer x", "Bearer ")
				for _, auth := range []string{"Bearer x", "Bearer "} {
					if code, _, b := ask(h, "GET", evidence, auth); code != 401 {
						t.Errorf("a wrong token: %d %.200s", code, b)
					}
				}
				good := 0
				for {
					code, head, b := ask(h, "GET", evidence, "")
					if code == 429 && head.Get("Retry-After") == "10" && strings.Contains(string(b), `"code":"rate_limited"`) {
						break
					} else if code != 200 {
						t.Fatalf("%d %.200s", code, b)
					}
					if r := verifyBody(t, b, e); !r.OK() {
						t.Errorf("%q", failedChecks(r))
					}
					if good++; good > 12 {
						t.Fatal("no limit")
					}
				}
				if good < 5 {
					t.Errorf("only %d at once", good)
				}
				if token != "" { // the token isn't counted
					h.fetch(ctx, t, nonce, 200)
					h.chat(t)
				}
				time.Sleep(11 * time.Second)
				if code, _, b := ask(h, "GET", evidence, ""); code != 200 {
					t.Errorf("ten seconds later: %d %.200s", code, b)
				}
			})
		}
	}

	t.Run("a receipt", func(t *testing.T) {
		h.receipts(ctx, t, exp, "quote covers the hash of the nonce and the receipt", func() int {
			mu.Lock()
			defer mu.Unlock()
			return asked
		})
	})
	t.Run("in turn", func(t *testing.T) {
		does(func(w http.ResponseWriter, q []byte) { time.Sleep(3 * time.Second); quoted(w, q) })
		h.inTurn(ctx, t, exp)
	})
	stale := func(n int) {
		tpm.Lock()
		p.stale = n
		tpm.Unlock()
	}
	t.Run("a report from before, for a while", func(t *testing.T) {
		does(quoted)
		stale(4)
		if r := verifyBody(t, h.fetch(ctx, t, strings.Repeat("ab", 32), 200), func() Expect { e := exp; e.Nonce = bytes.Repeat([]byte{0xAB}, 32); return e }()); !r.OK() {
			t.Errorf("%q", failedChecks(r))
		}
	})
	t.Run("a report from before, for good", func(t *testing.T) {
		stale(100)
		onlyFail(t, verifyBody(t, h.fetch(ctx, t, nonce, 200), exp), "platform report is fresh")
		stale(0)
	})
	t.Run("chunked, padded, spaced", func(t *testing.T) {
		does(func(w http.ResponseWriter, q []byte) {
			b := []byte(`{ "quoteSize": 1, "quote" : "` + base64.URLEncoding.EncodeToString(q) + `" }`)
			w.Write(b[:3000])
			w.(http.Flusher).Flush()
			time.Sleep(200 * time.Millisecond)
			w.Write(b[3000:])
		})
		if r := verifyBody(t, h.fetch(ctx, t, nonce, 200), exp); !r.OK() {
			t.Errorf("%q", failedChecks(r))
		}
	})
	t.Run("too many requests, once", func(t *testing.T) {
		does(func(w http.ResponseWriter, q []byte) {
			mu.Lock()
			n := asked
			mu.Unlock()
			if n == 1 {
				http.Error(w, "slow down", 429)
				return
			}
			quoted(w, q)
		})
		if r := verifyBody(t, h.fetch(ctx, t, nonce, 200), exp); !r.OK() {
			t.Errorf("%q", failedChecks(r))
		}
	})
	other := must(p.quoted(append([]byte{0x81}, make([]byte, 1023)...)))
	for name, c := range map[string]struct {
		host func(http.ResponseWriter, []byte)
		says string
	}{
		"an error":               {func(w http.ResponseWriter, _ []byte) { http.Error(w, "no", 500) }, "no quote from the Azure host (HTTP status 500)"},
		"a quote for other data": {func(w http.ResponseWriter, _ []byte) { quoted(w, other) }, ""},
		"a few bytes":            {func(w http.ResponseWriter, q []byte) { quoted(w, q[:100]) }, ""},
		"no quote":               {func(w http.ResponseWriter, _ []byte) { io.WriteString(w, `{"quote":""}`) }, "(an answer without a quote)"},
		"no field":               {func(w http.ResponseWriter, _ []byte) { io.WriteString(w, `{"error":"quote"}`) }, "(an answer without a quote)"},
		"no end":                 {func(w http.ResponseWriter, _ []byte) { io.WriteString(w, `{"quote":"BAAC`) }, "(an answer without a quote)"},
		"not base64":             {func(w http.ResponseWriter, _ []byte) { io.WriteString(w, `{"quote":"BA!C"}`) }, "(an answer without a quote)"},
		"too long":               {func(w http.ResponseWriter, _ []byte) { quoted(w, make([]byte, 0x8000)) }, "(an answer without a quote)"},
		"far too long":           {func(w http.ResponseWriter, _ []byte) { w.Write(make([]byte, 400000)) }, "(answer larger than 256 KiB)"},
		"nothing": {func(w http.ResponseWriter, _ []byte) {
			c, _, _ := w.(http.Hijacker).Hijack()
			c.Close()
		}, "(no HTTP answer)"},
	} {
		t.Run(name, func(t *testing.T) {
			does(c.host)
			if body := h.fetch(ctx, t, nonce, 500); !strings.Contains(string(body), "the host gave no quote") {
				t.Errorf("%s", body)
			}
			if !strings.Contains(h.text(), c.says) {
				t.Errorf("does not say %q", c.says)
			}
		})
	}
	t.Run("silence", func(t *testing.T) {
		done := make(chan struct{})
		does(func(w http.ResponseWriter, _ []byte) { <-done })
		defer close(done)
		start := time.Now()
		go func() { time.Sleep(2 * time.Second); h.chat(t) }()
		h.fetch(ctx, t, nonce, 500)
		if d := time.Since(start); d < 14*time.Second || d > 30*time.Second {
			t.Errorf("given up after %v", d)
		}
	})
	does(quoted)
	if r := verifyBody(t, h.fetch(ctx, t, nonce, 200), exp); !r.OK() {
		t.Errorf("after that: %q", failedChecks(r))
	}
}
