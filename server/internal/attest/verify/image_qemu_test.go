package verify

// The no-OS image's Intel TDX paths, run under QEMU (make test-baremetal-tdx-x86).
// NOT A TDX MACHINE: x86/baremetal/tests/tdx_sim.asm, linked into a test image,
// stands in for the TDX module, the host and the firmware. This test is the
// other end of it: it keeps RTMR3 from the extends the image asks for, signs
// quotes with the test signer (tdx_test.go), and checks what the image serves
// with the verifier users run.

import (
	"bufio"
	"bytes"
	"context"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	pb "github.com/google/go-tdx-guest/proto/tdx"
	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/gpucc/gpucctest"
)

const ( // tdx_sim.asm's SF_*
	sfLogElsewhere = 1 << iota
	sfMailboxElsewhere
	sfLA57
	sfVEMemory
	sfCoresDeaf
	sfNoShare
	sfVEIO
	sfVEPrivate
	sfHigh
)

// qemuGuest is QEMU with an image in it.
type qemuGuest struct {
	t      *testing.T
	url    string
	client *http.Client
	key    string // TLSKeyDigest of an image with HTTPS (TIE_IMAGE_TLS), as our connections see it
	cert   *x509.Certificate
	token  string
	serial string
	exited chan struct{}
	ended  string // how QEMU ended, once exited is closed
}

// tdxHost is such a machine, and the TDX module's and the host's part.
type tdxHost struct {
	*qemuGuest
	f   *fakeTDX
	log []LogEvent
	com net.Conn

	mu     sync.Mutex
	rtmr3  []byte
	report []byte // the last TD report
	asked  int
	answer func(quote []byte) (status uint64, size uint32, data []byte, wait time.Duration)
}

func writeFile(t *testing.T, name string, b []byte) string {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(name), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(name, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return name
}

// boot starts QEMU with a disk made of image, cfg as LLM.CFG, the files of
// dir/LICENSES and dir/ROOT, and the model "weights" (or dir/weights). With
// TIE_ARCH=arm64 it is an ARM machine, whose memory is the file dir/ram.
func boot(t *testing.T, dir, image, cfg string, smp int, args ...string) *qemuGuest {
	t.Helper()
	m := &qemuGuest{t: t, serial: filepath.Join(dir, "serial"), exited: make(chan struct{})}
	disk := filepath.Join(dir, "disk.img")
	weights, err := os.ReadFile(filepath.Join(dir, "weights"))
	if err != nil {
		weights = []byte("weights")
	}
	mk := exec.Command("sh", os.Getenv("TIE_MKIMAGE"), disk, image, writeFile(t, filepath.Join(dir, "llm.cfg"), []byte(cfg)), writeFile(t, filepath.Join(dir, "m"), weights), "MODEL.BIN")
	arm, boot := os.Getenv("TIE_ARCH") == "arm64", "BOOTX64.EFI"
	if arm {
		boot = "BOOTAA64.EFI"
		// the machine's memory, all of it: a page that a full disk has no room for later ends QEMU with a signal, without a word
		if out, err := exec.Command("fallocate", "-l", "1G", filepath.Join(dir, "ram")).CombinedOutput(); err != nil {
			t.Fatalf("no room for the machine's memory: %v\n%s", err, out)
		}
	}
	mk.Env = append(os.Environ(), "BOOT_NAME="+boot, "LICENSES_DIR="+filepath.Join(dir, "LICENSES"))
	if strings.Contains(cfg, "model_crc=") {
		mk.Env = append(mk.Env, "MODEL_CRC="+writeFile(t, filepath.Join(dir, "m.crc"), weightsCRC()))
	}
	if out, err := mk.CombinedOutput(); err != nil {
		t.Fatalf("mkimage: %v\n%s", err, out)
	}
	root, _ := filepath.Glob(filepath.Join(dir, "ROOT", "*"))
	for _, f := range root {
		if out, err := exec.Command("mcopy", "-i", disk+"@@1M", f, "::/").CombinedOutput(); err != nil {
			t.Fatalf("mcopy: %v\n%s", err, out)
		}
	}
	fw := os.Getenv("TIE_FW")
	nic := "virtio-net-pci,netdev=n0"
	machine := []string{"-M", "virt,gic-version=3,memory-backend=ram", "-object", "memory-backend-file,id=ram,size=1G,share=on,mem-path=" + filepath.Join(dir, "ram"), "-bios", fw}
	if !arm {
		nic += ",disable-modern=on"
		vars := writeFile(t, filepath.Join(dir, "vars.fd"), must(os.ReadFile(strings.Replace(fw, "CODE", "VARS", 1))))
		machine = []string{"-M", "q35", "-drive", "if=pflash,format=raw,readonly=on,file=" + qemuFile(fw), "-drive", "if=pflash,format=raw,file=" + qemuFile(vars)}
	}
	free := must(net.Listen("tcp", "127.0.0.1:0"))
	port := free.Addr().(*net.TCPAddr).Port
	free.Close()
	at, listens := fmt.Sprintf("127.0.0.1:%d", port), "8080"
	if s := os.Getenv("TIE_FORWARD"); s != "" { // image_nitro_machine_test.go
		at = s
	}
	if strings.Contains(cfg, "port=8443\n") {
		listens = "8443"
	}
	m.url, m.client = "http://"+at, http.DefaultClient
	q := strings.Fields(os.Getenv("TIE_QEMU"))
	cmd := exec.Command(q[0], slices.Concat(q[1:], machine, []string{"-cpu", "max", "-smp", fmt.Sprint(smp), "-m", "1G",
		"-drive", "if=none,format=raw,id=d0,file=" + qemuFile(disk), "-device", "nvme,drive=d0,serial=bm0,bootindex=0",
		"-netdev", fmt.Sprintf("user,id=n0,hostfwd=tcp:%s-10.0.2.15:%s", at, listens), "-device", nic,
		"-serial", "file:" + m.serial, "-display", "none", "-monitor", "none", "-no-reboot"}, args)...)
	cmd.Args = append(cmd.Args, "-trace", "qemu_system_shutdown_request") // whether the guest switched itself off (reason=6) or restarted (7)
	words := must(os.Create(filepath.Join(dir, "qemu.err")))
	cmd.Stderr = words
	began := time.Now()
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	go func() {
		err := cmd.Wait()
		words.Close()
		var fs syscall.Statfs_t
		syscall.Statfs(dir, &fs)
		m.ended = fmt.Sprintf("QEMU ended after %.1f s: %v, error %v; %d MB of the disk free; its words: %s",
			time.Since(began).Seconds(), cmd.ProcessState, err, uint64(fs.Bavail)*uint64(fs.Bsize)>>20, must(os.ReadFile(words.Name())))
		close(m.exited)
	}()
	t.Cleanup(func() {
		select {
		case <-m.exited:
			cmd.Process.Kill()
		default: // (it runs until now: this is what ends it, not the machine, which prove.py takes a killed program for)
			cmd.Process.Kill()
			<-m.exited
			m.ended = strings.ReplaceAll(m.ended, "signal: killed", "ended by this test")
		}
		if t.Failed() {
			t.Logf("%s\nconsole:\n%s", m.ended, m.text())
		}
	})
	return m
}

func bootTDX(t *testing.T, f *fakeTDX, flags uint32, cfg string, smp int) *tdxHost {
	t.Helper()
	image := os.Getenv("TIE_TDX_IMAGE")
	dir := t.TempDir()
	h := &tdxHost{f: f, log: bootedOnTDX(must(os.ReadFile(image))), rtmr3: make([]byte, 48)}
	// what boots counts by its Authenticode digest
	digests := must(ImageDigestsFile(image))
	h.log[slices.IndexFunc(h.log, func(e LogEvent) bool { return e.Type == evEFIBootSvcsApp })].Digest = must(hex.DecodeString(digests[1]))
	log := ccel(h.log)
	late := uint32(len(log) - len(ccel(h.log[:len(h.log)-2]))) // written at ExitBootServices
	writeFile(t, filepath.Join(dir, "LICENSES", "SIM.LOG"), append(binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, flags), late), log...))
	writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), []byte(snpManifest()))
	sock := filepath.Join(gpucctest.SocketDir(t), "com2")
	l := must(net.Listen("unix", sock))
	defer l.Close()
	h.qemuGuest = boot(t, dir, image, cfg, smp, "-serial", "unix:"+sock)
	l.(*net.UnixListener).SetDeadline(time.Now().Add(30 * time.Second))
	h.com = must(l.Accept())
	t.Cleanup(func() { h.com.Close() })
	go h.serve()
	return h
}

// imageHTTPS is what tie verify --efi finds out of an image.
func imageHTTPS(file string) *bool {
	yes := HasHTTPS(must(os.ReadFile(file)))
	return &yes
}

// https: this image serves HTTPS. From here on every connection has to be with one key.
func (h *qemuGuest) https(t *testing.T) {
	t.Helper()
	if os.Getenv("TIE_IMAGE_TLS") == "" {
		return
	}
	h.url = strings.Replace(h.url, "http:", "https:", 1)
	addr := strings.TrimPrefix(h.url, "https://")
	c, err := tls.Dial("tcp", addr, &tls.Config{InsecureSkipVerify: true})
	if err != nil {
		t.Fatal(err)
	}
	h.cert = c.ConnectionState().PeerCertificates[0]
	h.key = hex.EncodeToString(attest.TLSKeyDigest(h.cert))
	c.Close()
	h.client = pinned(h.key)
}

// pinned is a client that takes a server with this key alone, whatever its certificate says.
func pinned(key string) *http.Client {
	return &http.Client{Transport: &http.Transport{DisableKeepAlives: true, TLSClientConfig: &tls.Config{InsecureSkipVerify: true,
		VerifyConnection: func(cs tls.ConnectionState) error {
			if k := hex.EncodeToString(attest.TLSKeyDigest(cs.PeerCertificates[0])); k != key {
				return fmt.Errorf("the key is %s, not %s", k, key)
			}
			return nil
		}}}}
}

// between: with HTTPS, the evidence is for a connection with the image's key, and not for
// one with somebody in between, who passes everything on.
func (h *qemuGuest) between(ctx context.Context, t *testing.T, exp Expect) {
	t.Helper()
	nonce := hex.EncodeToString(exp.Nonce)
	if h.key == "" {
		return
	}
	exp.TLSKey = h.key
	r := verifyBody(t, h.fetch(ctx, t, nonce, 200), exp)
	if !r.OK() {
		t.Fatalf("%q", failedChecks(r))
	}
	hasCheck(t, r, "ok", "measured TLS key is the one this connection was made with")

	image := must(url.Parse(h.url))
	pass := httputil.NewSingleHostReverseProxy(image)
	pass.Transport = h.client.Transport
	other := httptest.NewTLSServer(pass)
	defer other.Close()
	theirs := *h
	theirs.url, theirs.client = other.URL, other.Client()
	exp.TLSKey = hex.EncodeToString(attest.TLSKeyDigest(other.Certificate()))
	onlyFail(t, verifyBody(t, theirs.fetch(ctx, t, nonce, 200), exp), "measured TLS key is the one this connection was made with")

	plain := *h
	plain.url, plain.client = strings.Replace(h.url, "https:", "http:", 1), http.DefaultClient
	if _, body, err := plain.get(ctx, nonce); err == nil {
		t.Errorf("plain HTTP was answered: %.300s", body)
	}
}

func (h *qemuGuest) text() string {
	b, _ := os.ReadFile(h.serial)
	return strings.ReplaceAll(string(b), "\r", "")
}

// serve is the TDX module's registers and the host's quoting service.
func (h *tdxHost) serve() {
	r := bufio.NewReader(h.com)
	for {
		c, err := r.ReadByte()
		if err != nil {
			return
		}
		size := map[byte]int{0xFE: 48, 0xFF: 1024}[c]
		if size == 0 {
			continue // the firmware's console is on this port too
		}
		b := make([]byte, size)
		if _, err := io.ReadFull(r, b); err != nil {
			return
		}
		h.mu.Lock()
		if c == 0xFE {
			h.rtmr3 = extendRTMR(h.rtmr3, b)
			h.mu.Unlock()
			continue
		}
		h.report, h.asked = b, h.asked+1
		quote := must(h.sign().quote([64]byte(b[128:192])))
		answer := h.answer
		h.mu.Unlock()
		status, length, data, wait := uint64(0), uint32(len(quote)), quote, time.Second
		if answer != nil {
			status, length, data, wait = answer(quote)
		}
		if room := 0x8000 - 24; int(length) > len(data) { // what it names, or all there is room for
			data = append(slices.Clone(data), make([]byte, min(int(length), room)-len(data))...)
		}
		time.AfterFunc(wait, func() {
			out := binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint32(nil, length), status)
			h.com.Write(append(out, data...))
		})
	}
}

func (h *tdxHost) sign() *fakeTDX {
	f := *h.f
	rtmr3 := slices.Clone(h.rtmr3)
	f.mutate = func(td *pb.TDQuoteBody, _ *pb.EnclaveReport) {
		td.MrTd = must(hex.DecodeString(gcpMRTD))
		for i := range 3 {
			td.Rtmrs[i] = ReplayRTMR(h.log, uint32(i))
		}
		td.Rtmrs[3] = rtmr3
	}
	return &f
}

func (h *tdxHost) host(answer func([]byte) (uint64, uint32, []byte, time.Duration)) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.answer = answer
}

// says waits for a line on the console.
func (h *qemuGuest) says(want string) {
	h.t.Helper()
	for end := time.Now().Add(3 * time.Minute); time.Now().Before(end); time.Sleep(100 * time.Millisecond) {
		if strings.Contains(h.text(), want) {
			return
		}
		select {
		case <-h.exited:
			if !strings.Contains(h.text(), want) {
				h.t.Fatalf("stopped without saying %q: %s", want, h.ended)
			}
			return
		default:
		}
	}
	h.t.Fatalf("does not say %q", want)
}

func (h *qemuGuest) get(ctx context.Context, nonce string) (int, []byte, error) {
	req := must(http.NewRequestWithContext(ctx, "GET", h.url+"/v1/attestation?nonce="+nonce, nil))
	req.Header.Set("Authorization", "Bearer "+h.token)
	resp, err := h.client.Do(req)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if h.key != "" && h.client.Transport != nil && resp.StatusCode == 200 && !strings.Contains(string(b), `"name":"tls","path":"HTTPS key","sha256":"`+h.key) {
		h.t.Errorf("the key of the connection is not in the evidence: %.600s", b)
	}
	return resp.StatusCode, b, err
}

func (h *qemuGuest) fetch(ctx context.Context, t *testing.T, nonce string, status int) []byte {
	t.Helper()
	code, body, err := h.get(ctx, nonce)
	if err != nil || code != status {
		t.Fatalf("%d, %v: %.300s", code, err, body)
	}
	return body
}

// chat: one is answered, and soon.
func (h *qemuGuest) chat(t *testing.T) {
	t.Helper()
	start := time.Now()
	req := must(http.NewRequest("POST", h.url+"/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"hello"}]}`)))
	req.Header.Set("Authorization", "Bearer "+h.token)
	resp, err := h.client.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if d := time.Since(start); resp.StatusCode != 200 || !strings.Contains(string(body), "HELLO") || d > 5*time.Second {
		t.Errorf("chat: %d after %v: %.300s", resp.StatusCode, d, body)
	}
}

func verifyBody(t *testing.T, body []byte, exp Expect) *Result {
	t.Helper()
	var ev attest.Evidence
	if err := json.Unmarshal(body, &ev); err != nil {
		t.Fatalf("%v: %.300s", err, body)
	}
	return Verify(&ev, exp)
}

// inTurn: five requests for evidence, sent one after the other while the first is
// held up, are answered in that order.
func (h *qemuGuest) inTurn(ctx context.Context, t *testing.T, exp Expect) {
	t.Helper()
	var mu sync.Mutex
	var order []int
	var wg sync.WaitGroup
	// the image looks at its connections place by place: the first place is held,
	// and becomes free for one of the last to come
	first := must(net.Dial("tcp", h.url[strings.Index(h.url, "//")+2:]))
	defer first.Close()
	time.Sleep(300 * time.Millisecond)
	for i := range 5 {
		if i == 3 {
			first.Close()
			time.Sleep(300 * time.Millisecond)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			e := exp
			e.Nonce = bytes.Repeat([]byte{byte('a' + i)}, 32)
			code, body, err := h.get(ctx, hex.EncodeToString(e.Nonce))
			mu.Lock()
			order = append(order, i)
			mu.Unlock()
			if err != nil || code != 200 {
				t.Errorf("%d, %v: %.300s", code, err, body)
			} else if r := verifyBody(t, body, e); !r.OK() {
				t.Errorf("%q", failedChecks(r))
			}
		}()
		time.Sleep(300 * time.Millisecond)
	}
	for range 5 {
		h.chat(t)
	}
	wg.Wait()
	if !slices.IsSorted(order) {
		t.Errorf("answered in the order %v", order)
	}
}

func TestTDXImage(t *testing.T) {
	image := os.Getenv("TIE_TDX_IMAGE")
	if image == "" {
		t.Skip("make test-baremetal-tdx-x86 runs it")
	}
	const cfg = "mode=server\nmodel_path=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\n"
	f := newFakeTDX()
	exp := f.expect()
	exp.TLSKey, exp.RTMRs, exp.TDXMeasurements = "", nil, nil
	exp.ImageDigests, exp.ImageHTTPS, exp.ConfigSHA256 = must(ImageDigestsFile(image)), imageHTTPS(image), hexSHA(cfg)
	nonce := hex.EncodeToString(exp.Nonce)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()

	check := verifyBody
	fetch := func(t *testing.T, h *tdxHost, nonce string, status int) []byte {
		t.Helper()
		return h.fetch(ctx, t, nonce, status)
	}

	t.Run("evidence", func(t *testing.T) {
		h := bootTDX(t, f, 0, cfg, 4)
		h.says("http: listening on")
		h.https(t)
		for _, s := range []string{"sim: #VE of CPUID and HLT ok", "sim: device registers ok", "tdx: Intel TDX guest, 48 address bits, 4-level paging, attributes 0x0000000010000000", "cpu: 4 of 4 cores started",
			"tdx: firmware event log: "} {
			if !strings.Contains(h.text(), s) {
				t.Errorf("does not say %q", s)
			}
		}
		r := check(t, fetch(t, h, nonce, 200), exp)
		if !r.OK() {
			t.Fatalf("%q", failedChecks(r))
		}
		hasCheck(t, r, "ok", "boot image is the expected BOOTX64.EFI")
		h.between(ctx, t, exp)
		if r.ModelSHA256 != hexSHA("weights") {
			t.Errorf("model %s", r.ModelSHA256)
		}
		fetch(t, h, "abcd", 400)

		// chats go on while the host takes its time, and the others wait their turn
		h.host(func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, uint32(len(q)), q, 4 * time.Second })
		h.inTurn(ctx, t, exp)

		// somebody who gave up does not hold up the next one for good
		h.host(func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, uint32(len(q)), q, 3 * time.Second })
		short, stop := context.WithTimeout(ctx, time.Second)
		if _, _, err := h.get(short, nonce); err == nil {
			t.Error("answered at once")
		}
		stop()
		h.host(nil)
		for end := time.Now().Add(30 * time.Second); ; time.Sleep(500 * time.Millisecond) {
			code, body, err := h.get(ctx, nonce)
			if err == nil && code == 200 {
				if r := check(t, body, exp); !r.OK() {
					t.Errorf("%q", failedChecks(r))
				}
				break
			}
			if err != nil || code != 503 || time.Now().After(end) {
				t.Fatalf("%d, %v: %.300s", code, err, body)
			}
		}

		// a host that answers with something else
		old := must(h.sign().quote([64]byte{1}))
		for name, answer := range map[string]func([]byte) (uint64, uint32, []byte, time.Duration){
			"an error":               func(q []byte) (uint64, uint32, []byte, time.Duration) { return 1 << 63, 0, nil, 0 },
			"a quote for other data": func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, uint32(len(old)), old, 0 },
			"a length past the end":  func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, 0x7FF0, q[:4000], 0 },
			"the largest length":     func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, 0xFFFFFFFF, q[:4000], 0 },
			"a few bytes":            func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, 100, q[:100], 0 },
			"another version": func(q []byte) (uint64, uint32, []byte, time.Duration) {
				q = slices.Clone(q)
				q[0] = 5
				return 0, uint32(len(q)), q, 0
			},
		} {
			t.Run(name, func(t *testing.T) {
				h.host(answer)
				if body := fetch(t, h, nonce, 500); !strings.Contains(string(body), "the host gave no quote") {
					t.Errorf("%s", body)
				}
			})
		}
		t.Run("nothing for a minute", func(t *testing.T) {
			h.host(func(q []byte) (uint64, uint32, []byte, time.Duration) { return 0, uint32(len(q)), q, 100 * time.Second }) // (a busy host's TCG guest has slow clocks)
			start := time.Now()
			fetch(t, h, nonce, 500)
			if d := time.Since(start); d < 55*time.Second {
				t.Errorf("given up after %v", d)
			}
			fetch(t, h, nonce, 503) // the host still has the buffer
			time.Sleep(time.Until(start.Add(105 * time.Second)))
		})
		h.host(nil)
		if r := check(t, fetch(t, h, nonce, 200), exp); !r.OK() {
			t.Errorf("after that: %q", failedChecks(r))
		}
	})
	t.Run("a receipt", func(t *testing.T) {
		cfg, exp := cfg+receiptCfg(), exp
		exp.ConfigSHA256 = hexSHA(cfg)
		h := bootTDX(t, f, 0, cfg, 2)
		h.says("http: listening on")
		h.https(t)
		h.receipts(ctx, t, exp, "REPORT_DATA starts with the hash of the nonce and the receipt", func() int {
			h.mu.Lock()
			defer h.mu.Unlock()
			return h.asked
		})
	})
	t.Run("token in LLM.CFG", func(t *testing.T) {
		h := bootTDX(t, f, 0, cfg+"api_key=x\n", 1)
		h.says("error: api_key= in LLM.CFG")
	})
	t.Run("5-level paging", func(t *testing.T) {
		h := bootTDX(t, f, sfLA57, cfg, 3) // the boot core alone: the others wait in 4-level paging
		h.says("sim: 5-level paging")
		h.says("48 address bits, 5-level paging")
		h.says("cpu: other cores found in 5-level paging: 0\ncpu: 3 of 3 cores started")
		h.says("http: listening on")
		h.https(t)
		if r := check(t, fetch(t, h, nonce, 200), exp); !r.OK() {
			t.Errorf("%q", failedChecks(r))
		}
	})
	t.Run("a log outside the firmware's memory", func(t *testing.T) {
		h := bootTDX(t, f, sfLogElsewhere, cfg, 1)
		h.says("tdx: the CCEL table points outside the firmware's memory: not read")
		h.says("http: listening on")
		h.https(t)
		onlyFail(t, check(t, fetch(t, h, nonce, 200), exp), "event log parses")
	})
	t.Run("a mailbox outside the firmware's memory", func(t *testing.T) {
		h := bootTDX(t, f, sfMailboxElsewhere, cfg, 2)
		h.says("cpu: the wakeup mailbox lies outside the firmware's memory: not used")
		h.says("cpu: 1 of 2 cores started")
		h.says("http: listening on")
		h.https(t)
	})
	t.Run("cores that do not come", func(t *testing.T) {
		h := bootTDX(t, f, sfCoresDeaf, cfg, 3)
		h.says("cpu: 1 of 3 cores started")
		h.says("http: listening on")
		h.https(t)
	})
	t.Run("no shared memory", func(t *testing.T) {
		h := bootTDX(t, f, sfNoShare, cfg, 1)
		h.says("http: listening on")
		h.https(t)
		fetch(t, h, nonce, 500)
		if !strings.Contains(h.text(), "tdx: the host did not share the memory asked for") {
			t.Error("does not say why")
		}
	})
	t.Run("a memory map past 32 TiB", func(t *testing.T) {
		h := bootTDX(t, f, sfHigh, cfg, 1)
		h.says("*** fatal: the firmware's memory map goes past 32 TiB")
		h.says("[exit 71]")
		if strings.Contains(h.text(), "http: listening") {
			t.Error("went on")
		}
	})
	for flag, reason := range map[uint32]string{sfVEMemory: "vector 20 error 0000000000000030", sfVEIO: "vector 20 error 000000000000001e",
		sfVEPrivate: "sim: device registers ok\n\n*** exception: vector 20 error 0000000000000030"} {
		t.Run(fmt.Sprintf("#VE %d", flag), func(t *testing.T) {
			h := bootTDX(t, f, flag, cfg, 1)
			h.says(reason)
			h.says("[exit 70]")
			if strings.Contains(h.text(), "http: listening") {
				t.Error("went on")
			}
		})
	}
}

// qemuFile is a file's name behind "file=" in one of QEMU's options, where a comma would begin the next one.
func qemuFile(name string) string { return strings.ReplaceAll(name, ",", ",,") }
