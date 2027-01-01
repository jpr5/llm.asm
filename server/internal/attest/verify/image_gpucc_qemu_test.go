//go:build tpmsim && ccimage

package verify

// The attestation of the no-OS image with a GPU in confidential mode
// (x86/baremetal/platform/google.asm), under QEMU (make test-gpu-gb20x-cc). NOT GOOGLE'S, AND
// NO GPU: the TPM behind QEMU's device is the TCG reference TPM with a key template and a
// certificate as Google's in it, the card is gpucctest's, and the test's own certificates stand
// where Google's and NVIDIA's do. The firmware is OVMF, and the test image writes Google's word
// on the memory's encryption into its log. The rest is what runs on a card.

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/tls"
	"crypto/x509"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/modelcrc"
)

// gpuccMachine is that image in QEMU.
type gpuccMachine struct {
	*gpucctest.Machine
	card     *gpucctest.ImageCard
	hostile  *changedTPM
	arrive   func() // puts Google's certificate into the TPM
	mu       *sync.Mutex
	manifest []byte
	cfg, efi string
}

// buildGPUCC builds the image, whose card's certificates lead to g's root.
func buildGPUCC(t *testing.T, g *fakeGoogle, dir string) {
	t.Helper()
	anchor := writeFile(t, filepath.Join(dir, "anchor.der"), pemBlocks(g.gpu.chain)[2].Raw)
	build := exec.Command("sh", "scripts/gpu/bm.sh", "nvidia-gb20x")
	build.Dir, build.Env = must(filepath.Abs("../../../..")), append(os.Environ(), "GB20X_SIM=1", "GB20X_CC_ANCHOR="+anchor)
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("%v\n%s", err, out[max(0, len(out)-3000):])
	}
}

// gpuccDisk is what is on its disk: files by their names there, and LLM.CFG with more at its end.
func gpuccDisk(t *testing.T, dir, more string) (files map[string]string, cfg string, manifest []byte, efi string) {
	t.Helper()
	top := must(filepath.Abs("../../../.."))
	bm := gpucctest.Built(top)
	model, efi := filepath.Join(top, "build/gguf/synth-g4-mix.gguf"), filepath.Join(bm, "BOOTX64.EFI")
	weights, gsp := must(os.ReadFile(model)), must(os.ReadFile(filepath.Join(bm, "GSP.DAT")))
	w := modelcrc.NewWriter(modelcrc.DefaultBlock)
	w.Write(weights)
	crc := w.Sidecar().Marshal()
	manifest = []byte(fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`, hexSHA(string(weights)), hexSHA(string(gsp))))
	cfg = fmt.Sprintf("mode=server\nmodel_path=MODEL.GGUF\nmodel_name=synth\nmodel_sha256=%s\nmodel_crc=%08x\nengine_version=1.2.3\nengine_commit=abc\n",
		hexSHA(string(weights)), binary.LittleEndian.Uint32(crc[28:])) + gpucctest.Port() + more
	return map[string]string{"EFI/BOOT/BOOTX64.EFI": efi, "GSP.DAT": filepath.Join(bm, "GSP.DAT"), "MODEL.GGUF": model,
		"MODEL.CRC": writeFile(t, filepath.Join(dir, "crc"), crc), "LICENSES/BUILD.JSON": writeFile(t, filepath.Join(dir, "BUILD.JSON"), manifest)}, cfg, manifest, efi
}

// bootGPUCC starts it, with a new card and a new TPM; change, when not nil, changes what Google's certificate says.
func bootGPUCC(t *testing.T, g *fakeGoogle, dir, more string, change func(*x509.Certificate, *attest.GoogleVM)) *gpuccMachine {
	t.Helper()
	// the card: the chip's certificate, then the one that signs, as SPDM has them
	certs := pemBlocks(g.gpu.chain)
	chain := append(append(make([]byte, 52), certs[1].Raw...), certs[0].Raw...)
	binary.LittleEndian.PutUint16(chain, uint16(len(chain)))
	card := &gpucctest.ImageCard{Release: gpucctest.ReleaseOf(t), Did: map[byte]int{}, S: &gpucctest.Session{Key: g.gpu.key, Chain: chain,
		Opaque: append([]byte{gpuFWID, 0, 48, 0}, g.gpu.firmware...)}}
	t.Cleanup(card.Free)

	// Google's TPM
	tpm := openSim(t)
	template := akTemplate()
	k, err := tpm2.CreatePrimary{PrimaryHandle: tpm2.TPMRHEndorsement, InPublic: tpm2.New2B(template)}.Execute(tpm)
	do(t, 0, err)
	key := must(tpm2.Pub(*must(k.OutPublic.Contents())))
	tpm2.FlushContext{FlushHandle: k.ObjectHandle}.Execute(tpm)
	cert := append(g.certify(key.(*ecdsa.PublicKey), change), make([]byte, 9)...)
	nvPut(t, tpm, attest.GoogleAKTemplateIndex, tpm2.Marshal(&template))
	lock(t, tpm) // as after three hard stops
	sock := filepath.Join(gpucctest.SocketDir(t), "tpm")
	mu := new(sync.Mutex)
	arrive := func() { // Google puts its certificate there when it likes
		mu.Lock()
		defer mu.Unlock()
		nvPut(t, tpm, attest.GoogleAKCertIndex, cert)
	}
	if !g.late {
		arrive()
	}
	hostile := &changedTPM{TPM: tpm}
	emulator(t, hostile, mu, sock)

	files, cfg, manifest, efi := gpuccDisk(t, dir, more)
	m := gpucctest.Start(t, dir, card, files, cfg,
		"-machine", "x-oem-id=GOOGLE", "-chardev", "socket,id=tpm,path="+sock, "-tpmdev", "emulator,id=tpm0,chardev=tpm", "-device", "tpm-tis,tpmdev=tpm0")
	t.Cleanup(m.Stop) // before the card's memory goes
	return &gpuccMachine{Machine: m, card: card, hostile: hostile, arrive: arrive, mu: mu, manifest: manifest, cfg: cfg, efi: efi}
}

func TestGPUCCImage(t *testing.T) {
	t.Setenv("TIE_TEST_GOOGLE_WORD", "1")
	dir := t.TempDir()
	g := newFakeGoogle(t)
	buildGPUCC(t, g, dir)
	certs := pemBlocks(g.gpu.chain)
	g.late = true
	m := bootGPUCC(t, g, dir, "metadata=off\nengine_args=--exact\ntcp_peer_conns=32\n", nil)
	g.late = false
	card, hostile, mu, manifest, cfg, efi := m.card, m.hostile, m.mu, m.manifest, m.cfg, m.efi
	ended := m.Until("http: listening on", 20*time.Minute)
	t.Cleanup(func() {
		if t.Failed() {
			s := m.Text()
			t.Logf("console:\n%s\nthe card: %s", s[max(0, len(s)-6000):], card.S.Refused)
		}
	})
	if ended {
		t.Fatal("it ended")
	}
	for _, s := range []string{"attest: PCR 15: config, manifest, model and GPU firmware", "attest: NV 0x01C10002 (Google's certificate for its key): rc 000000000000018b",
		"attest: the TPM had locked itself (hard stops, or wrong passwords): DictionaryAttackLockReset: rc 0000000000000000"} {
		if !strings.Contains(m.Text(), s) {
			t.Fatalf("no line %q", s)
		}
	}
	// with HTTPS every connection has to be with one key, and the evidence names it
	client, tlsKey := func(most time.Duration) *http.Client { return &http.Client{Timeout: most} }, ""
	if gpucctest.HTTPS() {
		c := must(tls.Dial("tcp", strings.TrimPrefix(m.URL, "https://"), &tls.Config{InsecureSkipVerify: true}))
		tlsKey = hex.EncodeToString(attest.TLSKeyDigest(c.ConnectionState().PeerCertificates[0]))
		c.Close()
		client = func(most time.Duration) *http.Client { c := pinned(tlsKey); c.Timeout = most; return c }
	}
	ask := func(method, path, body string, status int) []byte {
		t.Helper()
		c := client(15 * time.Minute)
		r, err := c.Do(must(http.NewRequest(method, m.URL+path, strings.NewReader(body))))
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b := must(io.ReadAll(r.Body))
		if r.StatusCode != status {
			t.Fatalf("%s: %d, not %d: %.300s", path, r.StatusCode, status, b)
		}
		return b
	}
	get := func(query string) *attest.Evidence {
		t.Helper()
		var ev attest.Evidence
		if err := json.Unmarshal(ask("GET", "/v1/attestation?"+query, "", 200), &ev); err != nil {
			t.Fatal(err)
		}
		if ev.Platform.Chain != "" {
			t.Error("the image has Google's certificates")
		}
		must(0, FillGoogleCA(&ev, g.fetch))
		return &ev
	}

	// Google's certificate isn't there at the start: no evidence yet, and the image says so; it comes, and there is some
	if b := ask("GET", "/v1/attestation?nonce="+strings.Repeat("ab", 32), "", 503); !bytes.Contains(b, []byte("ask again")) {
		t.Errorf("before the certificate: %s", b)
	}
	m.arrive()

	exp := g.expect()
	exp.Manifest, exp.ImageDigests, exp.ConfigSHA256, exp.MachineID = manifest, must(ImageDigestsFile(efi)), hexSHA(cfg), "12/us-test1-a/34"
	exp.TLSKey = tlsKey
	nonce := hex.EncodeToString(exp.Nonce)
	ev := get("nonce=" + nonce)
	r := Verify(ev, exp)
	wantNone(t, r)
	events := "events: config, manifest, model, firmware, gpu"
	if tlsKey != "" {
		events = "events: config, manifest, model, firmware, tls, gpu"
		between := exp // somebody in between has a key of his own
		between.TLSKey = strings.Repeat("ee", 32)
		onlyFail(t, Verify(ev, between), "measured TLS key is the one this connection was made with")
		if r, err := http.Get(strings.Replace(m.URL, "https:", "http:", 1) + "/v1/models"); err == nil {
			r.Body.Close()
			t.Errorf("plain HTTP was answered: %s", r.Status)
		}
	}
	for _, l := range []string{"Google's firmware says AMD SEV", events, "events replay to the quoted PCR 15", "event log replays to the quoted PCR 4",
		"boot image is the expected BOOTX64.EFI", "measured LLM.CFG is the expected one", "measured model", "measured GPU firmware", "GPU report made for this nonce",
		"it signed the key exchange that is measured in the VM's PCR 15", "it names 12/us-test1-a/34"} {
		if !hasLine(r, "ok", l) {
			t.Errorf("no line %q in %q", l, r.Checks)
		}
	}
	// the chain has NVIDIA's two for this chip, as the report of a real one
	if c := pemBlocks(ev.GPU.Chain); len(c) != 4 || !bytes.Equal(c[0].Raw, certs[0].Raw) || !bytes.Equal(c[1].Raw, certs[1].Raw) ||
		string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c[2].Raw}))+string(pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c[3].Raw})) != nvidiaGB202 {
		t.Errorf("%d certificates: %s", len(c), ev.GPU.Chain)
	}
	// each request has the card and the TPM sign anew
	other := exp
	other.Nonce = bytes.Repeat([]byte{7}, 64)
	second := get("nonce=" + hex.EncodeToString(other.Nonce))
	wantNone(t, Verify(second, other))
	second.GPU, second.Nonce = ev.GPU, hex.EncodeToString(other.Nonce)
	onlyFail(t, Verify(second, other), "GPU report made for this nonce and these measurements")
	for query, status := range map[string]int{"": 400, "nonce=abcd": 400, "nonce=" + nonce + "&receipt=" + strings.Repeat("ab", 32): 404} {
		ask("GET", "/v1/attestation?"+query, "", status)
	}

	// an answer, with its receipt, and the evidence for that one
	const request = `{"model":"synth","messages":[{"role":"user","content":"one two"}],"max_tokens":2,"receipt":true}`
	answer := ask("POST", "/v1/chat/completions", request, 200)
	of := "&receipt=" + hexSHA(string(must(attest.ReceiptBytes(answer))))
	bound := get("nonce=" + nonce + of)
	r = VerifyReceipt(answer, []byte(request), bound, exp)
	wantNone(t, r)
	if !hasLine(r, "ok", "GPU report made for this nonce and receipt, and these measurements") {
		t.Errorf("%q", r.Checks)
	}
	mustFail(t, VerifyReceipt(answer, []byte(request), ev, exp), "made for a nonce alone")
	wantNone(t, Verify(get("nonce="+nonce), exp)) // nothing of the receipt stays
	ask("POST", "/v1/chat/completions", request, 200)

	// more people than it can hold: one is answered, 16 wait, and the others are told so. One goes away while it
	// waits, somebody asks for evidence, and the copy channel gets new keys in between (after 8 MB here)
	long := `{"model":"synth","messages":[{"role":"user","content":"` + strings.Repeat("one two three ", 10) + `"}],"max_tokens":8,"stream":%v}`
	keys, rounds := card.Did['N'], 0
	for ; rounds < 12 && card.Did['N'] < keys+2; rounds++ {
		var all sync.WaitGroup
		var good, full, other atomic.Int32
		for i := range 24 {
			all.Add(1)
			go func() {
				defer all.Done()
				c := client(15 * time.Minute)
				if i == 5 {
					c.Timeout = 2 * time.Second
				}
				send := func() (*http.Response, error) {
					return c.Post(m.URL+"/v1/chat/completions", "application/json", strings.NewReader(fmt.Sprintf(long, i%2 == 1)))
				}
				r, err := send()
				for n := 1; n <= 5 && i != 5 && (errors.Is(err, syscall.ECONNRESET) || errors.Is(err, io.EOF)); n++ {
					// QEMU's: the image drops a SYN that it has no room for, and QEMU then resets or closes the client's side. Once more
					t.Logf("client %d: reset, and once more", i)
					time.Sleep(time.Duration(n) * 200 * time.Millisecond)
					r, err = send()
				}
				if err != nil {
					if i != 5 {
						t.Errorf("client %d: %v", i, err)
					}
					return
				}
				defer r.Body.Close()
				b, err := io.ReadAll(r.Body)
				switch text := string(b); {
				case r.StatusCode == 200 && err == nil && (i%2 == 1 && strings.HasSuffix(text, "data: [DONE]\n\n") && !strings.Contains(text, `"error"`) || i%2 == 0 && strings.Contains(text, `"finish_reason"`)):
					good.Add(1)
				case r.StatusCode == 503 && strings.Contains(text, "queue_full") && r.Header.Get("Retry-After") != "":
					full.Add(1)
				case i != 5:
					other.Add(1)
					t.Errorf("client %d: %s, %v: %.300s", i, r.Status, err, text)
				}
			}()
		}
		all.Add(1)
		go func() {
			defer all.Done()
			if r, err := client(5 * time.Minute).Get(m.URL + "/v1/attestation?nonce=" + nonce); err != nil || r.StatusCode != 200 {
				t.Errorf("evidence while others wait: %v %v", r, err)
			} else {
				r.Body.Close()
			}
		}()
		all.Wait()
		t.Logf("24 clients at once: %d answered, %d told to come back; new keys %d times so far", good.Load(), full.Load(), card.Did['N'])
		if good.Load() < 16 || good.Load()+full.Load() < 23 {
			t.Fatalf("%d answered, %d told to come back, %d neither", good.Load(), full.Load(), other.Load())
		}
	}
	if card.Did['N'] < keys+2 {
		t.Errorf("no new keys while it answered: %d, then %d", keys, card.Did['N'])
	}
	wantNone(t, Verify(get("nonce="+nonce), exp))
	ask("POST", "/v1/chat/completions", request, 200)

	// a TPM whose lengths are wrong, the host's, in the answers that evidence takes: an error, or
	// evidence for tie verify to judge (it may be right: not every byte of an answer goes into it). The server goes on
	for _, command := range []tpm2.TPMCC{tpm2.TPMCCPCRRead, tpm2.TPMCCQuote} {
		for name, change := range map[string]func(r []byte) []byte{
			"a length of 65535":           func(r []byte) []byte { return put16(r, 14, 0xFFFF) },
			"a length of 65535, later on": func(r []byte) []byte { return put16(r, 18, 0xFFFF) },
			"parameters of 4 GB":          func(r []byte) []byte { return put16(put16(r, 10, 0xFFFF), 12, 0xFFFF) },
			"nothing after the code":      func(r []byte) []byte { return put16(r[:10:10], 4, 10) },
			"one byte after the code":     func(r []byte) []byte { return put16(append(r[:10:10], 0xFF), 4, 11) },
			"cut in the middle":           func(r []byte) []byte { n := max(10, len(r)/2); return put16(r[:n:n], 4, uint16(n)) },
			"all ones":                    func(r []byte) []byte { return append(r[:10:10], bytes.Repeat([]byte{0xFF}, len(r)-10)...) },
		} {
			mu.Lock()
			hostile.command, hostile.change, hostile.did = command, change, 0
			mu.Unlock()
			r, err := client(5 * time.Minute).Get(m.URL + "/v1/attestation?nonce=" + nonce)
			if err != nil {
				t.Fatalf("%v, %s: %v", command, name, err)
			}
			io.Copy(io.Discard, r.Body)
			r.Body.Close()
			if r.StatusCode != 200 && r.StatusCode != 500 {
				t.Errorf("%v, %s: %s", command, name, r.Status)
			}
			mu.Lock()
			if hostile.did == 0 {
				t.Errorf("%v, %s: never asked", command, name)
			}
			t.Logf("%v, %s: %s", command, name, r.Status)
			mu.Unlock()
		}
		ask("POST", "/v1/chat/completions", request, 200)
	}
	mu.Lock()
	hostile.change = nil
	mu.Unlock()
	wantNone(t, Verify(get("nonce="+nonce), exp)) // and an honest one gives evidence again

	// a card that no longer answers: an error, no evidence after it either (the counts on both sides may
	// differ by then), and the server goes on
	card.S.Refused = "the test says so"
	ask("GET", "/v1/attestation?nonce="+nonce, "", 500)
	ask("POST", "/v1/chat/completions", request, 200)
	card.S.Refused = ""
	ask("GET", "/v1/attestation?nonce="+nonce, "", 500)
}

// TestGPUCCMachine is the machine that cmd/tie's TestStartGPUCCImage starts, as TestNitroMachine is for AWS: files in
// TIE_GPUCC_MACHINE say what to do. It has Google's metadata service too, and the certificate names the VM of TIE_GPUCC_VM,
// PROJECTNUMBER/ZONE/INSTANCEID. It starts again when there is again-N, with new keys on every side.
func TestGPUCCMachine(t *testing.T) {
	dir := os.Getenv("TIE_GPUCC_MACHINE")
	if dir == "" {
		t.Skip("TestStartGPUCCImage of cmd/tie runs it")
	}
	put := func(name string, b []byte) {
		writeFile(t, filepath.Join(dir, name+".new"), b)
		must(0, os.Rename(filepath.Join(dir, name+".new"), filepath.Join(dir, name)))
	}
	is := func(name string) bool { _, err := os.Stat(filepath.Join(dir, name)); return err == nil }
	meta := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Metadata-Flavor") != "Google" {
			http.Error(w, "no", http.StatusForbidden)
			return
		}
		w.Header().Set("Metadata-Flavor", "Google")
		switch r.URL.Path {
		case "/computeMetadata/v1/instance/attributes/user-data":
			b, _ := os.ReadFile(filepath.Join(dir, "user-data"))
			w.Write(b)
		case "/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip":
			io.WriteString(w, os.Getenv("TIE_PUBLIC"))
		default:
			http.NotFound(w, r)
		}
	}))
	defer meta.Close()
	g := newFakeGoogle(t)
	d := t.TempDir()
	buildGPUCC(t, g, d)
	more := fmt.Sprintf("metadata=gcp\nmetadata_addr=10.0.2.2:%d\n", meta.Listener.Addr().(*net.TCPAddr).Port)
	_, cfg, manifest, efi := gpuccDisk(t, d, more)
	pemOf := func(c *x509.Certificate) []byte {
		return pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: c.Raw})
	}
	put("google.pem", pemOf(g.root))
	put("google-mid.pem", pemOf(g.mid))
	put("nvidia.pem", pemOf(pemBlocks(g.gpu.chain)[2]))
	put("expect.json", must(must(NewImageExpect(efi, []byte(cfg), manifest)).JSON()))
	vm := strings.Split(os.Getenv("TIE_GPUCC_VM"), "/")
	for !is("user-data") {
		if is("stop") {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	for n := 1; !is("stop"); n++ {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			m := bootGPUCC(t, g, t.TempDir(), more, func(c *x509.Certificate, v *attest.GoogleVM) {
				c.NotAfter = c.NotAfter.AddDate(80, 0, 0)
				v.ProjectNumber, v.Zone, v.InstanceID = must(strconv.ParseInt(vm[0], 10, 64)), vm[1], must(strconv.ParseInt(vm[2], 10, 64))
			})
			put("url", []byte(m.URL))
			if m.Until("http: listening on", 20*time.Minute) {
				t.Errorf("it ended:\n%s", m.Text())
			}
			for !is("stop") && !is(fmt.Sprint("again-", n)) {
				time.Sleep(50 * time.Millisecond)
			}
			text := m.Text()
			os.Remove(filepath.Join(dir, "url"))
			put("console", []byte(text[max(0, len(text)-20000):]))
		})
	}
}

// changedTPM changes a TPM's good answers to one command.
type changedTPM struct {
	transport.TPM
	command tpm2.TPMCC
	change  func([]byte) []byte
	did     int
}

func (c *changedTPM) Send(b []byte) ([]byte, error) {
	r, err := c.TPM.Send(b)
	if err == nil && c.change != nil && len(r) > 10 && binary.BigEndian.Uint32(r[6:]) == 0 && tpm2.TPMCC(binary.BigEndian.Uint32(b[6:])) == c.command {
		r = c.change(bytes.Clone(r))
		c.did++
	}
	return r, err
}

func put16(b []byte, at int, v uint16) []byte {
	if at+2 <= len(b) {
		binary.BigEndian.PutUint16(b[at:], v)
	}
	return b
}
