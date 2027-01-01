//go:build tpmsim

package verify

// The no-OS images' attestation on AWS (x86/baremetal/platform/nitro.asm) under
// QEMU: a GPU's and the CPU's with the test engine, and the CPU's with its own engine
// and a GGUF file (make test-baremetal-nitro-x86). NOT AWS: the TPM
// behind QEMU's device is the TCG reference TPM, with what makes a NitroTPM of it from
// attest/nitrotest: a large NV index and AWS's command, whose documents a test root
// signs. The firmware is OVMF, and says it is AWS's in its ACPI tables.
//
// make test-baremetal-nitro-a64 runs the same with Graviton's image
// (aarch64/baremetal/platform/nitro.s). QEMU's ARM machine has a TPM for the firmware,
// but none with the registers of AWS's, so a test image looks for those in a page of its own
// memory, and this program answers there (mailbox).

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/google/go-tpm/tpm2"
	"github.com/google/go-tpm/tpm2/transport"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/nitrotest"
	"llm-asm/server/internal/gpucc/gpucctest"
	"llm-asm/server/internal/steer"
)

// nitroDevice sends what NitroTPM has beyond a TPM to nitrotest, the rest to sim.
type nitroDevice struct {
	sim  transport.TPM
	fake *nitrotest.TPM
	pcr  func(cmd []byte) []byte          // an answer in place of the TPM's to what the GPU image asks about PCR 15, or nil
	own  func(cmd []byte) ([]byte, error) // the index's commands to sim too: its answer if it refuses, else nil (image_lockout_qemu_test.go)
}

func (d nitroDevice) Send(cmd []byte) ([]byte, error) {
	to := d.sim
	if d.pcr != nil && (bytes.HasPrefix(cmd[6:], []byte{0, 0, 1, 0x3C, 0, 0, 0, 15}) || // PCR_Event
		bytes.HasSuffix(cmd, []byte{0, 0, 1, 0x7E, 0, 0, 0, 1, 0, 0xC, 3, 0, 0x80, 0})) { // PCR_Read, SHA-384
		if r := d.pcr(cmd); r != nil {
			return r, nil
		}
	}
	switch cc := tpm2.TPMCC(binary.BigEndian.Uint32(cmd[6:])); cc {
	case 0x20000001, tpm2.TPMCCNVDefineSpace, tpm2.TPMCCNVUndefineSpace:
		to = d.fake.RM()
	case tpm2.TPMCCNVRead, tpm2.TPMCCNVWrite:
		if binary.BigEndian.Uint32(cmd[14:]) == 0x01000000 {
			to = d.fake.RM()
		}
	}
	if d.own != nil && to != d.sim {
		if r, err := d.own(cmd); r != nil || err != nil {
			return r, err
		}
	}
	return to.Send(cmd)
}

func TestNitroImage(t *testing.T) {
	gpu, cpu := os.Getenv("TIE_NITRO_IMAGE"), os.Getenv("TIE_NITRO_CPU_IMAGE")
	if gpu == "" && cpu == "" {
		t.Skip("make test-baremetal-nitro-x86 and -a64 run it")
	}
	if gpu != "" {
		t.Run("GPU", func(t *testing.T) { testNitroImage(t, gpu, true) })
	}
	if cpu != "" {
		t.Run("CPU", func(t *testing.T) { testNitroImage(t, cpu, false) })
	}
}

// bootNitro is boot on AWS, or on a machine of oem's, with dev as its TPM.
func bootNitro(t *testing.T, dir, image, cfg, oem string, dev nitroDevice, mu *sync.Mutex, args ...string) *qemuGuest {
	t.Helper()
	sock, arm, tpm := filepath.Join(gpucctest.SocketDir(t), "tpm"), os.Getenv("TIE_ARCH") == "arm64", "tpm-crb"
	if arm {
		tpm = "tpm-tis-device"
	}
	emulator(t, dev, mu, sock)
	m := boot(t, dir, image, cfg, 2, append(args, "-machine", "x-oem-id="+oem,
		"-chardev", "socket,id=tpm,path="+sock, "-tpmdev", "emulator,id=tpm0,chardev=tpm", "-device", tpm+",tpmdev=tpm0")...)
	if arm {
		stop := make(chan struct{})
		t.Cleanup(func() { close(stop) })
		go mailbox(m, filepath.Join(dir, "ram"), dev, mu, stop)
	}
	return m
}

// mailbox answers in the page that the ARM test image takes for a TPM's registers
// (tpm.s, BM_TPMSIM). The image says where it is.
func mailbox(m *qemuGuest, ram string, dev nitroDevice, mu *sync.Mutex, stop chan struct{}) {
	var page []byte
	for {
		select {
		case <-stop:
			if page != nil {
				syscall.Munmap(page)
			}
			return
		case <-time.After(time.Millisecond):
		}
		if page == nil {
			_, at, ok := strings.Cut(m.text(), "tpmsim: ")
			if !ok || len(at) < 16 {
				continue
			}
			addr, err := strconv.ParseInt(at[:16], 16, 64)
			f, err2 := os.OpenFile(ram, os.O_RDWR, 0)
			if err != nil || err2 != nil {
				return
			}
			page, err = syscall.Mmap(int(f.Fd()), addr-1<<30, 4096, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_SHARED)
			f.Close()
			if err != nil {
				return
			}
		}
		reg := func(n int) *uint32 { return (*uint32)(unsafe.Pointer(&page[n])) }
		if atomic.LoadUint32(reg(0x40)) == 1 { // cmdReady
			atomic.StoreUint32(reg(0x40), 0)
		}
		if atomic.LoadUint32(reg(0x4C)) == 1 { // start
			n := min(binary.BigEndian.Uint32(page[0x82:]), 0xF80)
			mu.Lock()
			r, err := dev.Send(bytes.Clone(page[0x80 : 0x80+max(n, 10)]))
			mu.Unlock()
			if err != nil {
				return
			}
			copy(page[0x80:], r)
			atomic.StoreUint32(reg(0x4C), 0)
		}
	}
}

func testNitroImage(t *testing.T, path string, gpu bool) {
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	image := must(os.ReadFile(path))
	signer := must(nitrotest.NewSigner(time.Now()))
	manifest := func(model, firmware string) []byte {
		if !gpu {
			return []byte(fmt.Sprintf(`{"model":{"sha256":"%s"}}`, hexSHA(model)))
		}
		return []byte(fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`, hexSHA(model), hexSHA(firmware)))
	}
	nonce := bytes.Repeat([]byte{0x5A}, 32)
	cfg := "mode=server\nmodel_path=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\nmetadata=off\napi_key=secret\n"
	type disk struct {
		image           []byte
		cfg             string
		model, firmware string
		ple             string
		oem             string
		build           []byte
		pcr             func([]byte) []byte
	}
	right := disk{image: image, cfg: cfg, model: "weights", firmware: "firmware", oem: "AMAZON", build: manifest("weights", "firmware")}
	if gpu { // clusters of 8 KiB, as on a real disk: the image reads the model after ExitBootServices
		t.Setenv("IMAGE_MIB", "600")
	}
	measured, events := "config, manifest, model and GPU firmware", "config, manifest, model, firmware"
	if !gpu {
		right.firmware, measured, events = "", "config, manifest and model", "config, manifest, model"
	}
	if os.Getenv("TIE_IMAGE_TLS") != "" {
		events += ", tls"
	}
	start := func(t *testing.T, d disk) (*qemuGuest, *nitrotest.TPM, *sync.Mutex) {
		t.Helper()
		dir := t.TempDir()
		dev := nitroDevice{sim: openSim(t), fake: &nitrotest.TPM{Signer: signer, Now: time.Now()}, pcr: d.pcr}
		dev.fake.Real = dev.sim
		mu := new(sync.Mutex)
		writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), d.build)
		writeFile(t, filepath.Join(dir, "weights"), []byte(d.model))
		if d.firmware != "" {
			writeFile(t, filepath.Join(dir, "ROOT", "GSP.DAT"), []byte(d.firmware))
		}
		if d.ple != "" {
			writeFile(t, filepath.Join(dir, "ROOT", "PLE.BIN"), []byte(d.ple))
		}
		m := bootNitro(t, dir, writeFile(t, filepath.Join(dir, "BOOT.EFI"), d.image), d.cfg, d.oem, dev, mu)
		m.token = "secret"
		m.says("http: listening on")
		m.https(t)
		return m, dev.fake, mu
	}
	expect := func(d disk) Expect {
		return Expect{Nonce: nonce, Platforms: []string{"nitrotpm"}, nitroRoots: signer.Roots(), Manifest: manifest("weights", "firmware"),
			ImageDigests: must(ImageDigestsFile(path)), ImageHTTPS: imageHTTPS(path), ConfigSHA256: hexSHA(d.cfg)}
	}

	t.Run("right", func(t *testing.T) {
		d := right
		d.cfg += receiptCfg()
		m, fake, mu := start(t, d)
		m.says("attest: PCR 15: " + measured)
		exp := expect(d)
		body := m.fetch(ctx, t, hex.EncodeToString(nonce), 200)
		r := verifyBody(t, body, exp)
		wantNone(t, r)
		for _, line := range []string{"it holds SHA-256(nonce)", "measurements start from zero", "events: " + events, "events replay to the signed PCR 15",
			"event log replays to the signed PCR 4", "boot image is the expected BOOT" + map[bool]string{true: "AA64", false: "X64"}[os.Getenv("TIE_ARCH") == "arm64"] + ".EFI (Authenticode sha384", "measured LLM.CFG is the expected one",
			"measured model"} {
			hasCheck(t, r, "ok", line)
		}
		if gpu {
			hasCheck(t, r, "ok", "measured GPU firmware")
			if !strings.Contains(m.text(), "model: read, compared and hashed in") {
				t.Error("the model was not read after ExitBootServices")
			}
		}
		m.between(ctx, t, exp)
		mu.Lock()
		left := len(fake.NV)
		mu.Unlock()
		if left != 0 {
			t.Errorf("%d NV indices left behind", left)
		}
		for name, c := range map[string]struct {
			change func(*Expect)
			fails  string
		}{
			"AWS's own root":   {func(e *Expect) { e.nitroRoots = nil }, "chained to AWS's Nitro root"},
			"not asked for":    {func(e *Expect) { e.Platforms = nil }, "nitrotpm is not accepted"},
			"another nonce":    {func(e *Expect) { e.Nonce = bytes.Repeat([]byte{1}, 32) }, "it holds SHA-256(nonce)"},
			"another PCR 7":    {func(e *Expect) { e.PCRs = map[int]string{7: strings.Repeat("ab", 48)} }, "PCR 7 equals"},
			"another LLM.CFG":  {func(e *Expect) { e.ConfigSHA256 = hexSHA("x") }, "LLM.CFG is the expected"},
			"another model":    {func(e *Expect) { e.ModelSHA256 = hexSHA("x") }, "model is the expected"},
			"another manifest": {func(e *Expect) { e.Manifest = append(manifest("weights", "firmware"), ' ') }, "measured build manifest"},
			"a GPU's manifest": {func(e *Expect) {
				e.Manifest = []byte(fmt.Sprintf(`{"model":{"sha256":"%s"},"gpu":{"firmware":{"sha256":"%s"}}}`, hexSHA("weights"), hexSHA("x")))
			}, "GPU firmware"},
		} {
			t.Run(name, func(t *testing.T) {
				e := expect(d)
				c.change(&e)
				mustFail(t, verifyBody(t, body, e), c.fails)
			})
		}
		// a log that leaves the boot file out does not fit the signed PCR
		var ev attest.Evidence
		if err := json.Unmarshal(body, &ev); err != nil {
			t.Fatal(err)
		}
		digest := must(hex.DecodeString(exp.ImageDigests[1]))
		ev.EventLog = bytes.Replace(ev.EventLog, digest, bytes.Repeat([]byte{7}, 48), 1)
		mustFail(t, Verify(&ev, exp), "event log replays to the signed PCR 4")

		// one event more or less than the PCR has
		if err := json.Unmarshal(body, &ev); err != nil {
			t.Fatal(err)
		}
		if gpu {
			ev.Events = ev.Events[:3]
		} else {
			ev.Events = append(ev.Events, attest.Event{Name: "firmware", SHA256: hexSHA("firmware")})
		}
		mustFail(t, Verify(&ev, exp), "events replay to the signed PCR 15")

		// nobody signs that a file was absent
		if err := json.Unmarshal(body, &ev); err != nil {
			t.Fatal(err)
		}
		last := len(ev.Events) - 1
		ev.Events[last].Absent = true
		mustFail(t, Verify(&ev, exp), "measured "+ev.Events[last].Name+" is said to be absent")
		// a manifest that was measured has to be there: without it the model and the GPU firmware are compared with nothing
		ev.Events[last].Absent, ev.Build = false, nil
		e := exp
		e.Manifest = nil
		mustFail(t, Verify(&ev, e), "build manifest present")
		if gpu {
			mustFail(t, Verify(&ev, e), "measured GPU firmware")
		}

		m.receipts(ctx, t, exp, "it holds the hash of the nonce and the receipt", func() int {
			mu.Lock()
			defer mu.Unlock()
			return len(fake.Vendor)
		})
		// what names a receipt, sent as a nonce: the image has another value signed
		var receipt [32]byte
		copy(receipt[:], bytes.Repeat([]byte{9}, 32))
		asked := attest.ReceiptBinding(nonce, receipt)
		if err := json.Unmarshal(m.fetch(ctx, t, hex.EncodeToString(asked), 200), &ev); err != nil {
			t.Fatal(err)
		}
		ev.Nonce, ev.Receipt = hex.EncodeToString(nonce), hex.EncodeToString(receipt[:])
		e = exp
		e.Receipt = receipt[:]
		onlyFail(t, Verify(&ev, e), "it holds the hash of the nonce and the receipt")
		m.fetch(ctx, t, "abcd", 400)

		mu.Lock()
		fake.Retry = 2 // the TPM is busy, twice
		mu.Unlock()
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), exp))
		mu.Lock()
		fake.Refuse = "InternalError"
		mu.Unlock()
		m.fetch(ctx, t, hex.EncodeToString(nonce), 500)
		m.says("attest: NitroTPM gave no document")
		mu.Lock()
		fake.Refuse = ""
		mu.Unlock()
		m.chat(t)
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), exp))
	})

	t.Run("without the token", func(t *testing.T) {
		d := right
		meta := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.Method + " " + r.URL.Path {
			case "PUT /latest/api/token":
				io.WriteString(w, "session")
			case "GET /latest/user-data":
				io.WriteString(w, "TIE_API_KEY=secret\nTIE_ATTEST_OPEN=1\n")
			case "GET /latest/meta-data/public-ipv4":
				if r.Header.Get("X-aws-ec2-metadata-token") != "session" {
					t.Error("asked for outside the session")
				}
				io.WriteString(w, "203.0.113.77")
			}
		}))
		defer meta.Close()
		d.cfg = strings.Replace(cfg, "metadata=off\napi_key=secret\n", fmt.Sprintf("metadata=aws\nmetadata_addr=10.0.2.2:%d\n",
			meta.Listener.Addr().(*net.TCPAddr).Port), 1)
		m, fake, mu := start(t, d)
		if m.cert != nil { // the certificate names both of its addresses
			for _, host := range []string{"localhost", "10.0.2.15", "203.0.113.77"} {
				if err := m.cert.VerifyHostname(host); err != nil {
					t.Error(err)
				}
			}
			if len(m.cert.IPAddresses) != 2 || m.cert.IsCA {
				t.Errorf("%v, CA %v", m.cert.IPAddresses, m.cert.IsCA)
			}
		}
		m.openEvidence(ctx, t, expect(d), func() int {
			mu.Lock()
			defer mu.Unlock()
			return len(fake.Vendor)
		})
	})
	t.Run("not with a token in the measured LLM.CFG", func(t *testing.T) { // which could be tried out against the evidence
		d := right
		d.cfg += "attest_open=1\n"
		m, _, _ := start(t, d)
		m.says("because api_key= is in LLM.CFG")
		resp := must(m.client.Get(m.url + "/v1/attestation?nonce=" + hex.EncodeToString(nonce)))
		resp.Body.Close()
		if resp.StatusCode != 401 || strings.Contains(m.text(), "needs no token") {
			t.Errorf("%d", resp.StatusCode)
		}
	})

	// each of these starts, serves and gives evidence, and one check fails
	changed := slices.Clone(image)
	i := bytes.Index(changed, []byte("attest: PCR 15"))
	changed[i] ^= 0x20
	for name, c := range map[string]struct {
		change func(*disk)
		fails  string
	}{
		"image":       {func(d *disk) { d.image = changed }, "boot image is the expected"},
		"model":       {func(d *disk) { d.model = "Weights" }, "is the manifest's model"},
		"firmware":    {func(d *disk) { d.firmware = "Firmware" }, "measured GPU firmware"},
		"no firmware": {func(d *disk) { d.firmware = "" }, "measured GPU firmware"},
	} {
		if !gpu && strings.HasSuffix(name, "firmware") {
			continue
		}
		t.Run("changed: "+name, func(t *testing.T) {
			d := right
			c.change(&d)
			m, _, _ := start(t, d)
			onlyFail(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), expect(d)), c.fails)
		})
	}
	t.Run("changed: LLM.CFG", func(t *testing.T) {
		d := right
		d.cfg += "model_name=other\n"
		m, _, _ := start(t, d)
		onlyFail(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), expect(right)), "LLM.CFG is the expected")
	})
	t.Run("a manifest that is no manifest", func(t *testing.T) { // the evidence would not fit the answer's memory
		d := right
		d.build = bytes.Repeat([]byte{'x'}, 3<<20)
		m, _, _ := start(t, d)
		m.says("attest: cannot use the build manifest")
		m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
		m.chat(t)
	})
	t.Run("no TPM", func(t *testing.T) { // an AMI registered without one
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), right.build)
		m := boot(t, dir, path, cfg, 2, "-machine", "x-oem-id=AMAZON")
		m.token = "secret"
		m.says("http: listening on")
		m.says("attest: no TCG2 protocol")
		m.https(t)
		m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
		m.chat(t)
	})
	t.Run("not on AWS", func(t *testing.T) {
		d := right
		d.oem = "OTHER"
		m, _, _ := start(t, d)
		m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
		m.chat(t)
	})
	if !gpu {
		return
	}
	// a volume that our own driver doesn't read: the firmware does, and the evidence is the same
	t.Run("read by the firmware", func(t *testing.T) {
		t.Setenv("IMAGE_MIB", "40")
		m, _, _ := start(t, right)
		m.says("attest: PCR 15: " + measured)
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), expect(right)))
		if strings.Contains(m.text(), "model: reading") {
			t.Error("the model was read after ExitBootServices")
		}
	})
	// a second file is the fifth event, by both ways
	for name, mib := range map[string]string{"second file": "600", "second file read by the firmware": "40"} {
		t.Run(name, func(t *testing.T) {
			t.Setenv("IMAGE_MIB", mib)
			d := right
			d.cfg += "ple_path=PLE.BIN\n"
			d.ple = "table"
			d.build = []byte(fmt.Sprintf(`{"model":{"sha256":"%s","ple":{"sha256":"%s"}},"gpu":{"firmware":{"file":"GSP.DAT","sha256":"%s"}}}`,
				hexSHA("weights"), hexSHA("table"), hexSHA("firmware")))
			m, _, _ := start(t, d)
			e := expect(d)
			e.Manifest = d.build
			body := m.fetch(ctx, t, hex.EncodeToString(nonce), 200)
			r := verifyBody(t, body, e)
			wantNone(t, r)
			hasCheck(t, r, "ok", "measured PLE table")
			var ev attest.Evidence
			if err := json.Unmarshal(body, &ev); err != nil {
				t.Fatal(err)
			}
			ev.Events = ev.Events[:4]
			mustFail(t, Verify(&ev, e), "events replay to the signed PCR 15")
		})
	}
	// a TPM that does something else with PCR 15: no evidence, and it serves all the same
	answer := func(rc uint32, body ...byte) []byte {
		return append(binary.BigEndian.AppendUint32(binary.BigEndian.AppendUint32([]byte{0x80, 1}, uint32(10+len(body))), rc), body...)
	}
	read := func(cmd []byte) bool { return cmd[9] == 0x7E }
	value := append([]byte{0, 0, 0, 1, 0, 0, 0, 1, 0, 0xC, 3, 0, 0x80, 0, 0, 0, 0, 1, 0, 48}, bytes.Repeat([]byte{0}, 48)...)
	for name, c := range map[string]struct {
		pcr  func(n int, cmd []byte) []byte // n: how many came before
		says string
	}{
		"the first event refused": {func(n int, cmd []byte) []byte {
			if !read(cmd) {
				return answer(0x101)
			}
			return nil
		}, "attest: PCR_Event (NitroTPM): rc"},
		"the third event refused": {func(n int, cmd []byte) []byte {
			if n == 3 {
				return answer(0x101)
			}
			return nil
		}, "attest: PCR_Event (NitroTPM): rc"},
		"an answer without a value": {func(n int, cmd []byte) []byte {
			if read(cmd) {
				return answer(0)
			}
			return nil
		}, "attest: PCR_Read (NitroTPM): rc"},
		"a value cut short": {func(n int, cmd []byte) []byte {
			if read(cmd) {
				return answer(0, value[:len(value)-1]...)
			}
			return nil
		}, "attest: PCR_Read (NitroTPM): rc"},
		"a value of another length": {func(n int, cmd []byte) []byte {
			if read(cmd) {
				v := bytes.Clone(value)
				v[19] = 32
				return answer(0, v...)
			}
			return nil
		}, "attest: PCR_Read (NitroTPM): rc"},
		"an answer longer than asked for": {func(n int, cmd []byte) []byte {
			if read(cmd) {
				return answer(0, append(bytes.Clone(value), make([]byte, 3000)...)...)
			}
			return nil
		}, "attest: PCR_Read (NitroTPM): rc"},
		"something in it before": {func(n int, cmd []byte) []byte {
			if n == 0 {
				v := bytes.Clone(value)
				v[len(v)-1] = 1
				return answer(0, v...)
			}
			return nil
		}, "attest: something is in PCR 15 already"},
		"a bank that stays empty": {func(n int, cmd []byte) []byte {
			if read(cmd) {
				return answer(0, value...)
			}
			return nil
		}, "attest: PCR 15 has not changed"},
	} {
		t.Run("TPM: "+name, func(t *testing.T) {
			d, n := right, 0
			d.pcr = func(cmd []byte) []byte { n++; return c.pcr(n-1, cmd) }
			m, _, _ := start(t, d)
			m.says(c.says)
			m.says("attest: this start gives no evidence")
			m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
			m.chat(t)
		})
	}
}

// The CPU's image with its engine and a GGUF file, of which the engine makes an image of
// its own: what is measured is the file, in memory, and that copy is given back.
func steerCfg(pack []byte) string {
	return "steering=1\nsteer=STEER.BIN\nsteer_sha256=" + hexSHA(string(pack)) + "\n"
}

// glpFile takes one direction out behind a layer (docs/STEERING.md).
func glpFile(kind string, width, layer int, alpha float32) []byte {
	le := binary.LittleEndian
	b := append([]byte("GGUF"), 3, 0, 0, 0)
	b = le.AppendUint64(le.AppendUint64(b, 1), 6)
	text := func(s string) { b = append(le.AppendUint64(b, uint64(len(s))), s...) }
	for _, kv := range [][2]string{{"general.architecture", "controlvector"}, {"controlvector.model_hint", kind}, {"glp.mode", "project"}, {"glp.hook_point", "residual_stream_post_layer"}} {
		text(kv[0])
		b = le.AppendUint32(b, 8)
		text(kv[1])
	}
	text("glp.spec_version")
	b = le.AppendUint32(le.AppendUint32(b, 4), 1)
	text("glp.alpha_default")
	b = le.AppendUint32(le.AppendUint32(b, 6), math.Float32bits(alpha))
	text(fmt.Sprintf("direction.%d", layer))
	b = le.AppendUint64(le.AppendUint32(le.AppendUint64(le.AppendUint32(b, 1), uint64(width)), 0), 0)
	b = append(b, make([]byte, -len(b)&31)...)
	return append(le.AppendUint32(b, math.Float32bits(1)), make([]byte, 4*width-4)...)
}

func TestNitroEngine(t *testing.T) {
	path, gguf := os.Getenv("TIE_NITRO_ENGINE_IMAGE"), os.Getenv("TIE_NITRO_GGUF")
	gpu := os.Getenv("TIE_NITRO_ENGINE_GPU") != "" // scripts/gpu/bm.sh null's, without a GPU: -run /steered
	if path == "" || gguf == "" {
		t.Skip("make test-baremetal-nitro-x86 and -a64 run it")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
	defer cancel()
	signer := must(nitrotest.NewSigner(time.Now()))
	nonce := bytes.Repeat([]byte{0x5A}, 32)
	cfg := "mode=server\nmodel_path=MODEL.BIN\nport=8080\nip=10.0.2.15/24\ngw=10.0.2.2\nmetadata=off\napi_key=secret\n"
	pack := []byte(nil) // STEER.BIN
	on := func(t *testing.T, gguf string, args ...string) (*qemuGuest, []byte) {
		dir := t.TempDir()
		dev := nitroDevice{sim: openSim(t), fake: &nitrotest.TPM{Signer: signer, Now: time.Now()}}
		cfg := cfg
		if pack != nil {
			writeFile(t, filepath.Join(dir, "ROOT", "STEER.BIN"), pack)
			cfg += steerCfg(pack)
		}
		dev.fake.Real = dev.sim
		weights := must(os.ReadFile(gguf))
		build := []byte(fmt.Sprintf(`{"model":{"sha256":"%s"}}`, hexSHA(string(weights))))
		writeFile(t, filepath.Join(dir, "LICENSES", "BUILD.JSON"), build)
		writeFile(t, filepath.Join(dir, "weights"), weights)
		m := bootNitro(t, dir, path, cfg, "AMAZON", dev, new(sync.Mutex), args...)
		m.token = "secret"
		return m, build
	}
	start := func(t *testing.T, gguf string, args ...string) (*qemuGuest, []byte) {
		m, build := on(t, gguf, args...)
		m.says("http: listening on")
		m.https(t)
		return m, build
	}
	t.Run("measured", func(t *testing.T) {
		m, build := start(t, gguf)
		m.says("payload 0 bytes")
		wantNone(t, verifyBody(t, m.fetch(ctx, t, hex.EncodeToString(nonce), 200), Expect{Nonce: nonce, Platforms: []string{"nitrotpm"},
			nitroRoots: signer.Roots(), Manifest: build, ImageDigests: must(ImageDigestsFile(path)), ImageHTTPS: imageHTTPS(path), ConfigSHA256: hexSHA(cfg)}))
	})
	// what steers it is measured after the model, and passes only when it is named (docs/STEERING.md)
	t.Run("steered", func(t *testing.T) {
		m := must(steer.ReadModel(gguf))
		file := func(at int, alpha float32) *steer.File {
			f := must(steer.Parse(glpFile(m.Arch, m.Width, at, alpha)))
			if err := f.For(m, steer.CPU); err != nil {
				t.Fatal(err)
			}
			return f
		}
		a, b := file(0, 1), file(1, 2)
		dir := t.TempDir()
		writeFile(t, filepath.Join(dir, "a.gguf"), glpFile(m.Arch, m.Width, 0, 1))
		writeFile(t, filepath.Join(dir, "b.gguf"), glpFile(m.Arch, m.Width, 1, 2))
		two := must(steer.ReadList(dir, m, steer.CPU, "", ""))
		for name, c := range map[string]struct {
			pack  []byte
			named []SteerFile
			fails string // when nothing is named
		}{
			"every request": {must(steer.Image(steer.One(a, 0.5, m), nil)), []SteerFile{{a.SHA256, "0.5"}}, "the model is STEERED"},
			"a choice":      {must(steer.Image(two.Loaded, two.List)), []SteerFile{{a.SHA256, ""}, {b.SHA256, ""}}, "can choose to be STEERED"},
		} {
			t.Run(name, func(t *testing.T) {
				pack = c.pack
				defer func() { pack = nil }()
				g, build := start(t, gguf)
				exp := Expect{Nonce: nonce, Platforms: []string{"nitrotpm"}, nitroRoots: signer.Roots(), Manifest: build, ImageDigests: must(ImageDigestsFile(path)),
					ImageHTTPS: imageHTTPS(path), ConfigSHA256: hexSHA(cfg + steerCfg(pack)), Steer: c.named}
				body := g.fetch(ctx, t, hex.EncodeToString(nonce), 200)
				r := verifyBody(t, body, exp)
				wantNone(t, r)
				files := "config, manifest, model"
				if gpu {
					files += ", firmware"
				}
				hasCheck(t, r, "ok", "events: "+files+", steer")
				unnamed := exp
				unnamed.Steer = nil
				mustFail(t, verifyBody(t, body, unnamed), c.fails)
				var ev attest.Evidence
				json.Unmarshal(body, &ev)
				ev.Steering, ev.SteeringFiles = nil, nil
				mustFail(t, Verify(&ev, exp), "the evidence doesn't say by what")
				for i := range ev.Events { // nor does it pass as what a GPU's image measures there
					if ev.Events[i].Name == attest.SteerEvent {
						ev.Events[i].Name = "ple"
						mustFail(t, Verify(&ev, unnamed), "compared with nothing")
						ev.Events[i].Name = "firmware"
						mustFail(t, Verify(&ev, unnamed), "")
						ev.Events[i].Name = attest.SteerEvent
					}
				}
				ev.Events = slices.DeleteFunc(ev.Events, func(e attest.Event) bool { return e.Name == attest.SteerEvent })
				mustFail(t, Verify(&ev, unnamed), "events replay to the signed PCR 15")
			})
		}
	})
	// the file, or the file and the engine's own copy, don't fit: it starts as without a TPM, and proves nothing.  The model's file is
	// made longer for it, so that it doesn't hang on how much memory an image needs to serve
	for _, c := range []struct {
		name string
		mib  int64
	}{{"no room for the engine beside the file", 356}, {"no room for the file", 470}} {
		t.Run(c.name, func(t *testing.T) {
			large := os.Getenv("TIE_NITRO_LARGE")
			if large == "" {
				t.Skip("only on x86-64")
			}
			long := writeFile(t, filepath.Join(t.TempDir(), "long.gguf"), must(os.ReadFile(large)))
			if err := os.Truncate(long, c.mib<<20); err != nil {
				t.Fatal(err)
			}
			m, _ := start(t, long, "-m", "512M") // the firmware leaves 417 MiB of it, and the engine takes 89
			m.says("attest: no room to measure the model")
			m.fetch(ctx, t, hex.EncodeToString(nonce), 404)
			req := must(http.NewRequestWithContext(ctx, "POST", m.url+"/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"a"}],"max_tokens":1}`)))
			req.Header.Set("Authorization", "Bearer secret")
			resp := must(m.client.Do(req))
			resp.Body.Close()
			if resp.StatusCode != 200 {
				t.Errorf("a chat: %s", resp.Status)
			}
		})
	}
}
