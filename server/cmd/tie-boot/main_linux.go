// tie-boot is the first program, and the only one that runs as root, in the
// system image for a cloud VM with a GPU (scripts/gpu/cc-image.sh): Google's
// with the GPU in confidential mode (docs/GPU-CC.md), or AWS's with NitroTPM
// (docs/ATTESTATION.md, "AWS GPU instances"). There is no shell, no service manager and no login beside
// it. Any step that fails turns the machine off.
//
// In the initrd (/init) it checks the system partition against the root hash
// in the kernel's command line, through dm-verity, and goes on from there
// (/sbin/tie-boot): network, settings, the GPU, then no more kernel modules,
// then the server, as a user without rights.
package main

import (
	"bufio"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const (
	serverID = 65532 // the server's user and group, as in the container images
	metadata = "http://169.254.169.254"
)

func say(format string, a ...any) { tell("tie-boot: " + fmt.Sprintf(format, a...)) }

func main() {
	if os.Getpid() != 1 {
		fmt.Fprintln(os.Stderr, "tie-boot is the first program of a system image; it does nothing here")
		os.Exit(2)
	}
	step := system
	if os.Args[0] == "/init" {
		step = initrd
	}
	err := step()
	say("STOPPED: %v", err)
	say("the machine turns off in 10 seconds")
	time.Sleep(10 * time.Second)
	syscall.Sync()
	syscall.Reboot(syscall.LINUX_REBOOT_CMD_POWER_OFF)
	select {}
}

func mount(what, where, kind string, flags uintptr, data string) error {
	if err := syscall.Mount(what, where, kind, flags, data); err != nil {
		return fmt.Errorf("mount %s on %s: %v", kind, where, err)
	}
	return nil
}

const closed = syscall.MS_NOSUID | syscall.MS_NODEV | syscall.MS_NOEXEC

// --- in the initrd ---

func initrd() error {
	for _, m := range [][2]string{{"proc", "/proc"}, {"sysfs", "/sys"}} {
		if err := mount(m[0], m[1], m[0], closed, ""); err != nil {
			return err
		}
	}
	if err := mount("devtmpfs", "/dev", "devtmpfs", syscall.MS_NOSUID, ""); err != nil {
		return err
	}
	cmdline, err := os.ReadFile("/proc/cmdline")
	if err != nil {
		return err
	}
	// systemd's stub adds words that the machine's SMBIOS holds, also under
	// Secure Boot. They count in PCR 12, but here they do not count at all.
	own, err := os.ReadFile("/cmdline")
	if err != nil {
		return err
	}
	if strings.TrimSpace(string(cmdline)) != strings.TrimSpace(string(own)) {
		return fmt.Errorf("the kernel's command line is not the one this image was built with: %q", cmdline)
	}
	b, err := parseBoot(string(cmdline))
	if err != nil {
		return err
	}
	if err := loadModules("/modules"); err != nil {
		return err
	}
	name, dev, err := findPartition("tie-system", 30*time.Second)
	if err != nil {
		return err
	}
	if err := verityDevice("tie-system", b.verity.blocks*8, b.verity.table(dev)); err != nil {
		return fmt.Errorf("dm-verity on %s: %v", name, err)
	}
	if err := mount("/dev/dm-0", "/root", "squashfs", syscall.MS_RDONLY|syscall.MS_NOSUID|syscall.MS_NODEV, ""); err != nil {
		return err
	}
	say("system partition %s, read-only under dm-verity, root hash %s", name, b.verity.root)
	for _, d := range []string{"/proc", "/sys", "/dev"} {
		if err := mount(d, "/root"+d, "", syscall.MS_MOVE, ""); err != nil {
			return err
		}
	}
	if err := os.Chdir("/root"); err != nil {
		return err
	}
	if err := mount(".", "/", "", syscall.MS_MOVE, ""); err != nil {
		return err
	}
	if err := syscall.Chroot("."); err != nil {
		return err
	}
	if err := os.Chdir("/"); err != nil {
		return err
	}
	return syscall.Exec("/sbin/tie-boot", []string{"/sbin/tie-boot"}, []string{})
}

// findPartition finds the partition of that name. The name is only how it is
// found; what is on it has to match the root hash.
func findPartition(label string, wait time.Duration) (name, dev string, err error) {
	for end := time.Now().Add(wait); ; time.Sleep(100 * time.Millisecond) {
		files, _ := filepath.Glob("/sys/class/block/*/uevent")
		for _, f := range files {
			b, _ := os.ReadFile(f)
			if slices.Contains(strings.Split(string(b), "\n"), "PARTNAME="+label) {
				d, err := os.ReadFile(filepath.Join(filepath.Dir(f), "dev"))
				return filepath.Base(filepath.Dir(f)), strings.TrimSpace(string(d)), err
			}
		}
		if time.Now().After(end) {
			return "", "", fmt.Errorf("no partition %s on any disk after %v", label, wait)
		}
	}
}

// verityDevice makes the device mapper's device 0 (linux/dm-ioctl.h):
// create, load one read-only target, start.
func verityDevice(name string, sectors uint64, table string) error {
	f, err := os.OpenFile("/dev/mapper/control", os.O_RDWR, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	const head, spec, readonly = 312, 40, 1
	call := func(nr uintptr, flags, targets uint32, data []byte) error {
		b := make([]byte, head+len(data))
		u32 := func(o int, v uint32) { *(*uint32)(unsafe.Pointer(&b[o])) = v }
		u32(0, 4) // version 4.0.0
		u32(12, uint32(len(b)))
		u32(16, head)
		u32(20, targets)
		u32(28, flags)
		copy(b[48:175], name)
		copy(b[head:], data)
		if _, _, e := syscall.Syscall(syscall.SYS_IOCTL, f.Fd(), 3<<30|head<<16|0xfd<<8|nr, uintptr(unsafe.Pointer(&b[0]))); e != 0 {
			return e
		}
		return nil
	}
	if err := call(3, readonly, 0, nil); err != nil {
		return fmt.Errorf("create: %v", err)
	}
	t := make([]byte, (spec+len(table)+1+7)&^7)
	*(*uint64)(unsafe.Pointer(&t[8])) = sectors
	*(*uint32)(unsafe.Pointer(&t[20])) = uint32(len(t))
	copy(t[24:39], "verity")
	copy(t[spec:], table)
	if err := call(9, readonly, 1, t); err != nil {
		return fmt.Errorf("load: %v", err)
	}
	if err := call(6, readonly, 0, nil); err != nil {
		return fmt.Errorf("start: %v", err)
	}
	return nil
}

// loadModule loads one kernel module file; the kernel unpacks a .zst itself.
func loadModule(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	const compressed = 4
	var flags uintptr
	if strings.HasSuffix(path, ".zst") {
		flags = compressed
	}
	const finitModule = 313
	none := []byte{0}
	if _, _, e := syscall.Syscall(finitModule, f.Fd(), uintptr(unsafe.Pointer(&none[0])), flags); e != 0 && e != syscall.EEXIST {
		return e
	}
	return nil
}

// loadModules loads what the file "load" in dir lists, in its order.
func loadModules(dir string) error {
	list, err := os.ReadFile(dir + "/load")
	if err != nil {
		return err
	}
	for _, m := range strings.Fields(string(list)) {
		if err := loadModule(dir + "/" + m); err != nil {
			return fmt.Errorf("module %s: %v", m, err)
		}
	}
	return nil
}

// --- on the system partition ---

func system() error {
	for _, m := range []struct{ kind, where, data string }{
		{"tmpfs", "/run", "mode=0755,size=70%"}, {"tmpfs", "/tmp", "mode=1777,size=1g"},
		{"securityfs", "/sys/kernel/security", ""}, {"efivarfs", "/sys/firmware/efi/efivars", ""},
	} {
		flags := uintptr(closed)
		if m.kind == "efivarfs" {
			flags |= syscall.MS_RDONLY
		}
		if err := mount(m.kind, m.where, m.kind, flags, m.data); err != nil {
			return err
		}
	}
	cmdline, err := os.ReadFile("/proc/cmdline")
	if err != nil {
		return err
	}
	b, err := parseBoot(string(cmdline))
	if err != nil {
		return err
	}
	bank := "sha256"
	if b.aws {
		bank = "sha384" // the only one that AWS signs
	}
	for _, p := range []int{4, 7, 11, 12, 13} {
		v, err := os.ReadFile(fmt.Sprintf("/sys/class/tpm/tpm0/pcr-%s/%d", bank, p))
		if err != nil {
			return fmt.Errorf("the TPM: %v", err)
		}
		say("PCR %d %s %s", p, bank, strings.ToLower(strings.TrimSpace(string(v))))
	}
	if err := checkKernel(b.aws); err != nil {
		return err
	}
	for k, v := range map[string]string{
		"kernel/core_pattern": "", "fs/suid_dumpable": "0", // no memory of a program on any disk or console
		"kernel/sysrq": "0", "kernel/modprobe": "", "kernel/kexec_load_disabled": "1",
		"kernel/dmesg_restrict": "1", "kernel/kptr_restrict": "2", "kernel/unprivileged_bpf_disabled": "1",
		"kernel/yama/ptrace_scope": "3", "user/max_user_namespaces": "0",
	} {
		if err := os.WriteFile("/proc/sys/"+k, []byte(v+"\n"), 0); err != nil {
			return err
		}
	}
	for _, d := range []string{"/run/tie", "/run/models"} {
		if err := os.Mkdir(d, 0o700); err != nil {
			return err
		}
		if err := os.Chown(d, serverID, serverID); err != nil {
			return err
		}
	}
	if err := syscall.Sethostname([]byte("tie")); err != nil {
		return err
	}

	if err := loadModules("/lib/tie-modules"); err != nil {
		return err
	}
	if err := network(); err != nil {
		return fmt.Errorf("network: %v", err)
	}
	set, err := readSettings(b.aws)
	if err != nil {
		return err
	}
	if b.selftest {
		selftestModules()
	}
	if b.gpu {
		if err := startGPU(!b.aws); err != nil {
			return fmt.Errorf("the GPU: %v", err)
		}
	} else {
		say("tie.gpu=none: an image for tests, without a GPU")
	}
	if err := closeModules(); err != nil {
		return err
	}
	if b.selftest {
		selftestClosed()
	}
	return serve(b, set)
}

// checkKernel: what the command line asked for is what the kernel does. It
// does not protect against whoever starts another system; the evidence shows
// that. It stops an image that was started with Secure Boot off by mistake.
func checkKernel(aws bool) error {
	efivar := func(name string) string {
		b, _ := os.ReadFile("/sys/firmware/efi/efivars/" + name + "-8be4df61-93ca-11d2-aa0d-00e098032b8c")
		if len(b) != 5 {
			return "missing"
		}
		return fmt.Sprint(b[4])
	}
	read := func(path string) string {
		b, _ := os.ReadFile(path)
		return strings.TrimSpace(string(b))
	}
	if v := efivar("SecureBoot"); v != "1" {
		if aws {
			return fmt.Errorf("Secure Boot is off (%s): register the AMI with the image's --uefi-data", v)
		}
		return fmt.Errorf("Secure Boot is off (%s): make the VM with --shielded-secure-boot", v)
	}
	if v := efivar("SetupMode"); v != "0" {
		return fmt.Errorf("the firmware takes new Secure Boot keys (SetupMode %s)", v)
	}
	if v := read("/sys/module/module/parameters/sig_enforce"); v != "Y" {
		return fmt.Errorf("the kernel would load an unsigned module (sig_enforce %q)", v)
	}
	if v := read("/sys/kernel/security/lockdown"); !strings.Contains(v, "[integrity]") && !strings.Contains(v, "[confidentiality]") {
		return fmt.Errorf("the kernel is not locked down (%q)", v)
	}
	say("Secure Boot on, unsigned modules refused, kernel locked down")
	return nil
}

func closeModules() error {
	const f = "/proc/sys/kernel/modules_disabled"
	if err := os.WriteFile(f, []byte("1\n"), 0); err != nil {
		return err
	}
	if b, err := os.ReadFile(f); err != nil || strings.TrimSpace(string(b)) != "1" {
		return fmt.Errorf("%s reads %q, %v", f, b, err)
	}
	say("no more kernel modules until the next start")
	return nil
}

// askUserData is one request to the cloud's metadata service for the
// instance's user data. AWS's wants a token first (IMDSv2); its older way
// without one is not used.
func askUserData(c *http.Client, base string, aws bool) (status int, data []byte, err error) {
	do := func(method, path, header, value string) (int, []byte, error) {
		req, err := http.NewRequest(method, base+path, nil)
		if err != nil {
			return 0, nil, err
		}
		req.Header.Set(header, value)
		r, err := c.Do(req)
		if err != nil {
			return 0, nil, err
		}
		defer r.Body.Close()
		data, err := io.ReadAll(io.LimitReader(r.Body, 256<<10))
		return r.StatusCode, data, err
	}
	if !aws {
		return do("GET", "/computeMetadata/v1/instance/attributes/user-data", "Metadata-Flavor", "Google")
	}
	status, token, err := do("PUT", "/latest/api/token", "X-aws-ec2-metadata-token-ttl-seconds", "60")
	if err != nil {
		return 0, nil, err
	}
	if status != http.StatusOK {
		return 0, nil, fmt.Errorf("no token (HTTP %d)", status)
	}
	return do("GET", "/latest/user-data", "X-aws-ec2-metadata-token", string(token))
}

// readSettings takes the settings out of the instance's user data.
func readSettings(aws bool) (settings, error) {
	give := "--metadata-from-file user-data=FILE"
	if aws {
		give = "--user-data file://FILE"
	}

	c := &http.Client{Timeout: 5 * time.Second, Transport: &http.Transport{Proxy: nil, DisableKeepAlives: true},
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	var last error
	for i := 0; i < 20; i++ {
		if i > 0 {
			time.Sleep(2 * time.Second)
		}
		status, data, err := askUserData(c, metadata, aws)
		switch {
		case err != nil:
			last = err
			continue
		case status == http.StatusNotFound:
			return settings{}, fmt.Errorf("the instance has no user data: %s with a line TIE_TOKEN=...", give)
		case status != http.StatusOK:
			last = fmt.Errorf("HTTP %d", status)
			continue
		}
		s, err := parseSettings(string(data))
		if err != nil {
			return s, fmt.Errorf("the instance's user data: %v", err)
		}
		if len(s.ignored) > 0 {
			say("user data: not settings of this image, not used: %s", strings.Join(s.ignored, " "))
		}
		return s, nil
	}
	return settings{}, fmt.Errorf("the metadata service: %v", last)
}

// tlsKey makes the key of the server's HTTPS, new at every start. Nobody
// signs for it: its digest is in the evidence, and that is what a client
// checks (tie-attest). It is not in any image and on no disk.
func tlsKey() error {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		return err
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 120))
	if err != nil {
		return err
	}
	now := time.Now()
	t := &x509.Certificate{SerialNumber: serial, Subject: pkix.Name{CommonName: "TIE"}, DNSNames: []string{"tie"},
		NotBefore: now.Add(-24 * time.Hour), NotAfter: now.AddDate(1, 0, 0),
		KeyUsage: x509.KeyUsageDigitalSignature, ExtKeyUsage: []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth}}
	cert, err := x509.CreateCertificate(rand.Reader, t, t, &key.PublicKey, key)
	if err != nil {
		return err
	}
	priv, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		return err
	}
	for name, p := range map[string]*pem.Block{
		"/run/tie/tls.crt": {Type: "CERTIFICATE", Bytes: cert}, "/run/tie/tls.key": {Type: "PRIVATE KEY", Bytes: priv},
	} {
		if err := forServer(name, pem.EncodeToMemory(p)); err != nil {
			return err
		}
	}
	return nil
}

func forServer(name string, data []byte) error {
	if err := os.WriteFile(name, data, 0o400); err != nil {
		return err
	}
	return os.Chown(name, serverID, serverID)
}

// serve runs the server and waits for its end, which ends the machine: its
// measurements are in the TPM by then, and only a new start takes new ones.
func serve(b boot, set settings) error {
	models, _ := filepath.Glob("/model/model.*")
	models = slices.DeleteFunc(models, func(m string) bool { return strings.HasSuffix(m, ".crc") })
	models = append(models, "")
	fixed, err := os.ReadFile("/etc/tie/server.env")
	if err != nil {
		return err
	}
	env, err := serverEnv(b, set, strings.Fields(string(fixed)), models[0])
	if err != nil {
		return err
	}
	if err := tlsKey(); err != nil {
		return fmt.Errorf("the TLS key: %v", err)
	}
	if b.gpu || b.aws {
		if err := os.Chown("/dev/tpmrm0", serverID, serverID); err != nil {
			return err
		}
	}
	if b.gpu && !b.aws { // AWS's evidence has no place for the log
		log, err := os.ReadFile("/sys/kernel/security/tpm0/binary_bios_measurements")
		if err != nil {
			return err
		}
		if err := forServer("/run/tie/boot-log", log); err != nil {
			return err
		}
	}
	null, err := os.Open("/dev/null")
	if err != nil {
		return err
	}
	runtime.LockOSThread()
	const noNewPrivs = 38
	if _, _, e := syscall.RawSyscall6(syscall.SYS_PRCTL, noNewPrivs, 1, 0, 0, 0, 0); e != 0 {
		return fmt.Errorf("no_new_privs: %v", e)
	}
	say("starting the server on port 8443 as user %d", serverID)
	p, err := os.StartProcess("/server", []string{"/server"}, &os.ProcAttr{Dir: "/", Env: env,
		Files: []*os.File{null, os.Stdout, os.Stderr},
		Sys:   &syscall.SysProcAttr{Setsid: true, Credential: &syscall.Credential{Uid: serverID, Gid: serverID}}})
	if err != nil {
		return err
	}
	if b.selftest {
		go selftestRunning()
	}
	for {
		var st syscall.WaitStatus
		pid, err := syscall.Wait4(-1, &st, 0, nil)
		if pid == p.Pid {
			return fmt.Errorf("the server ended (exit %d, signal %d)", st.ExitStatus(), st.Signal())
		}
		if err != nil && err != syscall.EINTR {
			return err
		}
	}
}

// --- tie.selftest=1 ---

// The self test prints one line for each thing that must not work. The test
// (scripts/gpu/test_cc_image.py) reads them.

func selftest(name string, ok bool, got any) {
	verdict := "ok"
	if !ok {
		verdict = "FAIL"
	}
	tell(fmt.Sprintf("selftest: %s %s: %v", verdict, name, got))
}

func selftestModules() {
	// the firmware's boot log, for the test to compare with the PCRs that the
	// build expects
	log, err := os.ReadFile("/sys/kernel/security/tpm0/binary_bios_measurements")
	selftest("boot log read", err == nil && len(log) > 0, err)
	carry(os.Stdout, "log", log)
	refused := func(err error) bool { return err == syscall.EKEYREJECTED || err == syscall.ENOKEY }
	for _, m := range []string{"unsigned.ko", "foreign.ko", "changed.ko"} {
		err := loadModule("/test/" + m)
		selftest("module "+m+" refused", refused(err), err)
	}
	err = loadModule("/test/signed.ko")
	selftest("module signed.ko loads", err == nil, err)
	// NVIDIA's module: the kernel takes its signature, and the module then
	// finds no card.
	err = loadModule("/lib/tie-nvidia/nvidia.ko")
	selftest("nvidia.ko: signature taken, no card", err == syscall.ENODEV, err)
	err = loadModule("/test/nvidia-unsigned.ko")
	selftest("nvidia.ko without its signature refused", refused(err), err)
}

func selftestClosed() {
	page, err := os.ReadFile("/test/page.dat")
	selftest("test page read", err == nil && len(page) == 131072, err)
	err = loadModule("/test/signed2.ko")
	selftest("signed module after the door is closed refused", err == syscall.EPERM, err)
	err = os.WriteFile("/proc/sys/kernel/modules_disabled", []byte("0\n"), 0)
	selftest("opening the door again refused", err != nil, err)
	err = syscall.Mount("", "/", "", syscall.MS_REMOUNT, "")
	werr := os.WriteFile("/sbin/new", nil, 0o755)
	selftest("system partition cannot be written", werr != nil, fmt.Sprintf("remount: %v; write: %v", err, werr))
	f, err := os.Open("/dev/mem")
	if err == nil {
		_, err = f.Read(make([]byte, 16))
	}
	selftest("reading /dev/mem refused", err != nil, err)
}

// selftestRunning looks at the machine once the server listens, or has had
// time to.
func selftestRunning() {
	for end := time.Now().Add(4 * time.Minute); len(listening()) == 0 && time.Now().Before(end); {
		time.Sleep(time.Second)
	}
	time.Sleep(5 * time.Second)
	var procs []string
	dirs, _ := filepath.Glob("/proc/[0-9]*")
	for _, d := range dirs {
		exe, err := os.Readlink(d + "/exe")
		if err != nil {
			continue // a thread of the kernel
		}
		st, _ := os.ReadFile(d + "/status")
		uid, nnp := "?", "?"
		for _, l := range strings.Split(string(st), "\n") {
			if f := strings.Fields(l); len(f) > 1 && f[0] == "Uid:" {
				uid = f[1]
			} else if len(f) > 1 && f[0] == "NoNewPrivs:" {
				nnp = f[1]
			}
		}
		if uid == "0" {
			nnp = "" // whichever of its threads started the server has it
		}
		procs = append(procs, exe+":"+uid+":"+nnp)
	}
	slices.Sort(procs)
	want := []string{"/engine:65532:1", "/sbin/tie-boot:0:", "/server:65532:1"}
	selftest("only these programs run", slices.Equal(slices.Compact(procs), want), procs)
	ports := listening()
	selftest("one port open: 8443", slices.Equal(ports, []string{"tcp6/20FB"}), ports)
	record.Lock()
	carry(os.Stdout, "said", []byte(record.String()))
	record.Unlock()
	for range 3 {
		fmt.Println("selftest: done")
	}
}

// listening: every open port, and every raw socket.
func listening() (ports []string) {
	for _, n := range []string{"tcp", "tcp6", "udp", "udp6", "raw", "raw6", "packet"} {
		f, err := os.Open("/proc/net/" + n)
		if err != nil {
			continue
		}
		s := bufio.NewScanner(f)
		s.Scan()
		for s.Scan() {
			w := strings.Fields(s.Text())
			if len(w) > 3 && (n[:3] != "tcp" || w[3] == "0A") { // listening
				ports = append(ports, n+"/"+w[1][strings.LastIndex(w[1], ":")+1:])
			}
		}
		f.Close()
	}
	return ports
}
