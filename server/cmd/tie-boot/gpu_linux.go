package main

import (
	"bufio"
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/nvgpu"
)

// startGPU loads NVIDIA's driver. A card in confidential mode (all but AWS)
// then has to prove what it is, and only after that may programs use it (the
// card's ready state, off after every start).
func startGPU(confidential bool) error {
	for _, m := range []string{"nvidia.ko", "nvidia-uvm.ko"} {
		if err := loadModule("/lib/tie-nvidia/" + m); err != nil {
			if err == syscall.ENODEV {
				err = errors.New("no NVIDIA card that this driver knows")
			}
			return fmt.Errorf("%s: %v", m, err)
		}
	}
	if err := nvidiaNodes(); err != nil {
		return err
	}
	// NVIDIA's daemon keeps the driver's session with the card between
	// programs. It goes to the background by itself once it has the card.
	if err := os.Mkdir("/run/nvidia-persistenced", 0o755); err != nil {
		return err
	}
	if err := run("/usr/bin/nvidia-persistenced", "--uvm-persistence-mode"); err != nil {
		return err
	}
	if confidential {
		if err := checkCard(); err != nil {
			return err
		}
		if err := run("/usr/bin/nvidia-smi", "conf-compute", "-srs", "1"); err != nil {
			return err
		}
	} else if err := run("/usr/bin/nvidia-smi", "-L"); err != nil {
		return err
	}
	say("GPU: ready")
	return nil
}

// checkCard: confidential mode is on for production (nvgpu asks the driver),
// and the card signs for a number that nobody knew before, with a key that
// goes up to NVIDIA's root. The same check as a client's, which gets its own
// report from the server.
func checkCard() error {
	g, err := nvgpu.Open()
	if err != nil {
		return err
	}
	defer g.Close()
	nonce := make([]byte, nvgpu.NonceSize)
	if _, err := rand.Read(nonce); err != nil {
		return err
	}
	report, chain, err := g.Report(nonce)
	if err != nil {
		return err
	}
	r, _ := verify.VerifyGPU(&attest.GPUReport{Report: report, Chain: chain}, verify.Expect{Nonce: nonce})
	for _, c := range r.Checks {
		say("GPU: %s %s", c.Status, c.What)
	}
	if !r.OK() {
		return errors.New("its report does not pass")
	}
	return nil
}

// nvidiaNodes makes the driver's device files, which NVIDIA's own setuid
// program would make, for the server's user alone.
func nvidiaNodes() error {
	major := map[string]int{}
	f, err := os.Open("/proc/devices")
	if err != nil {
		return err
	}
	defer f.Close()
	for s := bufio.NewScanner(f); s.Scan(); {
		if w := strings.Fields(s.Text()); len(w) == 2 {
			if n, err := strconv.Atoi(w[0]); err == nil {
				major[w[1]] = n
			}
		}
	}
	const nvidia = 195 // fixed (nv.h)
	uvm, ok := major["nvidia-uvm"]
	if !ok {
		return errors.New("nvidia-uvm is not in /proc/devices")
	}
	var cards []string
	for end := time.Now().Add(30 * time.Second); ; time.Sleep(100 * time.Millisecond) {
		if cards, _ = filepath.Glob("/proc/driver/nvidia/gpus/*/information"); len(cards) > 0 {
			break
		}
		if time.Now().After(end) {
			return errors.New("the driver shows no card")
		}
	}
	if len(cards) != 1 {
		return fmt.Errorf("%d cards; this image is for one", len(cards))
	}
	info, err := os.ReadFile(cards[0])
	if err != nil {
		return err
	}
	minor := -1
	for _, l := range strings.Split(string(info), "\n") {
		if k, v, ok := strings.Cut(l, ":"); ok && strings.TrimSpace(k) == "Device Minor" {
			if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil {
				minor = n
			}
		}
	}
	if minor < 0 || minor > 254 {
		return errors.New("the driver does not say which device file the card has")
	}
	for _, n := range []struct {
		name         string
		major, minor int
	}{
		{"nvidiactl", nvidia, 255}, {fmt.Sprintf("nvidia%d", minor), nvidia, minor},
		{"nvidia-uvm", uvm, 0}, {"nvidia-uvm-tools", uvm, 1},
	} {
		path := "/dev/" + n.name
		if err := syscall.Mknod(path, syscall.S_IFCHR|0o600, n.major<<8|n.minor); err != nil && err != syscall.EEXIST {
			return fmt.Errorf("%s: %v", path, err)
		}
		if err := os.Chmod(path, 0o600); err != nil {
			return err
		}
		if err := os.Chown(path, serverID, serverID); err != nil {
			return err
		}
	}
	return nil
}

func run(name string, args ...string) error {
	out, err := exec.Command(name, args...).CombinedOutput()
	for _, l := range strings.Split(strings.TrimSpace(string(out)), "\n") {
		if l != "" {
			say("%s: %s", filepath.Base(name), l)
		}
	}
	if err != nil {
		return fmt.Errorf("%s: %v", name, err)
	}
	return nil
}
