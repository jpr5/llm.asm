//go:build attest

package main

// Without TIE_ATTEST the server finds out by itself whether anybody signs for this machine, and whether
// it may ask them. If so it attests, as with TIE_ATTEST=1. If not it starts all the same, and says why
// there is no proof: once in its log, and to whoever asks for evidence. Looking changes nothing on
// the machine: no register is extended before it is clear that there is a proof to be had.

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/google/go-tpm/tpm2/transport/linuxtpm"

	"llm-asm/server/internal/attest"
)

// machine is where the kernel shows what this machine is, to a container too ("/"; a test has another).
type machine string

func (m machine) has(path string) bool {
	_, err := os.Stat(filepath.Join(string(m), path))
	return err == nil
}

func (m machine) dmi(name string) string {
	b, _ := os.ReadFile(filepath.Join(string(m), "sys/class/dmi/id", name))
	return strings.TrimSpace(string(b))
}

const (
	vendorAWS    = "Amazon EC2"
	vendorAzure  = "Microsoft Corporation" // Hyper-V's, too
	vendorGoogle = "Google"
)

// findProof decides whether this server attests (cfg.attesting) and on what platform. If it doesn't, it says why.
func findProof(cfg *Config) string {
	switch {
	case cfg.Attest, cfg.AttestTry && cfg.AttestPlatform != "auto": // somebody has said it
		cfg.attesting = true
		return ""
	case !cfg.AttestTry:
		return "it is switched off (TIE_ATTEST=0)"
	}
	platform, why := provable(*cfg, "/")
	if platform != "" {
		cfg.AttestPlatform, cfg.attesting = platform, true
	}
	return why
}

// provable is the platform whose evidence this machine gives, or why there is none.
func provable(cfg Config, m machine) (platform, why string) {
	if platform, why := provableCVM(cfg, m); platform != "" || why != "" {
		return platform, why
	}
	if m.dmi("sys_vendor") == vendorAWS {
		if !m.has("sys/class/tpm/tpm0") {
			return "", "this AWS instance has no NitroTPM; one started from an image with --tpm-support v2.0 and --boot-mode uefi has"
		}
		if why := reach(cfg.AttestTPM); why != "" {
			return "", "this AWS instance has a TPM that AWS signs for, but " + why
		}
		return attest.PlatformNitroTPM, ""
	}
	return "", "nobody signs for this machine: it is no confidential VM, and no cloud machine with a TPM that the cloud signs for"
}

// reach says why this server can't use a device, and what would change that; "" when it can.
func reach(device string) string {
	f, err := os.OpenFile(device, os.O_RDWR, 0)
	if err == nil {
		f.Close()
		return ""
	}
	if os.IsNotExist(err) {
		return fmt.Sprintf("%s isn't within reach.  In a container it takes --device %s and --group-add with a group that may open it", device, device)
	}
	if os.IsPermission(err) {
		if st, e := os.Stat(device); e == nil {
			if s, ok := st.Sys().(*syscall.Stat_t); ok && s.Gid != 0 && st.Mode()&0o060 == 0o060 {
				return fmt.Sprintf("this server may not open %s.  In a container it takes --group-add %d", device, s.Gid)
			}
		}
		return fmt.Sprintf("only root may open %s.  Give the device a group, and the container that group with --group-add", device)
	}
	return err.Error()
}

// azureKey: the TPM at path is an Azure confidential VM's. It only reads.
func azureKey(path string) (bool, error) {
	t, err := linuxtpm.Open(path)
	if err != nil {
		return false, err
	}
	defer t.Close()
	return attest.HasAzureKey(t), nil
}
