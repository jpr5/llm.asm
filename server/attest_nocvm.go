//go:build attest && nocvm

package main

import (
	"fmt"
	"log/slog"

	"llm-asm/server/internal/attest"
)

const cvmBuilt = false

func provableCVM(Config, machine) (platform, why string) { return "", "" }

func openCVM(cfg Config, _ attest.Options, platform string, _ *slog.Logger) (*attest.Device, string, error) {
	return nil, "", fmt.Errorf("TIE_ATTEST_PLATFORM=%s is evidence of an x86-64 machine: this image is for ARM64, where AWS's NitroTPM is what there is (nitrotpm, or auto)", platform)
}
