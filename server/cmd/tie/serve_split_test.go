//go:build splitting

package main

import (
	"testing"

	"llm-asm/server/internal/splitnet"
)

func TestMostMachines(t *testing.T) {
	if mostMachines != splitnet.MaxMachines || splitnet.DefaultPort != "7070" {
		t.Errorf("serve.go says %d machines and port 7070, splitnet %d and %s", mostMachines, splitnet.MaxMachines, splitnet.DefaultPort)
	}
}
