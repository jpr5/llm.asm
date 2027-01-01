//go:build gpu

package main

// A GPU container's server (-tags gpu, scripts/gpu/container.sh): without what only the CPU
// engines have. Kev models (kev_off.go) and draft models (spec.go) stop it at start, as
// TIE_ATTEST=1 does a server without attestation, so nothing here is ever called.

import (
	"errors"
	"log/slog"
)

const draftBuilt = false

type SpecStats struct{}

func (*SpecStats) write(func(name, help string, v uint64)) {}

const (
	maxDraft   = 15
	frameSpecd = 0x88
)

type SpecD struct{ Stop uint32 }

func parseSpecd([]byte) (SpecD, error) { return SpecD{}, errors.New("no draft model") }

func startDraft(Config, *Supervisor, workerPlan, string, SupervisorConfig, *Reaper, *SpecStats, *slog.Logger) (*Supervisor, poolWorker) {
	return nil, nil
}
