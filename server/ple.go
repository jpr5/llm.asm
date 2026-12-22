package main

// The PLE table of a Qwen4 model (GGUF architecture qwen4exp): its n-gram
// embeddings, a second GGUF file the engine takes with --ple (docs/QWEN4.md).
// PLE_PATH (-ple) names it. The engine maps it read-only and reads 16 rows
// per token, so several workers share its pages and it is not part of the
// memory a worker needs. fetch.go downloads it (PLE_URL), modelcheck.go
// compares it with its check file, attest.go measures it.

import (
	"errors"
	"log/slog"
	"slices"
	"strings"
)

const qwen4Arch = "qwen4exp"

// checkPLE: a Qwen4 model has its table and no other model has one, said here
// instead of by an engine that starts, fails and is started again. A Qwen4
// model runs one request at a time and has no speculative decoding.
func checkPLE(c *Config, log *slog.Logger) error {
	inArgs := slices.Contains(strings.Fields(c.EngineArgs), "--ple")
	if c.PLEPath != "" && inArgs {
		return errors.New("the table is named twice: PLE_PATH (-ple) and --ple in ENGINE_ARGS")
	}
	arch, err := ggufArch(c.ModelPath)
	if err != nil || arch != qwen4Arch {
		if c.PLEPath != "" {
			return errors.New("PLE_PATH (-ple) is for a Qwen4 GGUF model (general.architecture " + qwen4Arch + "), and " + c.ModelPath + " is not one")
		}
		return nil
	}
	if c.PLEPath == "" && !inArgs {
		return errors.New("this Qwen4 model needs its PLE table, a second GGUF file: set PLE_PATH (-ple), docs/QWEN4.md")
	}
	if c.DraftModel != "" {
		return errors.New("DRAFT_MODEL_PATH (-draft-model) is not supported with a Qwen4 model")
	}
	if c.Slots > 1 {
		log.Info("Qwen4 model: one request at a time per worker", "slots", 1)
		c.Slots = 1
	}
	return nil
}
