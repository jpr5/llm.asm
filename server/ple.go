package main

// The PLE table of a Qwen4 or DeepSeek V4.1 model (GGUF architecture qwen4exp or
// deepseek41): its n-gram embeddings, a second GGUF file the engine takes with
// --ple (docs/QWEN4.md, docs/MODELS.md). TIE_PLE_PATH (-ple) names it. The engine maps
// it read-only and reads a few rows per token, so several workers share its pages
// and it is not part of the memory a worker needs. fetch.go downloads it (TIE_PLE_URL),
// modelcheck.go compares it with its check file, attest.go measures it.

import (
	"errors"
	"log/slog"
)

// withTable: the architectures whose model has a table, the model's name and the page that describes it
var withTable = map[string][2]string{
	"qwen4exp":   {"Qwen4", "docs/QWEN4.md"},
	"deepseek41": {"DeepSeek V4.1", "docs/MODELS.md"},
}

// checkPLE: such a model has its table and no other model has one, said here
// instead of by an engine that starts, fails and is started again. It runs one
// request at a time and has no speculative decoding.
func checkPLE(c *Config, log *slog.Logger) error {
	arch, err := ggufArch(c.ModelPath)
	m, has := withTable[arch]
	if err != nil || !has {
		if c.PLEPath != "" {
			return errors.New("TIE_PLE_PATH (-ple) is for a Qwen4 or DeepSeek V4.1 GGUF model (general.architecture qwen4exp or deepseek41), and " + c.ModelPath + " is not one")
		}
		return nil
	}
	// among several files, or in a file that was joined from them, the engine finds it
	inside := len(c.partsOf(c.ModelPath)) > 1 || ggufHasTensor(c.ModelPath, "per_layer_token_embd.weight")
	if c.PLEPath == "" && !inside {
		return errors.New("this " + m[0] + " model needs its PLE table, a second GGUF file: set TIE_PLE_PATH (-ple), " + m[1])
	}
	if c.DraftModel != "" {
		return errors.New("TIE_DRAFT_MODEL_PATH (-draft-model) is not supported with a " + m[0] + " model")
	}
	if c.Slots > 1 {
		log.Info(m[0]+" model: one request at a time per worker", "slots", 1)
		c.Slots = 1
	}
	return nil
}
