package main

// The guessing layer of a Qwen3.5, 3.6, 3.8 or Nemotron 3.5 model, or the small model that guesses for Gemma 4, in a file of its own
// (mtp-NAME.gguf beside the model, as ggml-org and Unsloth publish them), which the engine takes with --mtp (docs/USAGE.md, "The model's own guessing layer").  TIE_MTP_PATH (-mtp) names it.  It makes guesses
// and changes no answer; still the engine reads it, so it is treated as the model's file is: fetch.go downloads it (TIE_MTP_URL),
// modelcheck.go compares it with its check file, attest.go measures it, and receipts name it (model.mtp_sha256).

import (
	"errors"

	"llm-asm/server/internal/modelgate"
	"llm-asm/server/internal/modelparts"
)

// checkMTP: the file is this model's, by what both headers say; said here instead of by an engine that starts and fails.  The engine asks
// the same once more, and looks at the weights: whether its embedding is the model's (shared/mtp_rules.inc; for Gemma 4 shared/gemma_mtp_rules.inc).
func checkMTP(c *Config) error {
	if c.MTPPath == "" {
		return nil
	}
	if err := modelgate.Layer(modelparts.There(c.partsOf(c.ModelPath)), c.MTPPath); err != nil {
		return errors.New("TIE_MTP_PATH (-mtp): " + err.Error() + ".  For another model than the image's, leave TIE_MTP_PATH and TIE_MTP_URL empty")
	}
	return nil
}
