package main

// The model check at start: the model file against its check file
// (MODEL_PATH.crc, internal/modelcrc), so a damaged or cut-short file stops
// the server before the engine loads it. A Qwen4 model's PLE table is part of
// the model and is checked with it; the draft model is checked the same way.
// No check file: the server starts, and the model is "unverified" (the
// log line, and asmllm_model_check in /metrics). TIE_VERIFY=0 skips it.

import (
	"fmt"
	"log/slog"
	"time"

	"llm-asm/server/internal/modelcrc"
)

// checkModels returns the state of the model's files (the draft model's, if
// any, must pass too): verified (every file of the model), unverified or off.
func checkModels(cfg Config, log *slog.Logger) (modelcrc.Result, error) {
	if !cfg.Verify {
		log.Warn("model check off (TIE_VERIFY=0): the model file is not compared with its check file")
		return modelcrc.Off, nil
	}
	state := modelcrc.Verified
	for _, path := range []string{cfg.ModelPath, cfg.PLEPath, cfg.DraftModel} {
		if path == "" {
			continue
		}
		t0 := time.Now()
		res, err := modelcrc.CheckFile(path)
		if err != nil {
			return "", fmt.Errorf("%w (TIE_VERIFY=0 starts without the check)", err)
		}
		if res == modelcrc.Unverified {
			log.Warn("model check: no check file, the model is not verified", "path", path, "check_file", path+modelcrc.Suffix)
			if path != cfg.DraftModel {
				state = modelcrc.Unverified
			}
			continue
		}
		log.Info("model check: verified", "path", path, "ms", time.Since(t0).Milliseconds())
	}
	return state, nil
}
