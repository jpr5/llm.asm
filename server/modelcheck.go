package main

// The model check at start: the model file against its check file
// (TIE_MODEL_PATH.crc, internal/modelcrc), so a damaged or cut-short file stops
// the server before the engine loads it. A Qwen4 model's PLE table is part of
// the model and is checked with it, as is every file of a model in several;
// the draft model is checked the same way.
// No check file: the server starts, and the model is "unverified" (the
// log line, and asmllm_model_check in /metrics). TIE_VERIFY=0 skips it.

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"slices"
	"strings"
	"time"

	"llm-asm/server/internal/modelcrc"
	"llm-asm/server/internal/modelparts"
	"llm-asm/server/internal/settings"
)

// checkModels returns the state of the model's files (the draft model's, if
// any, must pass too): verified (every file of the model), unverified or off.
func checkModels(cfg Config, log *slog.Logger) (modelcrc.Result, error) {
	if !cfg.Verify {
		log.Warn("model check off (TIE_VERIFY=0): the model file is not compared with its check file")
		return modelcrc.Off, nil
	}
	state := modelcrc.Verified
	own := append(modelparts.There(cfg.partsOf(cfg.ModelPath)), cfg.PLEPath, cfg.MTPPath)
	for _, path := range cfg.allFiles() {
		if sum := cfg.sums[path]; sum != nil && slices.Contains(pinnedSums(cfg, path), hex.EncodeToString(sum)) {
			log.Info("model check: verified", "path", path, "by", "its sha256")
			continue
		}
		t0 := time.Now()
		res, err := modelcrc.CheckFile(path)
		if err != nil {
			return "", fmt.Errorf("%w (TIE_VERIFY=0 starts without the check)", err)
		}
		if res == modelcrc.Unverified {
			log.Warn("model check: no check file, the model is not verified", "path", path, "check_file", path+modelcrc.Suffix)
			if slices.Contains(own, path) { // (the draft model can be the same file)
				state = modelcrc.Unverified
			}
			continue
		}
		log.Info("model check: verified", "path", path, "ms", time.Since(t0).Milliseconds())
	}
	return state, nil
}

// sumModels hashes the model's files for a start that attests, before the check: a file whose sha256 is
// the one that the image's manifest or its settings name isn't read a second time for its check file.
// A file that can't be read is left out here; the check or the measurement says what is wrong with it.
func sumModels(cfg Config, log *slog.Logger) map[string][]byte {
	t0 := time.Now()
	sums, _ := modelparts.Read(cfg.allFiles())
	log.Info("model hashed for the proof", "ms", time.Since(t0).Milliseconds())
	return sums
}

// pinnedSums: the sha256 that a file of the model has to have, by the image's build manifest or by its settings.
func pinnedSums(cfg Config, path string) []string {
	var m struct {
		Model struct {
			SHA256 string `json:"sha256"`
			PLE    struct {
				SHA256 string `json:"sha256"`
			} `json:"ple"`
			MTP struct {
				SHA256 string `json:"sha256"`
			} `json:"mtp"`
		} `json:"model"`
	}
	if b, err := os.ReadFile(cfg.BuildManifest); err == nil {
		json.Unmarshal(b, &m)
	}
	if sums := strings.Fields(settings.Get("TIE_MODEL_SHA256")); len(sums) > 1 { // of a model in several files, each its own
		if i := slices.Index(modelparts.Names(cfg.ModelPath), path); i >= 0 && i < len(sums) {
			return []string{sums[i]}
		}
	}
	switch path {
	case cfg.ModelPath:
		return []string{m.Model.SHA256, settings.Get("TIE_MODEL_SHA256")}
	case cfg.PLEPath:
		return []string{m.Model.PLE.SHA256, settings.Get("TIE_PLE_SHA256")}
	case cfg.MTPPath:
		return []string{m.Model.MTP.SHA256, settings.Get("TIE_MTP_SHA256")}
	}
	return nil
}
