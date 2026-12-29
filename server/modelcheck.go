package main

// The model check at start: the model file against its check file
// (MODEL_PATH.crc, internal/modelcrc), so a damaged or cut-short file stops
// the server before the engine loads it. A Qwen4 model's PLE table is part of
// the model and is checked with it; the draft model is checked the same way.
// No check file: the server starts, and the model is "unverified" (the
// log line, and asmllm_model_check in /metrics). TIE_VERIFY=0 skips it.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"slices"
	"sync"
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
			if path != cfg.DraftModel {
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
	sums, t0 := map[string][]byte{}, time.Now()
	var mu sync.Mutex
	var all sync.WaitGroup
	for _, path := range []string{cfg.ModelPath, cfg.PLEPath, cfg.DraftModel} {
		if path == "" {
			continue
		}
		all.Go(func() {
			f, err := os.Open(path)
			if err != nil {
				return
			}
			defer f.Close()
			h := sha256.New()
			if _, err := io.CopyBuffer(struct{ io.Writer }{h}, struct{ io.Reader }{f}, make([]byte, 1<<20)); err != nil {
				return
			}
			mu.Lock()
			defer mu.Unlock()
			sums[path] = h.Sum(nil)
		})
	}
	all.Wait()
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
		} `json:"model"`
	}
	if b, err := os.ReadFile(cfg.BuildManifest); err == nil {
		json.Unmarshal(b, &m)
	}
	switch path {
	case cfg.ModelPath:
		return []string{m.Model.SHA256, os.Getenv("MODEL_SHA256")}
	case cfg.PLEPath:
		return []string{m.Model.PLE.SHA256, os.Getenv("PLE_SHA256")}
	}
	return nil
}
