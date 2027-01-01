//go:build !nosteer && attest

package main

import (
	"encoding/json"

	"llm-asm/server/internal/attest"
)

// steerMeasured puts what steers the model behind the files that are measured.
func steerMeasured(cfg *Config, files []attest.File) []attest.File {
	if s := cfg.steerInfo(); s != nil {
		files = append(files, attest.File{Name: attest.SteerEvent, Path: cfg.SteerPath, Digest: s.Digest()})
	} else if l := cfg.steerList(); l != nil {
		files = append(files, attest.File{Name: attest.SteerEvent, Path: cfg.SteerDir, Digest: l.Digest()})
	}
	return files
}

// steerEvidence says it in the evidence.
func steerEvidence(cfg *Config, ev *attest.Evidence) {
	if i := cfg.steerInfo(); i != nil {
		ev.Steering, _ = json.Marshal(i) // (texts and numbers that were read from JSON's own forms)
	}
	if l := cfg.steerList(); l != nil {
		ev.SteeringFiles, _ = json.Marshal(l)
	}
}
