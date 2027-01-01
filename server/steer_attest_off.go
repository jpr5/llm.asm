//go:build nosteer && attest

package main

import "llm-asm/server/internal/attest"

func steerMeasured(_ *Config, files []attest.File) []attest.File { return files }

func steerEvidence(*Config, *attest.Evidence) {}
