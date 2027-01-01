package main

// NVIDIA's reference values and revocation answers for a GPU's report. Like
// Intel's collateral: from a file, or from NVIDIA when --fetch-certs asks for it.

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/nvrim"
	"llm-asm/server/internal/once"
)

// nvidiaFile is where verify --save keeps it, beside evidence.json.
const nvidiaFile = "nvidia.json"

func nvidiaFlag(fs *flag.FlagSet, p *string) {
	oneVar(fs, p, "nvidia-collateral", "a GPU's report: NVIDIA's reference values and revocation answers that --fetch-certs --save kept (default: "+nvidiaFile+" beside saved evidence)")
}

// Changed by a test, whose card and virtual TPM neither NVIDIA nor Google knows.
var (
	fetchNVIDIA   = nvrim.Fetch
	fetchGoogleCA = attest.FetchGoogleCA
)

// nvidia is what the report is held against: the file's, the one beside saved
// evidence, or NVIDIA's of now. nil: none, and warnings say so. One that was
// asked for and cannot be had is an error.
func nvidia(rep *attest.GPUReport, file, dir string, fetch bool, at time.Time) (*nvrim.Collateral, error) {
	if file != "" && fetch {
		return nil, fmt.Errorf("--nvidia-collateral and --fetch-certs: one of them, the file's or today's")
	}
	if rep == nil {
		if file != "" {
			return nil, fmt.Errorf("--nvidia-collateral: the evidence has no GPU report")
		}
		return nil, nil
	}
	if fetch {
		g, err := verify.ReadGPU(rep, at)
		if err != nil {
			return nil, fmt.Errorf("GPU report: %v", err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		return fetchNVIDIA(ctx, g)
	}
	if file == "" && dir != "" {
		if f := filepath.Join(dir, nvidiaFile); exists(f) {
			file = f
		}
	}
	if file == "" {
		return nil, nil
	}
	b, err := os.ReadFile(file)
	if err != nil {
		return nil, err
	}
	c := &nvrim.Collateral{}
	if err := once.Unmarshal(b, c); err != nil {
		return nil, fmt.Errorf("%s: %v", file, err)
	}
	return c, nil
}

// saveNVIDIA keeps c in dir; without one, a file of an earlier run goes.
func saveNVIDIA(dir string, c *nvrim.Collateral) error {
	f := filepath.Join(dir, nvidiaFile)
	if c == nil {
		if err := os.Remove(f); err != nil && !os.IsNotExist(err) {
			return err
		}
		return nil
	}
	return writeNVIDIA(f, c)
}

func writeNVIDIA(file string, c *nvrim.Collateral) error {
	b, err := json.Marshal(c)
	if err != nil {
		return err
	}
	return os.WriteFile(file, b, 0o644)
}
