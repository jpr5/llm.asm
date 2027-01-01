//go:build attest && !nocvm

package main

import (
	"errors"
	"io/fs"
	"log/slog"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/nvgpu"
)

func gpuReports(gpu *nvgpu.GPU) func(nonce []byte) (*attest.GPUReport, error) {
	return func(nonce []byte) (*attest.GPUReport, error) {
		report, chain, err := gpu.Report(nonce)
		return &attest.GPUReport{Report: report, Chain: chain}, err
	}
}

var openGPU = nvgpu.Open // tests

// confidentialGPU is the machine's NVIDIA GPU if it is in confidential mode, for production: its report then goes with
// the CPU maker's. With any other GPU there is still a proof, of all but the GPU, and tie verify says that.
func confidentialGPU(log *slog.Logger) *nvgpu.GPU {
	gpu, err := openGPU()
	switch {
	case err == nil:
		log.Info("the GPU is in confidential mode: its own report goes with the proof")
		return gpu
	case !errors.Is(err, fs.ErrNotExist): // no NVIDIA GPU here, or none that this container was given
		log.Warn("the proof says nothing about the GPU", "why", err)
	}
	return nil
}
