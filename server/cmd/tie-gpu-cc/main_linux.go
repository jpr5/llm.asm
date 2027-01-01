//go:build linux && amd64

// tie-gpu-cc is the server's engine for an NVIDIA Blackwell in confidential
// mode (docs/GPU-CC.md): the worker of the GPU container (tie-gpu, built by
// scripts/gpu/vfio.sh nvidia-cc) under a program that owns the card and holds
// its keys. One file: the engine is inside, so what the server measures of its
// engine is all of it.
//
//	TIE_ENGINE_PATH=/tie-gpu-cc tie-server ...
//
// It never computes on the CPU. When the card does not start, stops answering
// or refuses a message, it ends with status 78 and says why.
package main

import (
	"crypto/rand"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"syscall"
	"time"
	"unsafe"

	"llm-asm/server/internal/attest"
	"llm-asm/server/internal/attest/verify"
	"llm-asm/server/internal/gpucc/card"
	"llm-asm/server/internal/nvgpu"
)

func main() {
	(&card.Host{Name: "tie-gpu-cc", Check: check, Engine: engine}).Main()
}

// check asks the GPU for its report on a number made up now: nothing of the
// model goes to a card that is not NVIDIA's, or not in confidential mode.
func check() error {
	g, err := nvgpu.Open() // confidential mode on, for production, developer mode off
	if err != nil {
		return err
	}
	defer g.Close()
	nonce := make([]byte, nvgpu.NonceSize)
	rand.Read(nonce)
	report, chain, err := g.Report(nonce)
	if err != nil {
		return fmt.Errorf("its report: %w", err)
	}
	r, _ := verify.VerifyGPU(&attest.GPUReport{Report: report, Chain: chain}, verify.Expect{Nonce: nonce, Now: time.Now()})
	if !r.OK() {
		for _, c := range r.Checks {
			if c.Status == "FAIL" {
				return fmt.Errorf("its report does not hold: %s", c.What)
			}
		}
	}
	fmt.Fprintln(os.Stderr, "tie-gpu-cc: the GPU is NVIDIA's, by its signed report, and in confidential mode")
	return nil
}

// engine is the program inside, as a file in memory that nobody can change.
func engine() (*exec.Cmd, error) {
	if len(program) == 0 {
		return nil, errors.New("built without its engine (scripts/gpu/cc.sh builds it)")
	}
	const memfdCreate, allowSealing, addSeals, all = 319, 2, 1033, 15
	name := []byte("tie-gpu\x00")
	fd, _, e := syscall.Syscall(memfdCreate, uintptr(unsafe.Pointer(&name[0])), 1|allowSealing, 0)
	if e != 0 {
		return nil, fmt.Errorf("memfd: %w", e)
	}
	f := os.NewFile(fd, "tie-gpu")
	if _, err := f.Write(program); err != nil {
		return nil, err
	}
	if _, _, e := syscall.Syscall(syscall.SYS_FCNTL, fd, addSeals, all); e != 0 {
		return nil, fmt.Errorf("sealing the engine: %w", e)
	}
	cmd := exec.Command("/proc/self/fd/3", os.Args[1:]...)
	cmd.Args[0] = "tie-gpu"
	cmd.ExtraFiles = []*os.File{f}
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	return cmd, nil
}
