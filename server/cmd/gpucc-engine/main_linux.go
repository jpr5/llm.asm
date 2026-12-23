//go:build linux && amd64

// gpucc-engine runs TIE's GPU engine (tieops, scripts/gpu/ops_sm120.sh) on a
// card in confidential mode, which this program owns (docs/GPU-CC.md, "Go and
// the assembly worker"): for tests on a card, before the server does the same.
//
//	gpucc-engine tieops MODEL.gguf ids FILE N
//	gpucc-engine tieops MODEL.gguf bench 512 128 3
package main

import (
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"runtime"
	"runtime/pprof"
	"strconv"
	"syscall"
	"time"

	"llm-asm/server/internal/gpucc/card"
	"llm-asm/server/internal/gpucc/worker"
)

// arena: what the engine and the CPU both touch, 29 MiB on Blackwell, and room
// for the scores of a dump.
const arena = 256 << 20

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: gpucc-engine PROGRAM ARGUMENTS...")
		os.Exit(2)
	}
	runs, _ := strconv.Atoi(os.Getenv("TIE_CC_RUNS")) // so often, one after the other
	err := run(os.Args[1], os.Args[2:])
	for ; runs > 1 && err == nil; runs-- {
		err = run(os.Args[1], os.Args[2:])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "gpucc-engine:", err)
		if card.Refused(err) {
			fmt.Fprintln(os.Stderr, "gpucc-engine: the card's session is over: restart the machine")
			os.Exit(3)
		}
		os.Exit(1)
	}
}

func run(prog string, args []string) error {
	card.LaunchPatience = 10 * time.Second // a test: a launch that hangs is to end it soon
	start := time.Now()
	c, err := card.Open(func(f string, a ...any) { fmt.Fprintf(os.Stderr, "gpucc-engine: "+f+"\n", a...) })
	if err != nil {
		return err
	}
	defer c.Close()
	fmt.Fprintf(os.Stderr, "gpucc-engine: the card is ours after %v, %d shader units\n", time.Since(start).Round(time.Millisecond), c.SMs())
	b, err := worker.NewBlock(arena, c.SMs())
	if err != nil {
		return err
	}
	defer b.Close()
	cmd := exec.Command(prog, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	cmd.ExtraFiles, cmd.Env = []*os.File{b.File}, append(os.Environ(), "TIE_CC_FD=3")
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
	runtime.LockOSThread() // Pdeathsig is the thread's; and it waits by looking
	if err := cmd.Start(); err != nil {
		return err
	}
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-stop
		cmd.Process.Kill()
	}()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	var ended error
	gone := false
	if p := os.Getenv("TIE_CC_PROF"); p != "" { // a Go CPU profile
		if f, err := os.Create(p); err == nil && pprof.StartCPUProfile(f) == nil {
			defer pprof.StopCPUProfile()
		}
	}
	clock := &timed{g: c}
	err = b.Serve(clock, func() bool {
		if !gone {
			select {
			case ended = <-done:
				gone = true
			default:
			}
		}
		return gone
	})
	if !gone {
		ended = <-done
	}
	fmt.Fprintf(os.Stderr, "gpucc-engine: %s\n", c)
	fmt.Fprintf(os.Stderr, "gpucc-engine: the engine's calls: %s\n", clock)
	if err == nil && b.Short != nil {
		err = b.Short
	}
	if err == nil {
		err = ended
	}
	return err
}
