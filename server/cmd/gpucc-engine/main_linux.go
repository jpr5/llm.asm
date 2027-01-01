//go:build linux && amd64

// gpucc-engine runs TIE's GPU engine (tieops, scripts/gpu/ops_sm120.sh) on a
// card in confidential mode, which this program owns (docs/GPU-CC.md, "Go and
// the assembly worker"): for tests on a card, before the server does the same.
//
//	gpucc-engine tieops MODEL.gguf ids FILE N
//	gpucc-engine tieops MODEL.gguf bench 512 128 3
//	gpucc-engine move GB	(no engine: so much to the card, some of it back, and when the keys changed)
package main

import (
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"runtime/pprof"
	"strconv"
	"syscall"
	"time"

	"llm-asm/server/internal/gpucc/card"
)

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
	if gb, err := strconv.ParseUint(args[0], 10, 32); prog == "move" && err == nil {
		start = time.Now()
		say := func(moved uint64, changes int) {
			fmt.Fprintf(os.Stderr, "gpucc-engine: new keys, change %d, after %.1f GB and %v\n", changes, float64(moved)/1e9, time.Since(start).Round(time.Second))
		}
		err = c.Move(gb*1e9, say)
		fmt.Fprintf(os.Stderr, "gpucc-engine: %s, %d changes of the keys, %v\n", c, c.NewKeys(), time.Since(start).Round(time.Second))
		return err
	}
	cmd := exec.Command(prog, args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = os.Stdin, os.Stdout, os.Stderr
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-stop
		if cmd.Process != nil {
			cmd.Process.Kill()
		}
	}()
	if p := os.Getenv("TIE_CC_PROF"); p != "" { // a Go CPU profile
		if f, err := os.Create(p); err == nil && pprof.StartCPUProfile(f) == nil {
			defer pprof.StopCPUProfile()
		}
	}
	if n, _ := strconv.ParseUint(os.Getenv("TIE_CC_KEYS"), 10, 64); n > 0 { // new keys after so many bytes
		c.KeysAfter(n)
		defer func() { fmt.Fprintf(os.Stderr, "gpucc-engine: new keys %d times\n", c.NewKeys()) }()
	}
	clock := &timed{g: c}
	ended, err := c.Run(clock, cmd)
	fmt.Fprintf(os.Stderr, "gpucc-engine: %s\n", c)
	fmt.Fprintf(os.Stderr, "gpucc-engine: the engine's calls: %s\n", clock)
	if err == nil {
		err = ended
	}
	return err
}
