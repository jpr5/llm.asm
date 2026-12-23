//go:build linux && amd64

// gpucc-probe: the proof on a card in confidential mode; see card.ProbeMain.
package main

import "llm-asm/server/internal/gpucc/card"

func main() { card.ProbeMain() }
