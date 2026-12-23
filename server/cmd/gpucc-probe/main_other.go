//go:build !(linux && amd64)

package main

func main() { println("gpucc-probe: Linux on x86-64 only") }
