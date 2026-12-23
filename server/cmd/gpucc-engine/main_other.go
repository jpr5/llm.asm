//go:build !(linux && amd64)

package main

func main() { println("gpucc-engine: Linux on x86-64 only") }
