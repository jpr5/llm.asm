//go:build !(linux && amd64)

package main

import "log"

func main() { log.Fatal("tie-gpu-cc is for Linux on x86-64") }
