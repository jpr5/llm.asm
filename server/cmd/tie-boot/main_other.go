//go:build !linux

package main

import "log"

func main() { log.Fatal("tie-boot is the first program of a Linux system image") }
