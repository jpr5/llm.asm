//go:build !linux

package main

import "os"

// changeTime: a server attests on Linux only.
func changeTime(os.FileInfo) string { return "" }
