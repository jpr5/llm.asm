//go:build !nofetch

package main

import "llm-asm/server/internal/access"

// diskFree is how many bytes a user may still write into the file system of dir.
func diskFree(dir string) (int64, error) { return access.Free(dir) }
