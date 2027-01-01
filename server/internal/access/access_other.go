//go:build !unix

// Package access gives a file that takes another one's place no more readers than that one has.
package access

import "os"

// Like: here a new file gets its folder's rights.
func Like(*os.File, string) error { return nil }
