package main

import (
	_ "embed"
	"strings"
)

// exactVersion is the version of the exact-mode arithmetic (docs/EXACT.md,
// "Version"), which every build reads: 0.N, a count, until the final release and
// a whole number from it on; tests/exact/versions ties it
// to the golden suite.
//
//go:embed exact.version
var exactVersion string

func arithmeticVersion() string { return "tie-exact/" + strings.TrimSpace(exactVersion) }

// maxReceiptSeed: the seeds the server picks itself stay below 2^53, which
// every JSON reader keeps exactly.
const maxReceiptSeed = 1<<53 - 1
