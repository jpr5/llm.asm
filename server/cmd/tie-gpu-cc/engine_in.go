//go:build linux && amd64 && ccengine

package main

import _ "embed"

//go:embed tie-gpu
var program []byte
