//go:build !nosteer && !gpu

package main

import "llm-asm/server/internal/steer"

// steerKinds are the models that this server's engines steer: a container's for CPUs.
func steerKinds() steer.Kinds { return steer.CPU }
