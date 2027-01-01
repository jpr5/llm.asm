//go:build !nosteer && gpu

package main

import (
	"llm-asm/server/internal/cards"
	"llm-asm/server/internal/steer"
)

// steerKinds are the models that this server's engines steer: a GPU container's.
func steerKinds() steer.Kinds { return steer.Some(cards.Families(cards.Steer)...) }
