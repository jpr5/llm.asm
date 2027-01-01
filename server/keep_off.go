//go:build nokept

package main

// A server without the module that keeps the start of a prompt for the next one of the same client (-tags nokept; make KEPT=0): no request has an
// owner, its prompt is read whole, and a setting that wants more ends the start.

import (
	"encoding/json"
	"errors"
	"net/http"
)

const keepDefault = keepOff

func keepWrong(c Config) error {
	if c.PromptCache != keepOff || c.PromptCacheShares != 0 || c.PromptCacheMemory != keepAuto {
		return errors.New("TIE_PROMPT_CACHE (-prompt-cache) must be off, and nothing is shared: this server was built without kept prompts (make KEPT=1)")
	}
	return nil
}

func (s *Server) ownerOf(_ *http.Request, key *string, _ ...json.RawMessage) (*[32]byte, *apiError) {
	_, e := cacheKey(key)
	return nil, e
}

func (s *Server) shareOf(*http.Request) *[32]byte { return nil }
