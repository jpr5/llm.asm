package main

// Whose prompt a request brings (PROMPT_CACHE). A chat sends its whole history with every
// message; an engine that can (READY's feature word) keeps what the last request left on the
// GPU, and the next one of the same owner is read from where the two part. The answer is the
// same, byte for byte, only sooner, and that is the danger: whoever could make another one's
// prompt shorter to read could find out, by the time that an answer takes, how that one's
// prompt begins. So nothing is kept unless a request says whose it is, and what is kept is
// for the same owner alone. The owner is a digest of
//
//   - the token of the request
//   - its client certificate, where they are asked for
//   - its prompt_cache_key
//
// under a key that this process draws when it starts. A request that has no owner reads and leaves
// nothing: for it the engine does what it does for the first request after a start, and its
// answer doesn't mention the cache. An address is no owner: many people can share one.

import (
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"net/http"
	"strings"
)

// PROMPT_CACHE.
const (
	keepByKey   = "key"   // requests with the same prompt_cache_key (the default)
	keepByToken = "token" // and those without a key, all that have the same token
	keepOff     = "off"
)

const (
	// maxCacheKey: a prompt_cache_key's longest, in bytes.
	maxCacheKey = 512
	// minOpenKey: a server that asks for neither a token nor a certificate is everybody's, and so
	// would a key be that somebody else can guess: a shorter one counts as none there.
	minOpenKey = 32
)

var ownerSecret = func() []byte {
	k := make([]byte, 32)
	rand.Read(k)
	return k
}()

// ownerOf is whose prompt the request brings, or nil: nobody's, keep nothing.
func (s *Server) ownerOf(r *http.Request, key *string) (*[32]byte, *apiError) {
	k := ""
	if key != nil {
		k = *key
	}
	if len(k) > maxCacheKey {
		return nil, badRequest("prompt_cache_key", "invalid_value", "prompt_cache_key must be at most %d bytes", maxCacheKey)
	}
	if s.cfg.PromptCache == keepOff || k == "" && s.cfg.PromptCache != keepByToken || readsAnew(r) {
		return nil, nil
	}
	var cert []byte
	if r.TLS != nil && len(r.TLS.VerifiedChains) > 0 && len(r.TLS.VerifiedChains[0]) > 0 {
		cert = r.TLS.VerifiedChains[0][0].Raw
	}
	if s.cfg.APIKey == "" && cert == nil && len(k) < minOpenKey {
		return nil, nil
	}
	h := hmac.New(sha256.New, ownerSecret)
	for _, part := range [][]byte{[]byte(s.cfg.APIKey), cert, []byte(k)} { // (requireAPIKey: the request's token is this one)
		d := sha256.Sum256(part) // of one length each: no two lists of parts look the same
		h.Write(d[:])
	}
	var o [32]byte
	h.Sum(o[:0])
	return &o, nil
}

// readsAnew: the request wants its whole prompt read (scripts/tie replay, which checks an answer).
func readsAnew(r *http.Request) bool {
	for _, v := range r.Header.Values("Cache-Control") {
		for _, w := range strings.Split(v, ",") {
			if w = strings.ToLower(strings.TrimSpace(w)); w == "no-cache" || w == "no-store" {
				return true
			}
		}
	}
	return false
}
