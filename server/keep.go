//go:build !nokept

package main

// Whose prompt a request brings (TIE_PROMPT_CACHE). A chat sends its whole history with every
// message; an engine that can (READY's feature word) keeps what the last request left on the
// GPU, and the next one of the same owner is read from where the two part. The answer is the
// same, byte for byte, only sooner, and that is the danger: whoever could make another one's
// prompt shorter to read could find out, by the time that an answer takes, how that one's
// prompt begins. So what is kept is for the same owner alone, a digest of
//
//   - the token of the request
//   - its client certificate, where they are asked for
//   - its prompt_cache_key
//   - unless that is one that nobody guesses: who sends it (clientOf): the address, or the certificate in its place, and what the
//     request says of its user, `user` and `safety_identifier`: names, which anybody can write, so they only part
//     further what the address has parted already
//
// So nobody tries out from another address what somebody has asked, his system prompt included. Those behind one address are
// one owner unless their requests name users or have keys. TIE_PROMPT_CACHE=token leaves the address and the users out: all who have
// the token can then find out how each other's prompts begin, by guessing.
//
// (With a prompt_cache_key a chat's next message goes on from any token, without one from a multiple of
// 128 alone: who has only the token has to guess so many at once to see anything of another one's prompt.)
//
// under a key that this process draws when it starts. TIE_PROMPT_CACHE=key keeps nothing without a key, off nothing at all. A
// request that has no owner reads and leaves nothing: for it the engine does what it does for the
// first request after a start, and its answer doesn't mention the cache.

import (
	"encoding/json"
	"net/http"
	"strings"
)

// minOpenKey: whoever guesses a key could try out what was asked with it: with a shorter one the address counts too.
const minOpenKey = 32

// keepDefault is TIE_PROMPT_CACHE without a setting.
const keepDefault = keepByClient

// keepWrong is what a server without the module (keep_off.go) says to a setting that wants it.
func keepWrong(Config) error { return nil }

// ownerOf is whose prompt the request brings, or nil: nobody's, keep nothing. users is what the request says of its user, as
// it stands in the body.
func (s *Server) ownerOf(r *http.Request, key *string, users ...json.RawMessage) (*[32]byte, *apiError) {
	k, e := cacheKey(key)
	if e != nil {
		return nil, e
	}
	mode := s.cfg.PromptCache
	if mode == keepOff || k == "" && mode != keepByClient && mode != keepByToken || readsAnew(r) {
		return nil, nil
	}
	cert := certOf(r)
	parts := []string{s.cfg.APIKey, string(cert), k} // (requireAPIKey: the request's token is this one)
	if open := s.cfg.APIKey == "" && cert == nil; len(k) < minOpenKey && (open || mode != keepByToken) {
		if open && mode != keepByClient && mode != keepByToken {
			return nil, nil
		}
		parts = append(parts, s.clientOf(r).String())
		for _, u := range users {
			if mode != keepByToken && string(u) != "null" {
				parts = append(parts, string(u))
			} else {
				parts = append(parts, "")
			}
		}
	}
	return digest(parts...), nil
}

// shareOf is the credential that the request came with: its token and client certificate, or on a server that asks for neither the
// client's address, whatever its prompt_cache_key. An engine that keeps several prompts gives each credential the same share of the
// places (TIE_PROMPT_CACHE_SHARES): who sends many keys pushes out no prompts but his own, and finds out nothing about the others.
func (s *Server) shareOf(r *http.Request) *[32]byte {
	cert, from := certOf(r), ""
	if s.cfg.APIKey == "" && cert == nil {
		from = s.clientOf(r).turn()
	}
	return digest("share", s.cfg.APIKey, string(cert), from)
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
