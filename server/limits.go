package main

import (
	"errors"
	"math"
)

// How large a request may be goes by the context: one is refused when its tokens don't fit, and not for its bytes before that.
// A token is four or five bytes of text on average; there is room for 16 bytes for each token of the context, 1 MiB at least and
// 16 MiB at most.  Every engine counts the same way (shared/limits.inc), so what a request can cost in memory and time stays in
// proportion to the context that the operator gives the model, whose KV cache is far larger than that.
const (
	leastRequest    = 1 << 20
	mostRequest     = 16 << 20
	requestPerToken = 16
)

// requestRoom is the largest payload that an engine with this context takes; given: --max-request, or 0.
func requestRoom(ctx uint32, given int64) int {
	return int(min(max(leastRequest, requestPerToken*int64(ctx), given), mostRequest))
}

// maxRequest is what the operator's TIE_MAX_BODY_BYTES asks of the engine: 0, nothing, when it asks for no more than every engine has.
func (c Config) maxRequest() int64 {
	if c.MaxBodyBytes <= leastRequest {
		return 0
	}
	return min(c.MaxBodyBytes, mostRequest)
}

// room is requestRoom of the engine that this comes from (engine.go says it at the start).
func (ri ReadyInfo) room() int { return max(leastRequest, ri.Room) }

// bodyMost is the largest body that is read: TIE_MAX_BODY_BYTES, or as much as the engine takes.
func (s *Server) bodyMost() int64 {
	if s.cfg.MaxBodyBytes > 0 {
		return s.cfg.MaxBodyBytes
	}
	return int64(s.eng.Info().room())
}

const leastValues = 32768

// valuesMost is how many JSON values a request's functions and its calls' arguments may have together, with what the rules read
// as JSON besides, and how many the contents of its messages: each costs far more memory than its text, and they're read before
// the request has its turn.  A value is a token of the prompt or more.
func (s *Server) valuesMost() int { return max(leastValues, int(s.eng.Info().MaxSeq)) }

// promptIDs is how many tokens the segments have at least, before their texts are looked at: a prompt of more than the engine
// takes is refused before it waits for its turn.
func promptIDs(segs []Segment) int {
	n := 0
	for _, s := range segs {
		if s.Kind == segTokens {
			n += len(s.Tokens)
		} else if s.Kind == segNamed {
			n++
		}
	}
	return n
}

// messagesMost is TIE_MAX_MESSAGES, or no limit but the body's.
func (s *Server) messagesMost() int {
	if s.cfg.MaxMessages > 0 {
		return s.cfg.MaxMessages
	}
	return math.MaxInt32
}

// promptTooLong: the engine refused a frame for its tokens, before it did anything with it.
func promptTooLong(err error) bool {
	var ee *EngineError
	return errors.As(err, &ee) && ee.Code == errPromptLen
}
