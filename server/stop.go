package main

// Stop texts: OpenAI's stop on /v1/chat/completions, a text or a list of up to
// four.  The answer ends before the first of them that is whole, with
// finish_reason "stop", and the engine is told at once.  In a stream nothing goes
// out that may still become a part of one.
//
// They are looked for in message.content alone, byte by byte, so it makes no
// difference where the tokens' borders are: the first text to be whole counts,
// and of several that end at the same byte the longest.  The no-OS images do the
// same (platform/api.asm and .s: stop_look), on the same cases
// (tests/stop/cases.json).

import (
	"encoding/json"
	"errors"
	"strings"
)

const (
	maxStops     = 4
	maxStopBytes = 256
)

// errStopText ends a request at a stop text: the callback's answer to the engine.
var errStopText = errors.New("the answer has reached a stop text")

// parseStop -> the request's stop texts, or nil.  U+FFFD stands for bytes that are no
// text, in the request as in an answer, so a stop text can't have it.
func parseStop(raw json.RawMessage) ([]string, *apiError) {
	if isNullOrEmpty(raw) {
		return nil, nil
	}
	var list []string
	var one string
	ok := true
	if json.Unmarshal(raw, &one) == nil {
		list = []string{one}
	} else {
		ok = json.Unmarshal(raw, &list) == nil && len(list) <= maxStops
	}
	for _, s := range list {
		ok = ok && s != "" && len(s) <= maxStopBytes && !strings.Contains(s, "\uFFFD")
	}
	if !ok {
		return nil, badRequest("stop", "invalid_value", "stop must be a text or a list of up to %d texts, each of 1 to %d bytes and without U+FFFD", maxStops, maxStopBytes)
	}
	return list, nil
}

// stopRun follows one answer's text; nil: the request has no stop texts.
type stopRun struct {
	texts     []string
	held      []byte // may be the beginning of a stop text
	hit       string // the one that ended the answer
	got, gone int    // bytes of the text so far, and those that push and rest gave back
}

func newStopRun(texts []string) *stopRun {
	if len(texts) == 0 {
		return nil
	}
	return &stopRun{texts: texts}
}

// push takes the text's next bytes and gives what can go out.
func (s *stopRun) push(b []byte) []byte {
	if s == nil {
		return b
	}
	if s.hit != "" {
		return nil
	}
	n := len(s.held)
	s.held = append(s.held, b...)
	s.got += len(b)
	for end := n + 1; end <= len(s.held); end++ {
		for _, t := range s.texts {
			if len(t) > len(s.hit) && len(t) <= end && string(s.held[end-len(t):end]) == t {
				s.hit = t
			}
		}
		if s.hit != "" {
			return s.free(end - len(s.hit))
		}
	}
	keep := 0
	for _, t := range s.texts {
		for k := min(len(t)-1, len(s.held)); k > keep; k-- {
			if t[:k] == string(s.held[len(s.held)-k:]) {
				keep = k
			}
		}
	}
	return s.free(len(s.held) - keep)
}

func (s *stopRun) free(n int) []byte {
	out := s.held[:n:n]
	s.held = s.held[n:]
	s.gone += n
	return out
}

// rest: the answer has ended by itself, and what was held is its text.
func (s *stopRun) rest() []byte {
	if s == nil || s.hit != "" {
		return nil
	}
	return s.free(len(s.held))
}

// err is what the engine's callback returns: errStopText once the answer is over.
func (s *stopRun) err() error {
	if s != nil && s.hit != "" {
		return errStopText
	}
	return nil
}

// stopText: an answer that a stop text ended is a whole one, and not a cancelled one.  It counts the
// tokens up to the one that completed the stop text, whatever the engine had begun after it.
func (p *parsedChat) stopText(done *Done, err error) {
	if err == nil && p.stop.err() != nil {
		done.Stop, done.NGen = stopEOS, p.sent
	}
}
