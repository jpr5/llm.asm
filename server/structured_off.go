//go:build nostructured

package main

// A server without the module that writes answers in JSON (-tags nostructured; make STRUCTURED=0): a request that asks for one is refused.

import (
	"encoding/json"
	"net/http"
)

func parseResponseFormat(raw json.RawMessage) (*Grammar, *apiError) {
	var rf responseFormat
	if isNullOrEmpty(raw) || json.Unmarshal(raw, &rf) == nil && rf.Type == "text" {
		return nil, nil
	}
	return nil, badRequest("response_format", "unsupported_parameter", "response_format must be text: built without structured output (make STRUCTURED=1)")
}

// schemaError: an engine without the module says so of a program for tools, too.
func schemaError(msg string) *apiError {
	return &apiError{http.StatusBadRequest, "invalid_request_error", "unsupported_parameter", "", msg}
}
