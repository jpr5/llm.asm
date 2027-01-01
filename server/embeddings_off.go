//go:build noembeddings

package main

// A server without the module that makes vectors of texts and orders documents (-tags noembeddings; make EMBEDDINGS=0): /v1/embeddings
// and /v1/rerank are refused.

import "net/http"

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	s.fail(w, r, &apiError{http.StatusNotFound, "invalid_request_error", "not_supported", "", "this server was built without embeddings (make EMBEDDINGS=1)"})
}

func (s *Server) handleRerank(w http.ResponseWriter, r *http.Request) { s.handleEmbeddings(w, r) }
