//go:build gpu || nodecide

package main

// A server that runs no Kev model: a GPU container's (-tags gpu), or one without decide (-tags nodecide). TIE_KEV_HEAD stops it
// at start, so nothing here is ever called.

import "net/http"

const kevBuilt = false

type KevHead struct{}

func (*KevHead) cards() []map[string]any { return nil }

func (*Server) loadKev(Config, func() error) error { return errNoKev }

func (*Server) answerSystemOne(http.ResponseWriter, *http.Request) {}
