//go:build !splitting

package main

import "errors"

// A tie without the module that runs one model on several machines (serve_split.go): --split says so and how to get one that has it.

const (
	splitBuilt  = false
	noSplitting = "built without splitting"
)

func (o *serveOptions) place() error   { return errors.ErrUnsupported }
func (o *serveOptions) code() error    { return errors.ErrUnsupported }
func (o *serveOptions) missing() error { return errors.ErrUnsupported }
