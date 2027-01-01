//go:build nostart

package main

// A tie without the module that starts a server in the cloud (-tags nostart; make CLOUD_START=0): start, list, stop and verify NAME say so.

import "errors"

var errNoStart = errors.New("this tie was built without start (make CLOUD_START=1)")

func cmdStart([]string) (bool, error) { return false, errNoStart }

func cmdList([]string) (bool, error) { return false, errNoStart }

func cmdStop([]string) (bool, error) { return false, errNoStart }

func verifyNamed(string, []string) (bool, error) { return false, errNoStart }

func showImages() error { return nil }
