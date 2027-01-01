//go:build splitting && !linux

package main

import (
	"errors"
	"os"
)

func readHidden(*os.File) (string, error) { return "", errors.ErrUnsupported }
