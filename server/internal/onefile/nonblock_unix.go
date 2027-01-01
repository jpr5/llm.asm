//go:build unix

package onefile

import "syscall"

const nonblock = syscall.O_NONBLOCK
