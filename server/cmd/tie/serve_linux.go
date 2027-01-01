package main

import "syscall"

// childOf: the server is a group of its own, so that Ctrl-C comes to it once, and it ends when this program does.
func childOf() *syscall.SysProcAttr {
	return &syscall.SysProcAttr{Setpgid: true, Pdeathsig: syscall.SIGTERM}
}
