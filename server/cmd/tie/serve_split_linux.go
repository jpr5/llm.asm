//go:build splitting

package main

import (
	"bufio"
	"io"
	"os"
	"os/signal"
	"syscall"
	"unsafe"
)

// readHidden reads a line that the terminal doesn't show.
func readHidden(tty *os.File) (string, error) {
	var was syscall.Termios
	mode := func(call uintptr, t *syscall.Termios) error {
		if _, _, e := syscall.Syscall(syscall.SYS_IOCTL, tty.Fd(), call, uintptr(unsafe.Pointer(t))); e != 0 {
			return e
		}
		return nil
	}
	if err := mode(syscall.TCGETS, &was); err != nil {
		return "", err
	}
	quiet := was
	quiet.Lflag &^= syscall.ECHO
	quiet.Lflag |= syscall.ICANON | syscall.ISIG
	stop := make(chan os.Signal, 1)
	signal.Notify(stop, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(stop)
	if err := mode(syscall.TCSETS, &quiet); err != nil {
		return "", err
	}
	defer mode(syscall.TCSETS, &was)
	type read struct {
		line string
		err  error
	}
	got := make(chan read, 1)
	go func() {
		s, err := bufio.NewReader(io.LimitReader(tty, 4096)).ReadString('\n')
		got <- read{s, err}
	}()
	select {
	case r := <-got:
		return r.line, r.err
	case <-stop:
		mode(syscall.TCSETS, &was)
		os.Exit(130)
		return "", nil
	}
}
