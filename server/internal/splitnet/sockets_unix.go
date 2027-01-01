//go:build unix

package splitnet

import (
	"net"
	"os"
	"syscall"
)

// sockets: a UNIX socket for each line, whose other end is the engine's, and what carries the bytes between them.
func (g *Group) sockets() error {
	var start []func()
	for q, c := range g.lines {
		if c == nil {
			continue
		}
		syscall.ForkLock.RLock()
		fd, err := syscall.Socketpair(syscall.AF_UNIX, syscall.SOCK_STREAM, 0)
		if err == nil {
			syscall.CloseOnExec(fd[0])
			syscall.CloseOnExec(fd[1])
		}
		syscall.ForkLock.RUnlock()
		if err != nil {
			return os.NewSyscallError("socketpair", err)
		}
		g.files = append(g.files, os.NewFile(uintptr(fd[1]), "split-engine"))
		f := os.NewFile(uintptr(fd[0]), "split")
		u, err := net.FileConn(f) // (its own descriptor, and one that a goroutine can wait for)
		f.Close()
		if err != nil {
			return err
		}
		g.ours = append(g.ours, u)
		start = append(start, func() {
			go g.copyAll(c, u, q, true)
			go g.copyAll(u, c, q, false)
		})
	}
	for _, f := range start { // when all are there: a line that ends closes all of them
		f()
	}
	return nil
}
