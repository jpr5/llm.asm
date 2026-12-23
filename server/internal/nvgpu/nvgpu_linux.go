package nvgpu

import (
	"fmt"
	"syscall"
	"unsafe"
)

// Open finds the machine's GPU and refuses one that is not in confidential
// mode. An ordinary user may do it, where /dev/nvidiactl and /dev/nvidia0 are
// open to that user, as NVIDIA's tools make them.
func Open() (*GPU, error) { return open(linux{}) }

type linux struct{}

func (linux) open(path string) (int, error) {
	fd, err := syscall.Open(path, syscall.O_RDWR|syscall.O_CLOEXEC, 0)
	if err != nil {
		return -1, fmt.Errorf("%s: %w", path, err)
	}
	return fd, nil
}

func (linux) close(fd int) { syscall.Close(fd) }

func (linux) ioctl(fd int, req uint32, arg []byte) error {
	_, _, e := syscall.Syscall(syscall.SYS_IOCTL, uintptr(fd), uintptr(req), uintptr(unsafe.Pointer(&arg[0])))
	if e != 0 {
		return e
	}
	return nil
}

func (linux) memory(n int) ([]byte, error) {
	return syscall.Mmap(-1, 0, n, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_PRIVATE|syscall.MAP_ANON)
}

func (linux) release(b []byte) { syscall.Munmap(b) }

func (linux) addr(b []byte) uint64 { return uint64(uintptr(unsafe.Pointer(&b[0]))) }
