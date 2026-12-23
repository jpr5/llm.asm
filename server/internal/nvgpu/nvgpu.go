// Package nvgpu has an NVIDIA GPU in confidential mode sign a report about
// itself. It asks NVIDIA's kernel driver through /dev/nvidiactl; no NVIDIA
// library is involved. The structures and numbers are from NVIDIA's open
// kernel modules (MIT licence, licenses/notices/nvidia-open.txt), version
// 595.112.07: ctrlcb33.h, nvos.h, ctrl0000gpu.h.
//
// NVIDIA's driver gets the report in the session it made with the GPU at its
// start, the one that the keys of all encrypted channels come from.
package nvgpu

import (
	"encoding/binary"
	"errors"
	"fmt"
)

const (
	escCardInfo = 0xd20046c8 // NV_ESC_CARD_INFO, 64 entries of 72 bytes
	escRegister = 0xc00446c9 // NV_ESC_REGISTER_FD
	escControl  = 0xc020462a // NV_ESC_RM_CONTROL, NVOS54
	escAlloc    = 0xc020462b // NV_ESC_RM_ALLOC, NVOS64

	classRoot      = 0x41
	classDevice    = 0x80
	classSubdevice = 0x2080
	classConf      = 0xcb33 // NV_CONFIDENTIAL_COMPUTE

	cmdGPUInfo      = 0x205      // NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
	cmdCapabilities = 0xcb330101 // SYSTEM_GET_CAPABILITIES
	cmdCertificate  = 0xcb330109 // GET_GPU_CERTIFICATE
	cmdReport       = 0xcb33010a // GET_GPU_ATTESTATION_REPORT

	NonceSize = 32

	// GET_GPU_CERTIFICATE: {u32 subdevice, chain[4096], u32, attestation
	// chain[5120], u32}
	certChain     = 4 + 4096 + 4
	certChainMax  = 5120
	certChainSize = certChain + certChainMax
	certSize      = certChainSize + 4

	// GET_GPU_ATTESTATION_REPORT: {u32 subdevice, nonce[32], report[8192],
	// u32, bool, CEC report[4096], u32}
	reportNonce = 4
	reportData  = 4 + NonceSize
	reportMax   = 8192
	reportLen   = reportData + reportMax
	reportSize  = 12336

	arenaSize = 1 << 16
)

// GPU is the machine's one NVIDIA GPU.
type GPU struct {
	arena           []byte // what the driver reads and writes: memory Go does not move
	ctl, dev        int
	root, sub, conf uint32

	io system
}

// system is what reaches the machine; the test has a driver of its own.
type system interface {
	open(path string) (int, error)
	close(fd int)
	ioctl(fd int, req uint32, arg []byte) error
	memory(n int) ([]byte, error)
	release([]byte)
	addr([]byte) uint64
}

func p32(b []byte, o int, v uint32) { binary.LittleEndian.PutUint32(b[o:], v) }
func p64(b []byte, o int, v uint64) { binary.LittleEndian.PutUint64(b[o:], v) }
func g32(b []byte, o int) uint32    { return binary.LittleEndian.Uint32(b[o:]) }

func (g *GPU) params(n int) []byte {
	b := g.arena[4096 : 4096+n]
	clear(b)
	return b
}

func status(what string, err error, s uint32) error {
	if err != nil {
		return fmt.Errorf("%s: %w", what, err)
	}
	if s != 0 {
		return fmt.Errorf("%s: NVIDIA's driver answers %#x", what, s)
	}
	return nil
}

func (g *GPU) alloc(parent, class uint32, params []byte) (uint32, error) {
	b := g.arena[:32]
	clear(b)
	p32(b, 0, g.root)
	p32(b, 4, parent)
	p32(b, 12, class)
	if params != nil {
		p64(b, 16, g.io.addr(params))
		p32(b, 24, uint32(len(params)))
	}
	err := g.io.ioctl(g.ctl, escAlloc, b)
	return g32(b, 8), status(fmt.Sprintf("class %#x", class), err, g32(b, 28))
}

func (g *GPU) control(object, cmd uint32, params []byte) error {
	b := g.arena[:32]
	clear(b)
	p32(b, 0, g.root)
	p32(b, 4, object)
	p32(b, 8, cmd)
	p64(b, 16, g.io.addr(params))
	p32(b, 24, uint32(len(params)))
	err := g.io.ioctl(g.ctl, escControl, b)
	return status(fmt.Sprintf("control %#x", cmd), err, g32(b, 28))
}

func open(io system) (g *GPU, err error) {
	g = &GPU{io: io, ctl: -1, dev: -1}
	defer func() {
		if err != nil {
			g.Close()
			g = nil
		}
	}()
	if g.arena, err = io.memory(arenaSize); err != nil {
		return
	}
	if g.ctl, err = io.open("/dev/nvidiactl"); err != nil {
		return
	}
	if g.root, err = g.alloc(0, classRoot, nil); err != nil {
		return
	}
	cards := g.params(72 * 64)
	if err = status("list the GPUs", io.ioctl(g.ctl, escCardInfo, cards), 0); err != nil {
		return
	}
	var id, minor uint32
	n := 0
	for i := 0; i < 64; i++ {
		if c := cards[72*i:]; c[0] != 0 {
			id, minor = g32(c, 16), g32(c, 56)
			n++
		}
	}
	if n != 1 {
		return g, fmt.Errorf("%d NVIDIA GPUs, and this evidence is for exactly one", n)
	}
	if g.dev, err = io.open(fmt.Sprintf("/dev/nvidia%d", minor)); err != nil {
		return
	}
	b := g.params(4)
	p32(b, 0, uint32(g.ctl))
	if err = status("register", io.ioctl(g.dev, escRegister, b), 0); err != nil {
		return
	}
	b = g.params(32)
	p32(b, 0, id)
	if err = g.control(g.root, cmdGPUInfo, b); err != nil {
		return
	}
	inst := g32(b, 8)
	b = g.params(56)
	p32(b, 0, inst)
	p32(b, 4, g.root)
	device, err := g.alloc(g.root, classDevice, b)
	if err != nil {
		return
	}
	if g.sub, err = g.alloc(device, classSubdevice, g.params(4)); err != nil {
		return
	}
	b = g.params(4)
	p32(b, 0, g.root)
	if g.conf, err = g.alloc(g.root, classConf, b); err != nil {
		return
	}
	return g, g.confidential()
}

// confidential: the driver says that the GPU is in confidential mode, for
// production, with developer mode off. The GPU's report does not say it.
func (g *GPU) confidential() error {
	b := g.params(6) // {CPU, GPU, environment, feature, developer mode, multi-GPU}
	if err := g.control(g.conf, cmdCapabilities, b); err != nil {
		return err
	}
	switch {
	case b[3] != 2:
		return errors.New("the GPU is not in confidential mode")
	case b[4] != 0:
		return errors.New("the GPU is in developer mode: its memory can be read from outside")
	case b[2] != 2:
		return errors.New("the GPU's confidential mode is not the one for production")
	}
	return nil
}

// Report has the GPU sign for the nonce: the report, and the certificates
// (PEM) of the key that signed it, up to NVIDIA's root. It asks again whether
// confidential mode is on.
//
// A failure is not harmless: the driver then ends confidential mode for the
// GPU until the next boot.
func (g *GPU) Report(nonce []byte) (report []byte, chain string, err error) {
	if len(nonce) != NonceSize {
		return nil, "", fmt.Errorf("a nonce of %d bytes, not %d", len(nonce), NonceSize)
	}
	if err := g.confidential(); err != nil {
		return nil, "", err
	}
	b := g.params(reportSize)
	p32(b, 0, g.sub)
	copy(b[reportNonce:], nonce)
	if err := g.control(g.conf, cmdReport, b); err != nil {
		return nil, "", err
	}
	n := g32(b, reportLen)
	if n == 0 || n > reportMax {
		return nil, "", fmt.Errorf("a report of %d bytes", n)
	}
	report = append(report, b[reportData:reportData+int(n)]...)

	b = g.params(certSize)
	p32(b, 0, g.sub)
	if err := g.control(g.conf, cmdCertificate, b); err != nil {
		return nil, "", err
	}
	if n = g32(b, certChainSize); n == 0 || n > certChainMax {
		return nil, "", fmt.Errorf("certificates of %d bytes", n)
	}
	return report, string(b[certChain : certChain+int(n)]), nil
}

// Close gives the driver everything back.
func (g *GPU) Close() {
	for _, fd := range []int{g.dev, g.ctl} {
		if fd >= 0 {
			g.io.close(fd)
		}
	}
	if g.arena != nil {
		g.io.release(g.arena)
	}
	g.dev, g.ctl, g.arena = -1, -1, nil
}
