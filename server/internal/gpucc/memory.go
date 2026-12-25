package gpucc

import (
	"encoding/binary"
	"errors"
)

// In confidential mode the CPU can't write the GPU's memory through its window
// on the PCI bus. Before there is a channel, the firmware does it: the CPU puts
// the bytes, encrypted, in shared memory, and asks. NVIDIA's driver makes its
// page tables this way.
//
// From NVIDIA's open kernel module, 595.112.07 (MIT): mem_mgr/mem_utils.c
// (_memmgrMemReadOrWriteWithGsp, _memmgrMemsetWithGsp) and ctrl2080internal.h.

// MemoryCommand is the command to the firmware, one of its own kind: it is sent
// with the handles of the driver's internal client and subdevice.
const MemoryCommand = 0x20800afa

// MemorySize is the length of the command's parameters.
const MemorySize = 96

const (
	inSystem = 1 // NVIDIA's numbers for where memory is
	inGPU    = 2
)

// MemoryKeys returns the keys for it, in the form of a copy channel's.
func (c *CardKeys) MemoryKeys() ([]byte, error) {
	if c.master == nil {
		return nil, errors.New("gpucc: the master key is gone")
	}
	b := make([]byte, KeysSize) // no IV and no mask to start with
	copy(b[12:], derive(c.master, "cpu_gsp_dma"))
	copy(b[56+12:], derive(c.master, "gsp_cpu_dma"))
	return b, nil
}

func memoryPlace(b []byte, at uint64, n int, where uint32) {
	binary.LittleEndian.PutUint64(b, at)
	binary.LittleEndian.PutUint64(b[8:], uint64(n))
	binary.LittleEndian.PutUint32(b[24:], where)
}

// MemoryWrite asks for n bytes, encrypted at the shared address and with this
// tag, to be written to the GPU's memory.
func MemoryWrite(gpu, shared uint64, n int, tag []byte) []byte {
	b := make([]byte, MemorySize)
	memoryPlace(b, shared, n, inSystem)
	copy(b[32:48], tag)
	memoryPlace(b[48:], gpu, n, inGPU)
	binary.LittleEndian.PutUint64(b[80:], uint64(n))
	return b
}

// MemoryRead asks for the other way. The tag is in the answer (MemoryTag).
func MemoryRead(gpu, shared uint64, n int) []byte {
	b := make([]byte, MemorySize)
	memoryPlace(b, gpu, n, inGPU)
	memoryPlace(b[48:], shared, n, inSystem)
	binary.LittleEndian.PutUint64(b[80:], uint64(n))
	return b
}

// MemoryTag is the tag in the answer to a read.
func MemoryTag(answer []byte) []byte { return answer[32:48] }

// MemoryFill asks for memory full of one 32-bit value. Nothing is encrypted but
// the message.
func MemoryFill(gpu uint64, n int, value uint32) []byte {
	b := make([]byte, MemorySize)
	memoryPlace(b[48:], gpu, n, inGPU)
	binary.LittleEndian.PutUint64(b[80:], uint64(n))
	binary.LittleEndian.PutUint32(b[88:], value)
	binary.LittleEndian.PutUint32(b[92:], 1)
	return b
}
