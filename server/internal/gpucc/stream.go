package gpucc

import (
	"encoding/binary"
	"errors"
)

// Method addresses: facts about the hardware, read from NVIDIA's published
// headers (clcba2.h, clc8b5.h, clc56f.h; MIT licence, licenses/notices).
const (
	subHost    = 0
	subCompute = 1
	subSec     = 1 // any: the security engine's channel has one engine
	subCopy    = 4

	ClassSec     = 0xcba2
	ClassCopy    = 0xcab5
	ClassCompute = 0xcec0

	secSrcHi, secSrcLo   = 0x400, 0x404
	secDstHi, secDstLo   = 0x408, 0x40c
	secSize              = 0x410
	secTagHi, secTagLo   = 0x414, 0x418
	secSignHi, secSignLo = 0x41c, 0x420
	secSemHi, secSemLo   = 0x440, 0x444
	secSemPayload        = 0x448
	secSemRelease        = 0x450
	secExecute           = 0x470

	// SecMax is the most one decryption of the security engine takes.
	SecMax = 2 << 20

	copySemaphore  = 0x240
	copyLaunch     = 0x300
	copyInHi       = 0x400
	copyLength     = 0x418
	copyMode       = 0x500
	copyDecryptTag = 0x514
	copyEncryptTag = 0x530

	// not pipelined, flushed to system memory, both sides linear, no
	// compression state
	launchCommon  = 2 | 1<<2 | 1<<7 | 1<<8 | 1<<26
	launchSecure  = 1 << 20
	launchOutside = 2 << 20             // both sides in shared memory
	launchSet     = 1<<2 | 1<<3 | 1<<26 // no copy: one word written, flushed
	launchInc     = launchSet | 6<<14 | 1<<18 | 1<<19

	hostSemaphore = 0x5c
	semRelease    = 1 | 1<<20 | 1<<24 // after idle, 64-bit
	semAcquireGEQ = 3 | 1<<24
)

// Stream is a pushbuffer being written.
type Stream struct{ B []byte }

func (s *Stream) word(v uint32) { s.B = binary.LittleEndian.AppendUint32(s.B, v) }

// Methods writes consecutive methods from addr on.
func (s *Stream) Methods(sub, addr uint32, data ...uint32) {
	s.word(1<<29 | uint32(len(data))<<16 | sub<<13 | addr>>2)
	for _, d := range data {
		s.word(d)
	}
}

func hi(a uint64) uint32 { return uint32(a >> 32) }
func lo(a uint64) uint32 { return uint32(a) }

// GPEntry is the queue entry that runs n bytes of pushbuffer at va.
func GPEntry(va uint64, n int) uint64 {
	return va&(1<<40-1) | uint64(n>>2)<<42
}

// signed writes one operation of the security engine, a method at a time, and
// signs it. sign is where the signature goes, in shared memory at signVA.
func (s *Stream) signed(k *Keys, sign []byte, ops [][2]uint32) error {
	m := make([]byte, 0, 8*len(ops))
	for _, o := range ops {
		s.Methods(subSec, o[0], o[1])
		m = binary.LittleEndian.AppendUint32(m, o[0])
		m = binary.LittleEndian.AppendUint32(m, o[1])
	}
	t, err := k.sign(m)
	copy(sign, t)
	return err
}

var errAlign = errors.New("gpucc: not aligned")

// SecDecrypt makes the security engine decrypt n bytes at src (shared) to dst
// (protected), if the tag at tagVA and the signature at signVA fit. All
// addresses are multiples of 16.
func (s *Stream) SecDecrypt(k *Keys, dst, src uint64, n int, tagVA, signVA uint64, sign []byte) error {
	if (dst|src|tagVA|signVA|uint64(n))&15 != 0 || n <= 0 || n > SecMax {
		return errAlign
	}
	return s.signed(k, sign, [][2]uint32{
		{secSrcHi, hi(src)}, {secSrcLo, lo(src)},
		{secDstHi, hi(dst)}, {secDstLo, lo(dst)},
		{secSize, uint32(n)},
		{secTagHi, hi(tagVA)}, {secTagLo, lo(tagVA)},
		{secSignHi, hi(signVA)}, {secSignLo, lo(signVA)},
		{secExecute, 0}, // flushed
	})
}

// SecRelease makes the security engine write v to va, in shared or protected
// memory, once what came before is done.
func (s *Stream) SecRelease(k *Keys, va uint64, v uint32, signVA uint64, sign []byte) error {
	if va&3 != 0 || signVA&15 != 0 {
		return errAlign
	}
	return s.signed(k, sign, [][2]uint32{
		{secSignHi, hi(signVA)}, {secSignLo, lo(signVA)},
		{secSemHi, hi(va)}, {secSemLo, lo(va)},
		{secSemPayload, v},
		{secSemRelease, 0},
	})
}

func (s *Stream) copy(dst, src uint64, n int, how uint32) {
	s.Methods(subCopy, copyInHi, hi(src), lo(src), hi(dst), lo(dst))
	s.Methods(subCopy, copyLength, uint32(n))
	s.Methods(subCopy, copyLaunch, launchCommon|how)
}

// CopyIn makes the copy engine decrypt n bytes from src (shared) to dst
// (protected).
func (s *Stream) CopyIn(dst, src uint64, n int, tagVA uint64) {
	s.Methods(subCopy, copyMode, 1)
	s.Methods(subCopy, copyDecryptTag, hi(tagVA), lo(tagVA))
	s.copy(dst, src, n, launchSecure)
}

// CopyOut makes the copy engine encrypt n bytes from src (protected) to dst
// (shared), with the tag at tagVA. It also writes the IV it used, to ivVA;
// Open counts for itself and does not read it.
func (s *Stream) CopyOut(dst, src uint64, n int, tagVA, ivVA uint64) {
	s.Methods(subCopy, copyMode, 0)
	s.Methods(subCopy, copyEncryptTag, hi(tagVA), lo(tagVA), hi(ivVA), lo(ivVA))
	s.copy(dst, src, n, launchSecure)
}

// CopyShared copies between two places in shared memory: how a copy engine
// says that it is done, with a value the CPU left there.
func (s *Stream) CopyShared(dst, src uint64, n int) { s.copy(dst, src, n, launchOutside) }

// CopyInside copies between two places in protected memory, in the clear: any
// address, any length.
func (s *Stream) CopyInside(dst, src uint64, n int) { s.copy(dst, src, n, 0) }

// CopySet makes the copy engine write v to va, in protected memory or to the
// doorbell, once its copies before that are done.
func (s *Stream) CopySet(va uint64, v uint32) {
	s.Methods(subCopy, copySemaphore, hi(va), lo(va), v)
	s.Methods(subCopy, copyLaunch, launchSet)
}

// CopyInc makes the copy engine add 1 to the word at va; from last it goes
// back to 0.
func (s *Stream) CopyInc(va uint64, last uint32) {
	s.Methods(subCopy, copySemaphore, hi(va), lo(va), last)
	s.Methods(subCopy, copyLaunch, launchInc)
}

// Release and Wait: a channel's own semaphores, 64-bit, in protected memory.
func (s *Stream) Release(va, v uint64) {
	s.Methods(subHost, hostSemaphore, lo(va), hi(va), lo(v), hi(v), semRelease)
}

func (s *Stream) Wait(va, v uint64) {
	s.Methods(subHost, hostSemaphore, lo(va), hi(va), lo(v), hi(v), semAcquireGEQ)
}

// Object binds a class to the channel's copy or compute engine.
func (s *Stream) Object(class uint32) {
	sub := uint32(subCompute)
	if class == ClassCopy {
		sub = subCopy
	}
	s.Methods(sub, 0, class)
}

// ComputeSetup: the address windows and the local memory at lmem (16 MiB).
func (s *Stream) ComputeSetup(lmem uint64) {
	const local, shared = 0x0000729300000000, 0x0000729400000000
	s.Object(ClassCompute)
	s.Methods(subCompute, 0x7b0, hi(local), lo(local))
	s.Methods(subCompute, 0x2a0, hi(shared), lo(shared))
	s.Methods(subCompute, 0x790, hi(lmem), lo(lmem))
	s.Methods(subCompute, 0x2e4, 0, 0x40000, 0xff)
}

// Launch invalidates the shader and descriptor caches and starts the launch
// descriptor at va (a multiple of 256).
func (s *Stream) Launch(va uint64) {
	s.Methods(subCompute, 0x1698, 0x1011)
	s.Methods(subCompute, 0x298, 0)
	s.Methods(subCompute, 0x2b4, uint32(va>>8))
	s.Methods(subCompute, 0x2c0, 9)
}

// Next is a channel another one starts: the word where its queue ends, and
// what its doorbell is rung with.
type Next struct {
	Put   uint64
	Token uint32
}

// Turn is the fixed schedule of one token. Three queues hold the same entry
// in every place: one copy channel takes the message in and starts the other
// two, the compute channel runs the launch, a second copy channel sends the
// message out. Nothing of it is written again after the start: a turn is one
// message in, one doorbell and one message out.
//
// The first channel's queue always ends one entry ahead of what has run, and
// its doorbell has not been rung for that entry. So the CPU's doorbell, and
// nothing else, starts the turn; the last channel moves the end on before it
// says that it is done.
type Turn struct {
	Size                   int    // of both messages, a multiple of 32
	In, InTag              uint64 // shared
	State                  uint64 // protected: where the message goes
	Done                   uint64 // protected: the launch sets it to 1, 64-bit
	Answer                 uint64 // protected: what is sent out
	Out, OutTag, OutIV     uint64 // shared
	Note, Seen             uint64 // shared: the CPU's value, and its copy when done
	Doorbell               uint64 // mapped for the GPU; 0: the CPU rings for all
	Entries                uint32 // of each queue
	First, Compute, Second Next
}

// Take is the first copy channel's pushbuffer.
func (t *Turn) Take() (s Stream) {
	s.CopyIn(t.State, t.In, t.Size, t.InTag)
	for _, n := range []Next{t.Compute, t.Second} {
		s.CopyInc(n.Put, t.Entries-1)
		if t.Doorbell != 0 {
			s.CopySet(t.Doorbell, n.Token)
		}
	}
	return
}

// Give is the second copy channel's.
func (t *Turn) Give() (s Stream) {
	s.Wait(t.Done, 1)
	s.Release(t.Done, 0)
	s.CopyOut(t.Out, t.Answer, t.Size, t.OutTag, t.OutIV)
	s.CopyInc(t.First.Put, t.Entries-1)
	s.CopyShared(t.Seen, t.Note, 4)
	return
}
