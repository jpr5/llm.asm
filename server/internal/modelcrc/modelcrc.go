// Package modelcrc reads, writes and checks the model check file: a sidecar
// beside a model file holding one CRC32C (Castagnoli) per block of the file,
// so a damaged or cut-short model file is refused instead of loaded.
//
// The format (little-endian), shared with the bare-metal images
// (aarch64/baremetal/platform/verify.s, x86/baremetal/platform/verify.asm)
// and scripts/tiecrc.py:
//
//	0   u32  magic "TCRC"
//	4   u32  version, 1
//	8   u64  bytes of the model file
//	16  u32  block size: a power of two, 4 KiB to 8 MiB
//	20  u32  blocks: ceil(file bytes / block size)
//	24  u32  bytes of a part, 0 for a model stored as one file
//	28  u32  CRC32C of bytes 0..27 followed by the table
//	32  u32  CRC32C of each block, in file order (the last one may be short)
//
// A bare-metal volume is FAT32, which holds no file of 4 GiB: a larger model
// is stored there as MODEL.BIN, MODEL.BIN.2, MODEL.BIN.3 ..., each of the
// length at offset 24 (a whole number of blocks); the last one may be
// shorter. The sizes and the table are those of the whole file.
//
// A CRC32C finds accidental damage (a cut-short copy, zeroed or flipped
// bytes); it is no defence against a deliberate change. That is the job of
// the sha256 pins and signatures of the release (docs/VERIFICATION.md).
package modelcrc

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"

	"llm-asm/server/internal/access"
	"llm-asm/server/internal/onefile"
)

const (
	Magic        = 0x43524354 // "TCRC"
	Version      = 1
	HeaderBytes  = 32
	DefaultBlock = 64 << 10
	MinBlock     = 4 << 10
	MaxBlock     = 8 << 20
	MaxParts     = 255 // files a model may be stored in on a bare-metal volume
	// Suffix is appended to the model file's name: model.asmbin.crc. The
	// bare-metal volume names it after the model file with the extension
	// replaced: MODEL.BIN -> MODEL.CRC.
	Suffix = ".crc"
)

var table = crc32.MakeTable(crc32.Castagnoli)

// Sum is the CRC32C of b.
func Sum(b []byte) uint32 { return crc32.Checksum(b, table) }

// Sidecar is a parsed check file.
type Sidecar struct {
	Size  int64
	Block int
	Part  int64 // bytes of a part, 0: one file
	CRCs  []uint32
}

// ErrDamaged: the check file itself is cut short or changed.
var ErrDamaged = errors.New("the check file is damaged")

// Parse checks the header and the table's own CRC.
func Parse(b []byte) (*Sidecar, error) {
	if len(b) < HeaderBytes || binary.LittleEndian.Uint32(b) != Magic {
		return nil, fmt.Errorf("%w: not a model check file", ErrDamaged)
	}
	if v := binary.LittleEndian.Uint32(b[4:]); v != Version {
		return nil, fmt.Errorf("model check file version %d (this build reads %d)", v, Version)
	}
	size := binary.LittleEndian.Uint64(b[8:])
	bs := binary.LittleEndian.Uint32(b[16:])
	n := binary.LittleEndian.Uint32(b[20:])
	if bs < MinBlock || bs > MaxBlock || bs&(bs-1) != 0 || size > 1<<50 ||
		uint64(n) != (size+uint64(bs)-1)/uint64(bs) || uint64(len(b)) != HeaderBytes+4*uint64(n) {
		return nil, fmt.Errorf("%w: header and length disagree", ErrDamaged)
	}
	c := crc32.Update(crc32.Checksum(b[:28], table), table, b[HeaderBytes:])
	if c != binary.LittleEndian.Uint32(b[28:]) {
		return nil, fmt.Errorf("%w: its own CRC does not match", ErrDamaged)
	}
	s := &Sidecar{Size: int64(size), Block: int(bs), Part: int64(binary.LittleEndian.Uint32(b[24:])), CRCs: make([]uint32, n)}
	if s.Part != 0 && (s.Part%int64(bs) != 0 || s.Size <= s.Part || s.Parts() > MaxParts) {
		return nil, fmt.Errorf("%w: parts of %d bytes", ErrDamaged, s.Part)
	}
	for i := range s.CRCs {
		s.CRCs[i] = binary.LittleEndian.Uint32(b[HeaderBytes+4*i:])
	}
	return s, nil
}

// Parts is the number of files a bare-metal volume holds the model in.
func (s *Sidecar) Parts() int64 {
	if s.Part == 0 {
		return 1
	}
	return (s.Size + s.Part - 1) / s.Part
}

// Split says the model is stored in parts of n bytes, when it is longer than that.
func (s *Sidecar) Split(n int64) error {
	if n <= 0 || n >= 1<<32 || n%int64(s.Block) != 0 {
		return fmt.Errorf("part size %d: under 4 GiB and a multiple of the block size %d", n, s.Block)
	}
	s.Part = 0
	if s.Size > n {
		s.Part = n
	}
	if s.Parts() > MaxParts {
		return fmt.Errorf("%d parts of %d bytes: at most %d", s.Parts(), n, MaxParts)
	}
	return nil
}

// Marshal is the check file's bytes.
func (s *Sidecar) Marshal() []byte {
	b := make([]byte, HeaderBytes+4*len(s.CRCs))
	binary.LittleEndian.PutUint32(b, Magic)
	binary.LittleEndian.PutUint32(b[4:], Version)
	binary.LittleEndian.PutUint64(b[8:], uint64(s.Size))
	binary.LittleEndian.PutUint32(b[16:], uint32(s.Block))
	binary.LittleEndian.PutUint32(b[20:], uint32(len(s.CRCs)))
	binary.LittleEndian.PutUint32(b[24:], uint32(s.Part))
	for i, c := range s.CRCs {
		binary.LittleEndian.PutUint32(b[HeaderBytes+4*i:], c)
	}
	binary.LittleEndian.PutUint32(b[28:], crc32.Update(crc32.Checksum(b[:28], table), table, b[HeaderBytes:]))
	return b
}

// Writer builds a Sidecar from the file's bytes written in order (an
// io.Writer, so it can sit beside a sha256 in an io.MultiWriter).
type Writer struct {
	s   Sidecar
	cur uint32
	n   int
}

// NewWriter with a block size (0: DefaultBlock).
func NewWriter(block int) *Writer {
	if block == 0 {
		block = DefaultBlock
	}
	return &Writer{s: Sidecar{Block: block}}
}

func (w *Writer) Write(p []byte) (int, error) {
	total := len(p)
	for len(p) > 0 {
		k := min(w.s.Block-w.n, len(p))
		w.cur = crc32.Update(w.cur, table, p[:k])
		w.n += k
		w.s.Size += int64(k)
		p = p[k:]
		if w.n == w.s.Block {
			w.s.CRCs = append(w.s.CRCs, w.cur)
			w.cur, w.n = 0, 0
		}
	}
	return total, nil
}

// Sidecar after the last Write.
func (w *Writer) Sidecar() *Sidecar {
	s := w.s
	s.CRCs = append([]uint32(nil), w.s.CRCs...)
	if w.n > 0 {
		s.CRCs = append(s.CRCs, w.cur)
	}
	return &s
}

// Build reads the model file and returns its check file.
func Build(path string, block int) (*Sidecar, error) {
	if block != 0 && (block < MinBlock || block > MaxBlock || block&(block-1) != 0) {
		return nil, fmt.Errorf("block size %d: a power of two from %d to %d", block, MinBlock, MaxBlock)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	w := NewWriter(block)
	if _, err := io.CopyBuffer(w, f, make([]byte, 1<<20)); err != nil {
		return nil, err
	}
	return w.Sidecar(), nil
}

// WriteFile writes s to path through a temporary file and a rename.
func WriteFile(path string, s *Sidecar) error { return Replace(path, s.Marshal()) }

// Replace writes a small file under another name and renames it: path is the old file or
// the whole new one, and a link in its place is replaced, not followed.
func Replace(path string, b []byte) error {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".part*")
	if err != nil {
		return err
	}
	_, err = f.Write(b)
	if err == nil {
		err = access.Like(f, path)
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err == nil {
		err = os.Rename(f.Name(), path)
	}
	if err != nil {
		os.Remove(f.Name())
	}
	return err
}

// MismatchError: the model file differs from its check file.
type MismatchError struct {
	Path   string
	Offset int64 // first byte of the first block that differs, or of the missing part
	Len    int64
	Reason string
}

func (e *MismatchError) Error() string {
	return fmt.Sprintf("%s is damaged: %s at offset %d (%d bytes)", e.Path, e.Reason, e.Offset, e.Len)
}

// Check reads the model file through and compares it with s. A file of
// another size is a mismatch at the shorter length. The blocks are checked
// by up to 8 goroutines at once, each over its own part of the file; the
// mismatch reported is the one at the lowest offset.
func Check(path string, s *Sidecar) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	if st.Size() != s.Size {
		off := min(st.Size(), s.Size)
		return &MismatchError{Path: path, Offset: off, Len: max(st.Size(), s.Size) - off,
			Reason: fmt.Sprintf("the file has %d bytes, its check file says %d", st.Size(), s.Size)}
	}
	n := len(s.CRCs)
	workers := max(1, min(runtime.NumCPU(), 8, n/16))
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			errs[w] = checkRange(f, path, s, w*n/workers, (w+1)*n/workers)
		}()
	}
	wg.Wait()
	for _, err := range errs { // the parts are in file order
		if err != nil {
			return err
		}
	}
	return nil
}

// checkRange checks blocks [from, to) of f.
func checkRange(f *os.File, path string, s *Sidecar, from, to int) error {
	buf := make([]byte, max(1<<20, s.Block))
	per := len(buf) / s.Block // whole blocks per read
	for i := from; i < to; i += per {
		off := int64(i) * int64(s.Block)
		k := min(per, to-i)
		n := int(min(int64(k*s.Block), s.Size-off))
		if _, err := f.ReadAt(buf[:n], off); err != nil {
			return err
		}
		for j := 0; j*s.Block < n; j++ {
			b := buf[j*s.Block : min((j+1)*s.Block, n)]
			if Sum(b) != s.CRCs[i+j] {
				return &MismatchError{Path: path, Offset: off + int64(j*s.Block), Len: int64(len(b)), Reason: "CRC32C mismatch"}
			}
		}
	}
	return nil
}

// Result of CheckFile.
type Result string

const (
	Verified   Result = "verified"
	Unverified Result = "unverified" // no check file beside the model
	Off        Result = "off"
)

// CheckFile checks path against path+Suffix: Verified, or Unverified when
// there is no check file; an error when the check file is damaged or does
// not match the model file.
func CheckFile(path string) (Result, error) {
	f, _, err := onefile.Open(path + Suffix)
	if errors.Is(err, os.ErrNotExist) {
		return Unverified, nil
	}
	not := fmt.Errorf("%s is not a check file of %s", path+Suffix, path)
	if errors.Is(err, onefile.ErrNoFile) {
		return "", not
	} else if err != nil {
		return "", err
	}
	defer f.Close()
	m, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	b, err := onefile.All(f, m.Size()+HeaderBytes+4) // (four bytes a block: never larger than the model)
	if errors.Is(err, onefile.ErrLarge) {
		return "", not
	} else if err != nil {
		return "", err
	}
	s, err := Parse(b)
	if err != nil {
		return "", fmt.Errorf("%s: %w", path+Suffix, err)
	}
	if err := Check(path, s); err != nil {
		return "", err
	}
	return Verified, nil
}
