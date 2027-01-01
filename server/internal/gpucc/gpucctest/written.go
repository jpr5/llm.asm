package gpucctest

import "encoding/binary"

// Written answers for a launch: a 0 where its arguments (the constants that its descriptor d names) point to a word that says that nobody
// has written it, and token 1 where they point to the state block whose token it is (gpu/bm/runtime/ops/pass.inc): behind a token 0
// an engine looks at the scores, which nobody has computed. mem has a card's memory at an address, or nil.
func Written(d []byte, mem func(va uint64, n int) []byte) {
	bank := binary.LittleEndian.Uint64(d[168:])
	args := mem(bank&(1<<51-1)<<6, int(bank>>51)<<4)
	for ; len(args) >= 0x168; args = args[8:] {
		va := binary.LittleEndian.Uint64(args[0x160:])
		for _, at := range []uint64{va, va + 8} {
			if at&3 != 0 {
				continue
			}
			if w := mem(at, 4); len(w) == 4 && binary.LittleEndian.Uint32(w) == 0xfffffffe {
				binary.LittleEndian.PutUint32(w, uint32(at-va)/8)
			}
		}
	}
}
