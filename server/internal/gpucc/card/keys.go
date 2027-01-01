//go:build linux && amd64

package card

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"sync/atomic"
	"time"

	"llm-asm/server/internal/gpucc"
)

// New IVs and keys for the copy channels. On Blackwell we count what a key has
// done, and ask for new ones. On Hopper NVIDIA's driver counts, from the
// buffers that each channel reports in, once a second. When a limit is near it
// says so in the channel's third notifier, and every channel with that key has
// five seconds to stop and to report itself idle; one that didn't is ended. It
// counts what earlier processes did with the key, too, so its word can come at
// any moment, also while the engine has nothing to do. It refuses new keys to a
// user who asks before.
var driverCounts = gpucc.DriverCounts // tests

const (
	noteKeys   = 2*16 + 12 // the third notifier's {u16, u16 status}
	keysAreDue = 1
)

// rekeying is how long another process's channels with the same keys may take.
var rekeying = 8 * time.Second

// told says whether the driver has asked for new keys. The notifiers are in
// shared memory: a host that writes there can end the session, by a word at the
// wrong time or by none. It can't make a key do more than it may (rotate).
func (p *probe) told() bool {
	for _, q := range []*queue{p.a, p.c} {
		if atomic.LoadUint32(word(q.note, noteKeys))>>16 == keysAreDue {
			return true
		}
	}
	return false
}

// tend changes the keys if the driver has asked for it, between two calls of
// the engine's or while it makes none.
func (c *Card) tend() error {
	if !driverCounts || !c.p.told() {
		return nil
	}
	if err := c.flush(); err != nil {
		return err
	}
	return c.rotate()
}

// rotate gives the copy channels new IVs or keys when they are due. Nothing
// runs on them at that moment.
func (c *Card) rotate() error {
	p := c.p
	inA, _, keysA := p.a.keys.Due(p.limit)
	inC, outC, keysC := p.c.keys.Due(p.limit)
	keys := keysA || keysC
	if driverCounts {
		_, _, overA := p.a.keys.Due(p.most)
		_, _, overC := p.c.keys.Due(p.most)
		if keys = p.told(); !keys && (overA || overC) {
			return errors.New("the keys have done all that they may, and the driver didn't say that new ones are due")
		}
	}
	if !(inA || inC || outC || keys) {
		return nil
	}
	if !c.armed {
		if err := c.proved(); err != nil {
			return err
		}
	}
	if keys {
		return c.rekey()
	}
	if inA {
		if err := p.r.newIV(p.a.channel, p.a.keys, true); err != nil {
			return fmt.Errorf("a new IV: %w", err)
		}
	}
	if outC {
		if err := p.r.newIV(p.c.channel, p.c.keys, false); err != nil {
			return fmt.Errorf("a new IV: %w", err)
		}
	}
	return nil
}

func (c *Card) rekey() error {
	p := c.p
	if err := p.r.newKeys(p.a.channel, p.c.channel); err != nil {
		return fmt.Errorf("new keys: %w", err)
	}
	start := time.Now()
	for _, q := range []*queue{p.a, p.c} {
		k, _, _, err := p.r.takeKeys(q.channel, 0)
		for errors.Is(err, changing) && time.Since(start) < rekeying {
			time.Sleep(time.Millisecond)
			k, _, _, err = p.r.takeKeys(q.channel, 0)
		}
		if err != nil {
			return fmt.Errorf("the new keys: %w", err)
		}
		q.keys = k
	}
	c.changed++
	return nil
}

// Move takes n bytes to the card, and one block in every 64 back, which has to be what went: a test of new keys, without a
// model. say hears of each change.
func (c *Card) Move(n uint64, say func(moved uint64, changes int)) error {
	const block, blocks = 1 << 20, 16
	va, err := c.Alloc(block * blocks)
	if err != nil {
		return err
	}
	b, out := make([]byte, block), make([]byte, block)
	was := c.changed
	for i := uint64(0); i*block < n; i++ {
		for at := 0; at < block; at += 4096 { // no two blocks the same, nor two pages of one
			binary.LittleEndian.PutUint64(b[at:], i<<20|uint64(at))
		}
		to := va + i%blocks*block
		if err := c.Send(to, b); err != nil {
			return fmt.Errorf("after %d MiB: %w", i, err)
		}
		if i%64 == 63 {
			if err := c.Fetch(out, to); err != nil {
				return fmt.Errorf("back, after %d MiB: %w", i, err)
			}
			if !bytes.Equal(b, out) {
				return fmt.Errorf("after %d MiB another block came back", i)
			}
			if err := c.rotate(); err != nil {
				return fmt.Errorf("after %d MiB: %w", i, err)
			}
		}
		if c.changed != was {
			was = c.changed
			say((i+1)*block, was)
		}
	}
	return nil
}
