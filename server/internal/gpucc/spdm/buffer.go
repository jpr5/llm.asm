package spdm

import (
	"errors"
	"fmt"
)

// The words that pass through the two mailbox registers of the GPU's system
// processor (GSP) while there is no other way to talk to its firmware.
const (
	mailStarted  = 0x59D3B007 // the firmware's session part runs
	mailRequest  = 0xAFAFAFAF // a frame of ours is in the buffer
	mailResponse = 0xFAFAFAFA // the answer is there
	mailDerived  = 0x59D35DED // we have made our keys: go on starting
)

// Registers are the GPU as far as the session needs it.
type Registers interface {
	Mailbox(i int) uint32
	SetMailbox0(v uint32)
	// Wait calls ok until it is true, and gives up after the time that the
	// GPU has for one step.
	Wait(ok func() bool) bool
}

// Buffer carries frames through the one shared buffer, whose address the
// firmware got at its start.
type Buffer struct {
	Mem  []byte // FrameSize bytes, shared with the GPU, and so with the host
	Args uint64 // the address of the start arguments, which the mailboxes hold until they are read
	Regs Registers
}

// Ready waits until the firmware wants a session.
func (b *Buffer) Ready() error {
	var m uint32
	if !b.Regs.Wait(func() bool {
		m = b.Regs.Mailbox(0)
		return m != 0 && (m != uint32(b.Args) || b.Regs.Mailbox(1) != uint32(b.Args>>32))
	}) {
		return errors.New("spdm: the GPU's firmware does not start")
	}
	if m != mailStarted {
		return fmt.Errorf("spdm: the GPU's firmware stopped with error %#x", m)
	}
	return nil
}

// Exchange is Config.Exchange. It copies the answer once and reads only the copy.
func (b *Buffer) Exchange(frame []byte) ([]byte, error) {
	if len(frame) > FrameSize || len(b.Mem) < FrameSize {
		return nil, errors.New("spdm: a frame does not fit into the GPU's buffer")
	}
	copy(b.Mem, frame)
	b.Regs.SetMailbox0(mailRequest)
	if !b.Regs.Wait(func() bool { return b.Regs.Mailbox(0) == mailResponse }) {
		return nil, fmt.Errorf("spdm: no answer from the GPU's firmware, the mailbox holds %#x", b.Regs.Mailbox(0))
	}
	return append([]byte(nil), b.Mem[:FrameSize]...), nil
}

// Derived says that this side has its keys. The firmware goes on, and from
// here on takes messages only through its encrypted queue.
func (b *Buffer) Derived() error {
	b.Regs.SetMailbox0(mailDerived)
	if !b.Regs.Wait(func() bool { return b.Regs.Mailbox(0) == 0 }) {
		return fmt.Errorf("spdm: the GPU's firmware does not go on, the mailbox holds %#x", b.Regs.Mailbox(0))
	}
	return nil
}
