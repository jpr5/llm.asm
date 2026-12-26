package spdm_test

import (
	"bytes"
	"strings"
	"testing"

	. "llm-asm/server/internal/gpucc/spdm"

	"llm-asm/server/internal/gpucc/gpucctest"
)

// mailbox is the GPU's two registers with a session behind them.
type mailbox struct {
	b     *Buffer
	card  *gpucctest.Session
	box   [2]uint32
	polls int // until the next thing happens
	next  func()
}

func (m *mailbox) Mailbox(i int) uint32 { return m.box[i] }

func (m *mailbox) SetMailbox0(v uint32) {
	m.box[0] = v
	m.polls, m.next = 3, func() {
		switch v {
		case 0xAFAFAFAF:
			// the frame's length is in its head; what is left of the one before stays behind it
			kind, msg, err := Unframe(m.b.Mem)
			if err != nil {
				return
			}
			f, _ := Frame(kind, msg)
			if f, err = m.card.Exchange(f); err == nil {
				copy(m.b.Mem, f)
				m.box[0] = 0xFAFAFAFA
			}
		case 0x59D35DED:
			if m.card.Export != nil {
				m.box[0] = 0
			}
		}
	}
}

func (m *mailbox) Wait(ok func() bool) bool {
	for range 100 {
		if ok() {
			return true
		}
		if m.polls--; m.polls == 0 && m.next != nil {
			m.next()
		}
	}
	return false
}

func TestBuffer(t *testing.T) {
	start := func(v uint32) (*Buffer, *mailbox) {
		m := &mailbox{card: card(t), box: [2]uint32{0x1000, 2}, polls: 5}
		m.next = func() { m.box = [2]uint32{v, 0} }
		m.b = &Buffer{Mem: bytes.Repeat([]byte{0xee}, FrameSize), Args: 0x200001000, Regs: m}
		return m.b, m
	}
	b, m := start(0x59D3B007)
	if err := b.Ready(); err != nil {
		t.Fatal(err)
	}
	if err := b.Derived(); err == nil {
		t.Error("the firmware goes on without a session")
	}
	b, m = start(0x59D3B007)
	if err := b.Ready(); err != nil {
		t.Fatal(err)
	}
	s, err := Open(Config{Exchange: b.Exchange, Trust: leaf})
	if err != nil {
		t.Fatal(err, m.card.Refused)
	}
	if err := b.Derived(); err != nil || !bytes.Equal(s.Export, m.card.Export) {
		t.Fatal(err)
	}
	if _, err := b.Exchange(make([]byte, FrameSize+1)); err == nil {
		t.Error("a frame that is too long")
	}
	b, _ = start(0x12)
	if err := b.Ready(); err == nil || !strings.Contains(err.Error(), "error 0x12") {
		t.Error(err)
	}
	b, _ = start(0)
	if err := b.Ready(); err == nil || !strings.Contains(err.Error(), "does not start") {
		t.Error(err)
	}
	b, m = start(0x59D3B007)
	b.Ready()
	m.card.Refused = "gone"
	if _, err := Open(Config{Exchange: b.Exchange, Trust: leaf}); err == nil || !strings.Contains(err.Error(), "no answer") {
		t.Error(err)
	}
}
