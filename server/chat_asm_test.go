package main

// The no-OS images' chat templates (shared/chat_rules.inc, run by
// shared/chat.inc and aarch64/chat.inc) against this server's (template.go,
// archtmpl.go): the same segments for the same messages, every kind.
// CHAT_DRV: the drivers' commands, ";" between them (make test-chat-x86,
// test-chat-a64); without it the test is skipped.

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"io"
	"math/rand"
	"os"
	"os/exec"
	"strings"
	"testing"
)

type chatDriver struct {
	in  io.WriteCloser
	out *bufio.Reader
}

func (d *chatDriver) run(t *testing.T, kind, flags uint64, ids [10]uint32, date string, msgs []Message) (int64, uint64, []byte) {
	t.Helper()
	role := map[string]uint64{"system": 0, "user": 1, "assistant": 2}
	var first []uint64
	var texts [][]byte
	for _, m := range msgs {
		first, texts = append(first, role[m.Role]), append(texts, []byte(m.Content))
	}
	return d.send(t, kind, flags, ids, date, first, texts)
}

func (d *chatDriver) reply(t *testing.T, kind uint32, think bool, ids [10]uint32, toks []uint32, texts [][]byte) []byte {
	t.Helper()
	var first []uint64
	for _, id := range toks {
		first = append(first, uint64(id))
	}
	flags := uint64(0)
	if think {
		flags = 1
	}
	_, _, b := d.send(t, uint64(kind)+256, flags, ids, "", first, texts)
	return b
}

func (d *chatDriver) send(t *testing.T, kind, flags uint64, ids [10]uint32, date string, first []uint64, texts [][]byte) (int64, uint64, []byte) {
	t.Helper()
	le := binary.LittleEndian
	b := le.AppendUint64(le.AppendUint64(le.AppendUint64(nil, kind), flags), uint64(len(texts)))
	for _, id := range ids {
		b = le.AppendUint32(b, id)
	}
	b = append(append(b, date...), make([]byte, 16-len(date))...)
	for i, x := range texts {
		b = le.AppendUint64(le.AppendUint64(b, first[i]), uint64(len(x)))
	}
	b = append(b, bytes.Join(texts, nil)...)
	go func() { _, _ = d.in.Write(append(le.AppendUint64(nil, uint64(len(b))), b...)) }()
	var h [24]byte
	if _, err := io.ReadFull(d.out, h[:]); err != nil {
		t.Fatal(err)
	}
	p := make([]byte, le.Uint64(h[16:]))
	if _, err := io.ReadFull(d.out, p); err != nil {
		t.Fatal(err)
	}
	return int64(le.Uint64(h[:])), le.Uint64(h[8:]), p
}

func TestChatAsm(t *testing.T) {
	cmds := os.Getenv("CHAT_DRV")
	if cmds == "" {
		t.Skip("CHAT_DRV is not set")
	}
	const date = "2026-12-23"
	pieces := []string{"", " ", "\n", "\t", "\u00a0", "\u0085", "\u2003", "\u3000", "\u1680", "\u202f", "\u205f", "\u2028", "é", "日本", "a", "Hello", "world",
		"<think>", "</think>", "</think>\n\n", "<|channel>", "<channel|>", "<|channel>thought\n", "<|im_end|>", "{\"a\": [1]}", "x < y", "<|", "<<|start|>", "<image>", "<video>", "<imag", "Reasoning effort: 3", "Reasoning Effort", "reasoning effort", "REASONING EFFORT:", "Reasoning STRENGTH: 1", "reasoning ", "</thin", "<channel", strings.Repeat("long text ", 300)}
	for _, cmd := range strings.Split(cmds, ";") {
		f := strings.Fields(cmd)
		c := exec.Command(f[0], f[1:]...)
		in, _ := c.StdinPipe()
		out, _ := c.StdoutPipe()
		c.Stderr = os.Stderr
		if err := c.Start(); err != nil {
			t.Fatal(err)
		}
		d := &chatDriver{in, bufio.NewReader(out)}
		r := rand.New(rand.NewSource(1))
		n, refused := 0, 0
		for i := 0; i < 60000; i++ {
			kind := uint32(i % 30) // 0 Qwen3, 1 .. 18 archtmpl.go's, 19 Qwen3.5, 20 Qwen3-Next, 21 Qwen3's think block with a file's ids, 22 Ornith, 23 Qwen3.8, 24 Muse Glimmer, 25 Inkling 2, 26 Granite 3.0, 27 Qwen3 2507, 28 Phi-4, 29 DeepSeek V4.1 (their kinds, 21 to 26, as READY has them)
			think := r.Intn(2) == 1
			msgs := make([]Message, 1+r.Intn(5))
			for j := range msgs {
				msgs[j].Role = []string{"system", "user", "assistant"}[r.Intn(3)]
				if r.Intn(2) == 0 { // the usual shape, which every template takes
					msgs[j].Role = []string{"user", "assistant"}[j%2]
				}
				for k := r.Intn(6); k > 0; k-- {
					msgs[j].Content += pieces[r.Intn(len(pieces))]
				}
			}
			var ids [10]uint32
			for j := range ids {
				ids[j] = uint32(1000 + r.Intn(200000))
			}
			flags := uint64(0)
			if think {
				flags = 1
			}
			var want []Segment
			why, drv := "", uint64(kind)
			split := msgs[len(msgs)-1].Role == "user" && r.Intn(3) == 0 // /v1/decide: the last message stays open
			if split {
				msgs[len(msgs)-1].Content = `"` + msgs[len(msgs)-1].Content
				think, flags = false, 16
			}
			prefix := 0
			answer := !split && r.Intn(4) == 0 || split && (kind == 24 || kind == 25) // response_format
			if answer {
				flags |= 8
			}
			late := kind >= 24
			if late {
				kind -= 24 - tplMuse
				drv = uint64(kind)
			}
			if !late && kind > 18 {
				drv = 0
			}
			if late || kind >= 1 && kind <= 18 {
				a := &ArchTemplate{Kind: kind, Date: date, Think: think, Answer: answer}
				copy(a.IDs[:], ids[:6])
				if kind == tplQwen4 && think {
					a.Effort = "high"
				}
				if why = a.messagesError(msgs); why == "" {
					if want = a.Prompt(msgs); split {
						a.Answer = false // (OpenPrompt's own)
						open, reply := a.OpenPrompt(msgs)
						want, prefix = append(open, reply...), len(open)
					}
				}
			} else {
				id := TemplateIDs{ImStart: ids[0], ImEnd: ids[1], ThinkStart: ids[2], ThinkEnd: ids[3], User: ids[4], Assistant: ids[5], NL: ids[6], NL2: ids[7]}
				sys := ids[8]
				if kind != 0 {
					ids[8], sys = 0, 0
				}
				switch kind {
				case 20:
					id.ThinkNL, flags = true, flags|2
				case 21:
					id.NoThink, flags = true, flags|4
				case 22, 23:
					id.ThinkNL, id.KeepThink, id.SysEffort, drv = true, true, kind == 23, uint64(kind-3)
				}
				if want = buildPrompt(&id, sys, msgs, think); split {
					want, prefix = openPromptIDs(&id, sys, msgs)
				}
			}
			st, segs, got := d.run(t, drv, flags, ids, date, msgs)
			if why != "" {
				if refused++; st != -1 || string(got) != why {
					t.Fatalf("%s: kind %d: %d %q, want the refusal %q", cmd, kind, st, got, why)
				}
				continue
			}
			var b []byte
			for _, s := range want {
				b = appendSegment(b, s)
			}
			if n++; st != 1 || segs != uint64(prefix)<<32|uint64(len(want)) || !bytes.Equal(got, b) {
				t.Fatalf("%s: kind %d think %v %q:\n%d, %d segments %q\nwant %d segments %q", cmd, kind, think, msgs, st, segs, got, len(want), b)
			}
		}
		// a kind this table does not have, and a conversation over the room
		if st, _, _ := d.run(t, 27, 0, [10]uint32{}, date, []Message{{"user", "a"}}); st != -1 {
			t.Fatalf("%s: kind 27: %d, want a refusal", cmd, st)
		}
		for _, k := range []uint64{0, 1, 7, 11, 13, 21, 22, 23} {
			for _, size := range []int{1 << 20, 1<<20 - 30, 2 << 20} {
				if st, _, _ := d.run(t, k, 0, [10]uint32{}, date, []Message{{"user", strings.Repeat("a", size)}}); st != 0 {
					t.Fatalf("%s: kind %d, %d bytes: %d, want 0", cmd, k, size, st)
				}
			}
		}
		// a text that grows in the prompt (Muse Glimmer breaks each "<|"): up to the end of the room and not past it
		most := 0
		for n := 348000; n < 350000; n += 13 {
			st, _, got := d.run(t, tplMuse, 0, [10]uint32{}, date, []Message{{"system", strings.Repeat("Reasoning effort", 9)}, {"user", strings.Repeat("<|", n)}})
			if st != 0 && st != 1 || len(got) > 1<<20 || st == 1 && len(got) < 3*n {
				t.Fatalf("%s: %d times <|: %d, %d bytes", cmd, n, st, len(got))
			}
			most = max(most, len(got))
		}
		if most < 1<<20-100 {
			t.Fatalf("%s: the longest prompt has %d bytes", cmd, most)
		}
		if st, _, _ := d.run(t, tplMuse, 0, [10]uint32{}, date, []Message{{"user", strings.Repeat("<|", 1<<19-100)}}); st != 0 {
			t.Fatalf("%s: a text that grows past the room: %d, want 0", cmd, st)
		}
		// what the think switch can do, 19: a template without a think block (Qwen3-Next)
		for kind := uint32(0); kind <= 27; kind++ {
			info, k, flags := ReadyInfo{Arch: &ArchTemplate{Kind: kind}}, uint64(kind), uint64(0)
			if kind == 0 {
				info.Arch = nil
			} else if kind == 19 {
				info, k, flags = ReadyInfo{Tmpl: &TemplateIDs{NoThink: true}}, 0, 4
			} else if kind >= 22 {
				info, k = ReadyInfo{Arch: &ArchTemplate{Kind: kind - 1}}, uint64(kind-1)
			} else if kind > 19 { // Ornith 1.5, Qwen3.8: the programs 19 and 20
				info, k = ReadyInfo{Tmpl: &TemplateIDs{ThinkNL: true, KeepThink: true, SysEffort: kind == 21}}, uint64(kind-1)
			}
			want := int64(0)
			on, off, def := info.thinking()
			for i, b := range []bool{on, off, def} {
				if b {
					want |= 1 << i
				}
			}
			switch k { // levels of effort, and for the first three thoughts with the switch off, too
			case tplGptOss, tplMuse, tplInkling:
				want |= 24
			case 20: // Qwen3.8
				want |= 8
			}
			if st, _, _ := d.run(t, k+512, flags, [10]uint32{}, date, []Message{{"user", "a"}}); st != want {
				t.Fatalf("%s: kind %d: think switch %d, want %d", cmd, kind, st, want)
			}
		}
		// a reply's tokens as the client gets them
		for i := 0; i < 5000; i++ {
			kind, think := []uint32{tplGptOss, tplMistral, tplGemma4, tplMuse, tplInkling, 0, tplGemma4N}[i%7], r.Intn(2) == 1
			ids := [10]uint32{1, 2, 3, 4, 5, 6}
			var toks []uint32
			var texts [][]byte
			for k := 1 + r.Intn(30); k > 0; k-- {
				toks = append(toks, uint32(1+r.Intn(8)))
				texts = append(texts, []byte([]string{"", " ", " final", "final", "analysis", "a", " b", "\n", "é", " to", "=self", " to=self", "=user", "<|channel>", "<channel|>", "<|channel>", "<channel|>", "thought\n", "thought\nI", "thought", "two\n", "ten bytes!", "<|channel "}[r.Intn(23)]))
			}
			p := parsedChat{}
			trim := spaceTrim{}
			if kind != 0 {
				a := &ArchTemplate{Kind: kind}
				copy(a.IDs[:], ids[:6])
				trim.on, p.filter = a.TrimsReplySpace(), a.NewFilter(think)
			}
			var want []byte
			for k := range toks {
				b := p.cut(&trim, toks[k], texts[k])
				want = append(binary.LittleEndian.AppendUint32(want, uint32(len(b))), b...)
			}
			if got := d.reply(t, kind, think, ids, toks, texts); !bytes.Equal(got, want) {
				t.Fatalf("%s: reply, kind %d think %v %v %q:\n%q\nwant %q", cmd, kind, think, toks, texts, got, want)
			}
		}
		_ = in.Close()
		if err := c.Wait(); err != nil {
			t.Fatal(err)
		}
		t.Logf("%s: %d conversations the same, %d refused alike", cmd, n, refused)
	}
}
