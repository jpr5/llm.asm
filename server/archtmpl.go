package main

// Chat templates of Llama 3.x, Mistral v0.3, SmolLM2, Qwen2 / Qwen2.5,
// Granite 3.x and Phi-4-mini GGUF files (ARM64 engine, aarch64/arch.s). The
// engine tells the template by the tokens the file's template writes and
// reports it in READY: the kind, then the template's special-token ids in
// the order they first appear in its sequences (conversation start, user
// prefix, generation prompt, end of an assistant turn, then the tokens only a
// front end writes), 0-padded to six:
//
//   1 Llama 3.1+  <|begin_of_text|> <|start_header_id|> <|end_header_id|> <|eot_id|>
//   2 Llama 3.0   the same
//   3 DeepSeek-R1 <｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <｜end▁of▁sentence｜>
//   4 DeepSeek-R1 <｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <think> <｜end▁of▁sentence｜>
//     (the generation prompt is "<｜Assistant｜><think>\n")
//   5 Qwen2.5     <|im_start|> <|im_end|> (ChatML with Qwen's default system message)
//   6 ChatML      <|im_start|> <|im_end|> (no default system message)
//   7 Mistral     <s> [INST] [/INST] </s> (v0.3, SentencePiece)
//   8 SmolLM2     <|im_start|> <|im_end|> (ChatML with SmolLM's default system message)
//   9 Granite     <|start_of_role|> <|end_of_role|> <|end_of_text|> (its default system
//                 message; <|end_of_text|> is token 0 in Granite's vocabulary)
//  23 Granite 3.0 the same ids, no default system message, a newline after each <|end_of_text|>
//  24 Qwen3 2507  <|im_start|> <|im_end|> (ChatML; an earlier answer loses its reasoning)
//  25 Phi-4       <|im_start|> <|im_sep|> <|im_end|> (<|im_sep|> behind the role, no newlines)
//  10 Phi-4-mini  <|user|> <|end|> <|assistant|> <|system|>
//  11 Gemma 4     <bos> <|turn> <turn|> <|channel> <channel|> (thinking off: the
//                 generation prompt ends in an empty thought channel)
//  12 Gemma 4     <bos> <|turn> <turn|> (a template without that channel)
//  13 gpt-oss     <|start|> <|message|> <|end|> <|channel|> (harmony; a reply ends at
//                 <|return|> or <|call|>)
//  14 Granite 4.0 <|start_of_role|> <|end_of_role|> <|end_of_text|> (its default system
//                 message; a newline after each <|end_of_text|>)
//  15 Granite 4.1 the same, no default system message
//  16 ChatML      <|im_start|> <|im_end|> <think> </think> (an empty system turn; a reply
//                 opens with "<think>\n", with thinking off <think></think>: Granite 4.2,
//                 Nemotron 3.5)
//  17 ChatML      16 after the BOS <s> (Nemotron 3: add_bos_token)
//  18 Qwen4       <|im_start|> <|im_end|> <think> </think> (a system turn with the
//                 reasoning effort, off unless asked; with it off a reply opens with
//                 <think></think>)
//  21 Muse Glimmer <|begin_of_text|> <|start|> <|message|> <|eot|> <|eom|> (messages to a
//                 recipient; a reply ends at <|eot|> or <|end_of_text|>)
//
//  22 Inkling 2   <|message_system|> <|content_text|> <|end_message|> <|message_user|>
//                 <|content_model_end_sampling|> <|content_thinking|>; <|message_model|>
//                 is the id after <|message_user|>, which the engine checks (no
//                 generation prompt: the model names its messages)
//
//  26 DeepSeek V4.1 <｜begin▁of▁sentence｜> <｜User｜> <｜Assistant｜> <think> <｜end▁of▁sentence｜>
//                 <｜System｜>; </think> is the id after <think>, which the engine checks (the
//                 generation prompt ends in <think>, with thinking off in </think>)
//
// Special tokens go as token ids, every other piece of the template (role
// names, newlines, the Llama 3.1 system header text) as its own TEXT segment,
// which the engine encodes on its own as the CLI does with the template's
// text pieces. For one user message this gives the tokens of the CLI's
// `asm-llm -p TEXT`. Message contents are text, so a special token's text in
// a message is never that token.
//
// What each kind does with the messages follows the published templates:
// Llama trims every content and puts the first system message into the
// system header (3.1+; the date is the template's default, as the engine
// writes it); DeepSeek-R1 puts the system messages (joined by a blank line)
// right after the start and drops the reasoning (up to the last </think>)
// from earlier assistant messages; ChatML writes every message as it is,
// Qwen2.5 and SmolLM2 with their default system message when the first is
// not one; Granite writes the first system message, or its default one, then
// every other message as it is, each followed by <|end_of_text|> and a space
// (Granite 3.1, no tools or documents); Phi-4-mini writes every
// message as <|role|>content<|end|>, no newlines and no default system
// message; Gemma 4 writes <|turn>role\ncontent<turn|>\n with the role
// "model" for an assistant, every content trimmed, an assistant's without
// its thought channels (<|channel>...<channel|>), and assistant messages in
// a row as one turn (no tools, thinking off); gpt-oss (harmony) writes its
// system message (the date, the reasoning effort), a first system or
// developer message as the developer message's instructions, then
// <|start|>role<|message|>content<|end|> for user messages and an
// assistant's answer as <|start|>assistant<|channel|>final<|message|>...<|end|>
// without its reasoning (no tools; other roles are left out, as the
// template leaves later system messages out); Muse Glimmer writes one system
// message (the date, a first system message as its instructions, the
// reasoning strength, the recipients), then <|start|>role<|message|>
// content<|eot|>, an assistant's to its recipient "user", without its
// reasoning, and breaks "<|" in every content (museEsc; no tools); Inkling 2
// writes every message as its role's token, <|content_text|>content
// <|end_message|>, an assistant's without its reasoning and with
// <|content_model_end_sampling|> after it, and the thinking effort as a system
// message in front of the first message that is not one (no tools, no images);
// DeepSeek V4.1 writes <｜System｜> before a system message, with thinking on first of
// all the reasoning effort in front of the first one's text (or alone), user messages
// in a row as one turn, joined by a blank line, and an assistant's after </think>,
// without its reasoning (no tools, no images).
//
// Mistral's vocabulary is SentencePiece. llama.cpp tokenizes the rendered
// template with the special tokens split off and a space in front of every
// piece of text between them, and the engine encodes a TEXT segment as it
// is, so that space is written here: "[INST]", "  " + content + " ",
// "[/INST]", " " + answer, "</s>" (an empty answer: no text). Its template
// takes user and assistant messages only, alternating from a user message
// (messagesError), and a reply's first piece starts with that space, which
// the server drops (TrimsReplySpace) as llama.cpp's detokenizer does.

import (
	"bytes"
	"fmt"
	"strings"
	"time"
	"unicode"

	"llm-asm/server/internal/rules"
	"llm-asm/server/internal/settings"
)

const (
	tplLlama31   = 1
	tplLlama30   = 2
	tplR1        = 3
	tplR1Think   = 4
	tplQwen25    = 5
	tplChatML    = 6
	tplMistral   = 7
	tplSmolLM    = 8
	tplGranite   = 9
	tplPhi4      = 10
	tplGemma4    = 11
	tplGemma4N   = 12
	tplGptOss    = 13
	tplGranite4  = 14 // Granite 4.0: its default system message, a newline after <|end_of_text|>
	tplGranite41 = 15 // Granite 4.1: the same turns, no default system message
	tplChatMLTh  = 16 // ChatML, an empty system turn, <think></think> opening a reply (Granite 4.2, Nemotron 3.5)
	tplChatMLBos = 17 // 16 after the BOS <s> (Nemotron 3)
	tplQwen4     = 18 // Qwen4: "Reasoning effort is set to E." first, <think> after the assistant header
	tplMuse      = 21 // Muse Glimmer: messages to "self", "commentary" and "user"
	tplInkling   = 22 // Inkling 2: messages of text and of thoughts, "Thinking effort level: E"
	tplGranite30 = 23 // Granite 3.0: the turns of 15, functions in another form
	tplQwen3N    = 24 // Qwen3 without thoughts (Instruct-2507): ChatML, an earlier answer without its reasoning
	tplPhi4Sep   = 25 // Phi-4: <|im_sep|> behind the role, no newlines
	tplDeepSeek  = 26 // DeepSeek V4.1: <｜System｜>, "Reasoning Effort: N", <think> or </think> opening a reply
)

const (
	llama31SystemText  = "\n\nCutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n"
	qwen25SystemText   = "system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant."
	smolSystemText     = "system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face"
	graniteSystemText  = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
	granite4SystemText = "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
)

// archIDs: how many special-token ids READY carries for each kind.
var archIDs = map[uint32]int{tplLlama31: 4, tplLlama30: 4, tplR1: 4, tplR1Think: 5, tplQwen25: 2, tplChatML: 2,
	tplMistral: 4, tplSmolLM: 2, tplGranite: 3, tplPhi4: 4, tplGemma4: 5, tplGemma4N: 3, tplGptOss: 4,
	tplGranite4: 3, tplGranite41: 3, tplChatMLTh: 4, tplChatMLBos: 5, tplQwen4: 4, tplMuse: 5, tplInkling: 6, tplGranite30: 3, tplQwen3N: 2, tplPhi4Sep: 3, tplDeepSeek: 6}

// archZero: the one id of a kind that may be 0, a token's id and not the
// padding (Granite's <|end_of_text|>, DeepSeek's <｜begin▁of▁sentence｜>).
var archZero = map[uint32]int{tplGranite: 2, tplGranite4: 2, tplGranite41: 2, tplGranite30: 2, tplDeepSeek: 0}

// ArchTemplate is the chat template of a Llama 3.x / Qwen2 GGUF file, from
// the engine's READY frame.
type ArchTemplate struct {
	Kind uint32
	IDs  [6]uint32
	// Effort: gpt-oss's reasoning effort in its system message (low, medium,
	// high; "" is medium, the template's default); Qwen4's (xhigh, high, low,
	// off; "" is off); Muse Glimmer's (low, medium, high, xhigh; "" is xhigh);
	// Inkling 2's (inklingEfforts; "" is high); DeepSeek V4.1's with Think
	// (deepseekEfforts; "" is high)
	Effort string
	// Think: the reply opens with an open think block (Granite 4.2, Nemotron, DeepSeek V4.1)
	Think bool
	// Answer: the generation prompt opens the message of the answer, so that the
	// reply is its text alone (response_format). gpt-oss, Muse Glimmer, Inkling 2,
	// whose replies are messages
	Answer bool
	// Date: the date in gpt-oss's and Muse Glimmer's system message (YYYY-MM-DD);
	// empty: today's.
	Date string
	// Words: what Llama 3.1's own template says around functions, out of the model's file (toolWords); "": it isn't known
	Words string
}

// Known: the server can render this kind.
func (t *ArchTemplate) Known() bool { _, ok := archIDs[t.Kind]; return ok }

// check: a known kind has exactly its ids, each a token of the vocabulary.
// An unknown kind is accepted here (a newer engine); requests then fail.
func (t *ArchTemplate) check(vocab uint32) error {
	n, ok := archIDs[t.Kind]
	if !ok {
		return nil
	}
	z, zok := archZero[t.Kind]
	for i, id := range t.IDs {
		zero := i >= n || (zok && i == z)
		if (id == 0 && !zero) || (i >= n && id != 0) || (vocab != 0 && id >= vocab) {
			return fmt.Errorf("READY template kind %d with ids %v", t.Kind, t.IDs)
		}
	}
	return nil
}

// thinking: what a request's think switch can do with the loaded model: turn
// thinking on, turn it off, and what holds without the switch. Granite 4.2's
// and Nemotron's templates think unless told not to. Qwen's do too, but here
// they answer directly unless asked.
func (info ReadyInfo) thinking() (on, off, byDefault bool) {
	if info.Arch == nil {
		return info.Tmpl == nil || !info.Tmpl.NoThink, true, false
	}
	switch info.Arch.Kind {
	case tplR1, tplR1Think:
		return true, false, true
	case tplGptOss, tplQwen4, tplMuse, tplInkling, tplGemma4, tplGemma4N:
		return true, true, false
	case tplChatMLTh, tplChatMLBos, tplDeepSeek:
		return true, true, true
	}
	return false, true, false
}

// TrimsReplySpace: the first piece of a reply starts with the space
// SentencePiece writes in front of a piece of text (Mistral); it is dropped.
func (t *ArchTemplate) TrimsReplySpace() bool { return t.Kind == tplMistral }

// ReplyLead: the text in front of a reply's own text when it is written as
// a TEXT segment after the generation prompt (/v1/decide's options).
func (t *ArchTemplate) ReplyLead() string {
	if t.Kind == tplMistral {
		return " "
	}
	return ""
}

// messagesError: the messages the template takes. Mistral's raises an
// exception for any role but user and assistant, and unless they alternate
// from a user message.
func (t *ArchTemplate) messagesError(msgs []Message) string {
	if t.Kind != tplMistral {
		return ""
	}
	for i, m := range msgs {
		if m.Role != "user" && m.Role != "assistant" {
			return "this model's chat template takes only user and assistant messages"
		}
		if (m.Role == "user") != (i%2 == 0) {
			return "this model's chat template needs user and assistant messages in turn, from a user message"
		}
	}
	return ""
}

// segBuilder collects token ids and text pieces into segments.
type segBuilder struct {
	segs []Segment
	toks []uint32
}

func (b *segBuilder) tok(ids ...uint32) { b.toks = append(b.toks, ids...) }

func (b *segBuilder) text(s string) {
	if s == "" {
		return
	}
	b.flush()
	b.segs = append(b.segs, Segment{Kind: segText, Text: []byte(s)})
}

// named: the one token whose text this is
func (b *segBuilder) named(s string) {
	b.flush()
	b.segs = append(b.segs, Segment{Kind: segNamed, Text: []byte(s)})
}

func (b *segBuilder) flush() {
	if len(b.toks) > 0 {
		b.segs = append(b.segs, Segment{Kind: segTokens, Tokens: b.toks})
		b.toks = nil
	}
}

func (b *segBuilder) done() []Segment {
	b.flush()
	return b.segs
}

// render writes the messages; with openLast the last one (a user message) is
// left open: nothing closes it, so more text can follow in the same turn.
func (t *ArchTemplate) render(b *segBuilder, msgs []Message, openLast bool) {
	id := t.IDs
	switch t.Kind {
	case tplLlama31, tplLlama30:
		bos, sh, eh, eot := id[0], id[1], id[2], id[3]
		b.tok(bos)
		if t.Kind == tplLlama31 {
			sys := ""
			if len(msgs) > 0 && msgs[0].Role == "system" {
				sys, msgs = strings.TrimSpace(msgs[0].Content), msgs[1:]
			}
			b.tok(sh)
			b.text("system")
			b.tok(eh)
			b.text(llama31SystemText)
			b.text(sys)
			b.tok(eot)
		}
		for i, m := range msgs {
			b.tok(sh)
			b.text(m.Role)
			b.tok(eh)
			b.text("\n\n")
			if openLast && i == len(msgs)-1 {
				b.text(strings.TrimLeftFunc(m.Content, unicode.IsSpace))
				break
			}
			b.text(strings.TrimSpace(m.Content))
			b.tok(eot)
		}
	case tplR1, tplR1Think:
		bos, user, asst, eos := id[0], id[1], id[2], id[3]
		if t.Kind == tplR1Think {
			eos = id[4]
		}
		b.tok(bos)
		var sys []string
		for _, m := range msgs {
			if m.Role == "system" {
				sys = append(sys, m.Content)
			}
		}
		b.text(strings.Join(sys, "\n\n"))
		for _, m := range msgs {
			switch m.Role {
			case "user":
				b.tok(user)
				b.text(m.Content)
			case "assistant":
				c := m.Content
				if j := strings.LastIndex(c, "</think>"); j >= 0 {
					c = c[j+len("</think>"):]
				}
				b.tok(asst)
				b.text(c)
				b.tok(eos)
			}
		}
	case tplMistral:
		bos, inst, einst, eos := id[0], id[1], id[2], id[3]
		b.tok(bos)
		for i, m := range msgs {
			if m.Role == "assistant" {
				if m.Content != "" {
					b.text(" " + m.Content)
				}
				if openLast && i == len(msgs)-1 {
					break
				}
				b.tok(eos)
				continue
			}
			b.tok(inst)
			if openLast && i == len(msgs)-1 {
				b.text("  " + m.Content)
				break
			}
			b.text("  " + m.Content + " ")
			b.tok(einst)
		}
	case tplGranite:
		sor, eor, eot := id[0], id[1], id[2]
		sys := graniteSystemText
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, msgs = msgs[0].Content, msgs[1:]
		}
		b.tok(sor)
		b.text("system")
		b.tok(eor)
		b.text(sys)
		b.tok(eot)
		b.text(" ")
		for i, m := range msgs {
			b.tok(sor)
			b.text(m.Role)
			b.tok(eor)
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(eot)
			b.text(" ")
		}
	case tplGranite4, tplGranite41, tplGranite30:
		sor, eor, eot := id[0], id[1], id[2]
		sys, have := granite4SystemText, t.Kind == tplGranite4
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, have, msgs = msgs[0].Content, true, msgs[1:]
		}
		if have {
			b.tok(sor)
			b.text("system")
			b.tok(eor)
			b.text(sys)
			b.tok(eot)
			b.text("\n")
		}
		for i, m := range msgs {
			b.tok(sor)
			b.text(m.Role)
			b.tok(eor)
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(eot)
			b.text("\n")
		}
	case tplChatMLTh, tplChatMLBos:
		c16 := id[:]
		if t.Kind == tplChatMLBos { // the BOS, then template 16's ids
			b.tok(c16[0])
			c16 = c16[1:]
		}
		ims, ime, th, eth := c16[0], c16[1], c16[2], c16[3]
		sys := ""
		if len(msgs) > 0 && msgs[0].Role == "system" {
			sys, msgs = msgs[0].Content, msgs[1:]
		}
		b.tok(ims)
		b.text("system\n" + sys)
		b.tok(ime)
		b.text("\n")
		for i, m := range msgs {
			b.tok(ims)
			b.text(m.Role + "\n")
			c := m.Content
			if m.Role == "assistant" {
				if j := strings.LastIndex(c, "</think>"); j >= 0 {
					c = c[j+len("</think>"):]
				}
				b.tok(th, eth) // the template keeps white space in front of the answer
				c = strings.TrimRightFunc(c, unicode.IsSpace)
			}
			b.text(c)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(ime)
			b.text("\n")
		}
	case tplQwen4:
		// the file's template (preserve_thinking true, no tools): the system
		// turn with the effort, then every message as it is, an assistant's
		// reasoning (up to its last </think>) between <think> and </think>
		ims, ime, th, eth := id[0], id[1], id[2], id[3]
		b.tok(ims)
		b.text("system\nReasoning effort is set to " + t.qwen4Effort() + ".")
		b.tok(ime)
		b.text("\n")
		for i, m := range msgs {
			role := m.Role
			if role == "developer" {
				role = "system"
			}
			b.tok(ims)
			switch role {
			case "assistant":
				r, c := splitThink(m.Content)
				b.text("assistant\n")
				b.tok(th)
				b.text(r)
				b.tok(eth)
				b.text(c)
			case "tool":
				b.text("tool\n" + m.Content + "\n")
			default:
				b.text(role + "\n" + m.Content)
			}
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(ime)
			b.text("\n")
		}
	case tplPhi4:
		role := map[string]uint32{"user": id[0], "assistant": id[2], "system": id[3]}
		for i, m := range msgs {
			b.tok(role[m.Role])
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(id[1])
		}
	case tplGemma4, tplGemma4N:
		bos, turn, eot := id[0], id[1], id[2]
		b.tok(bos)
		if t.Think { // the switch is a token at the start of the system message
			b.tok(turn)
			b.text("system\n")
			b.named("<|think|>")
			c := "\n"
			if len(msgs) > 0 && !openLast && (msgs[0].Role == "system" || msgs[0].Role == "developer") {
				c += strings.TrimSpace(msgs[0].Content)
				msgs = msgs[1:]
			}
			b.text(c)
			b.tok(eot)
			b.text("\n")
		}
		for i, m := range msgs {
			role, c := m.Role, strings.TrimSpace(m.Content)
			if role == "assistant" {
				role, c = "model", gemmaStripThought(m.Content, t.Think)
			}
			if i == 0 || role != "model" || msgs[i-1].Role != "assistant" {
				b.tok(turn)
				b.text(role + "\n")
			}
			if openLast && i == len(msgs)-1 {
				b.text(strings.TrimLeftFunc(m.Content, unicode.IsSpace))
				break
			}
			b.text(c)
			if i+1 < len(msgs) && role == "model" && msgs[i+1].Role == "assistant" {
				continue
			}
			b.tok(eot)
			b.text("\n")
		}
	case tplGptOss:
		start, msg, end, ch := id[0], id[1], id[2], id[3]
		b.tok(start)
		b.text("system")
		b.tok(msg)
		b.text(harmonySystem(t.date(), t.Effort))
		b.tok(end)
		if len(msgs) > 0 && (msgs[0].Role == "system" || msgs[0].Role == "developer") {
			if c := msgs[0].Content; c != "" {
				b.tok(start)
				b.text("developer")
				b.tok(msg)
				b.text("# Instructions\n\n" + c + "\n\n")
				b.tok(end)
			}
			msgs = msgs[1:]
		}
		for i, m := range msgs {
			last := openLast && i == len(msgs)-1
			switch m.Role {
			case "user":
				b.tok(start)
				b.text("user")
				b.tok(msg)
				b.text(m.Content)
			case "assistant":
				b.tok(start)
				b.text("assistant")
				b.tok(ch)
				b.text("final")
				b.tok(msg)
				b.text(stripThink(m.Content))
			default:
				continue
			}
			if !last {
				b.tok(end)
			}
		}
	case tplMuse:
		bos, start, msg, eot := id[0], id[1], id[2], id[3]
		instr := ""
		if len(msgs) > 0 && (msgs[0].Role == "system" || msgs[0].Role == "developer") {
			instr, msgs = msgs[0].Content, msgs[1:]
		}
		b.tok(bos, start)
		b.text("system")
		b.tok(msg)
		b.text(museSystem(t.date(), t.Effort, instr))
		b.tok(eot)
		for i, m := range msgs {
			b.tok(start)
			c := m.Content
			if m.Role == "assistant" {
				b.text("assistant to=user")
				c = stripThink(c)
			} else {
				b.text(m.Role)
			}
			b.tok(msg)
			b.text(museEsc.Replace(c))
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(eot)
		}
	case tplInkling:
		system, text, end, user, done := id[0], id[1], id[2], id[3], id[4]
		effort := func() {
			b.tok(system, text)
			b.text("Thinking effort level: " + inklingEfforts[t.Effort])
			b.tok(end)
		}
		said := false
		for i, m := range msgs {
			if m.Role != "system" && m.Role != "developer" && !said {
				said = true
				effort()
			}
			c := m.Content
			switch m.Role {
			case "user":
				b.tok(user)
			case "assistant":
				b.tok(user + 1) // <|message_model|>
				c = stripThink(c)
			default:
				b.tok(system)
			}
			b.tok(text)
			b.text(c)
			if openLast && i == len(msgs)-1 {
				return
			}
			b.tok(end)
			if m.Role == "assistant" {
				b.tok(done)
			}
		}
		if !said {
			effort()
		}
	case tplPhi4Sep:
		for i, m := range msgs {
			b.tok(id[0])
			b.text(m.Role)
			b.tok(id[1])
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(id[2])
		}
	case tplDeepSeek:
		user, asst, th, eos, system := id[1], id[2], id[3], id[4], id[5]
		piece := "" // what stands between two tokens is one text
		tok := func(ids ...uint32) {
			b.text(piece)
			piece = ""
			b.tok(ids...)
		}
		b.tok(id[0])
		if t.Think {
			b.tok(system)
			piece = "Reasoning Effort: " + deepseekEfforts[t.Effort] + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
		}
		for i, m := range msgs {
			before := "" // the role before it, none for a first system message
			if i > 1 || i == 1 && msgs[0].Role == "user" {
				before = msgs[i-1].Role
			}
			switch m.Role {
			case "user": // those in a row are one turn
				if before == "user" {
					piece += "\n\n"
				} else {
					tok(user)
				}
				piece += m.Content
			case "assistant":
				if before != "" && before != "assistant" {
					tok(asst, th+1)
				}
				c := m.Content
				if j := strings.LastIndex(c, "</think>"); j >= 0 {
					c = c[j+len("</think>"):]
				}
				piece += c
				tok(eos)
			default:
				if i > 0 || !t.Think {
					tok(system)
				}
				piece += m.Content
			}
		}
		b.text(piece)
	default: // ChatML
		ims, ime := id[0], id[1]
		if (t.Kind == tplQwen25 || t.Kind == tplSmolLM) && (len(msgs) == 0 || msgs[0].Role != "system") {
			b.tok(ims)
			if t.Kind == tplSmolLM {
				b.text(smolSystemText)
			} else {
				b.text(qwen25SystemText)
			}
			b.tok(ime)
			b.text("\n")
		}
		for i, m := range msgs {
			b.tok(ims)
			b.text(m.Role + "\n")
			if t.Kind == tplQwen3N && m.Role == "assistant" {
				m.Content = stripThink(m.Content)
			}
			b.text(m.Content)
			if openLast && i == len(msgs)-1 {
				break
			}
			b.tok(ime)
			b.text("\n")
		}
	}
}

// closeUser ends an open user turn (render with openLast).
func (t *ArchTemplate) closeUser(b *segBuilder) {
	switch t.Kind {
	case tplLlama31, tplLlama30:
		b.tok(t.IDs[3])
	case tplPhi4Sep:
		b.tok(t.IDs[2])
	case tplQwen25, tplChatML, tplSmolLM, tplQwen3N:
		b.tok(t.IDs[1])
		b.text("\n")
	case tplMistral:
		b.text(" ")
		b.tok(t.IDs[2])
	case tplGranite:
		b.tok(t.IDs[2])
		b.text(" ")
	case tplGranite4, tplGranite41, tplGranite30:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplChatMLTh, tplQwen4:
		b.tok(t.IDs[1])
		b.text("\n")
	case tplChatMLBos:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplPhi4:
		b.tok(t.IDs[1])
	case tplGemma4, tplGemma4N:
		b.tok(t.IDs[2])
		b.text("\n")
	case tplGptOss:
		b.tok(t.IDs[2])
	case tplMuse:
		b.tok(t.IDs[3])
	case tplInkling:
		b.tok(t.IDs[2])
	}
}

// generationPrompt starts the assistant's reply.
func (t *ArchTemplate) generationPrompt(b *segBuilder) {
	switch t.Kind {
	case tplLlama31, tplLlama30:
		b.tok(t.IDs[1])
		b.text("assistant")
		b.tok(t.IDs[2])
		b.text("\n\n")
	case tplR1:
		b.tok(t.IDs[2])
	case tplR1Think:
		b.tok(t.IDs[2], t.IDs[3])
		b.text("\n")
	case tplMistral: // the user turn's [/INST] starts the reply
	case tplGranite, tplGranite4, tplGranite41, tplGranite30:
		b.tok(t.IDs[0])
		b.text("assistant")
		b.tok(t.IDs[1])
	case tplChatMLTh, tplChatMLBos:
		id := t.IDs[:]
		if t.Kind == tplChatMLBos {
			id = id[1:]
		}
		b.tok(id[0])
		b.text("assistant\n")
		b.tok(id[2])
		if t.Think {
			b.text("\n")
		} else {
			b.tok(id[3])
		}
	case tplQwen4:
		b.tok(t.IDs[0])
		b.text("assistant\n")
		b.tok(t.IDs[2])
		if t.qwen4Effort() == "off" {
			b.tok(t.IDs[3])
		}
	case tplPhi4:
		b.tok(t.IDs[2])
	case tplPhi4Sep:
		b.tok(t.IDs[0])
		b.text("assistant")
		b.tok(t.IDs[1])
	case tplGemma4, tplGemma4N:
		b.tok(t.IDs[1])
		b.text("model\n")
		if t.Kind == tplGemma4 && !t.Think { // (with thinking on the model opens its thoughts itself)
			b.tok(t.IDs[3])
			b.text("thought\n")
			b.tok(t.IDs[4])
		}
	case tplGptOss:
		b.tok(t.IDs[0])
		b.text("assistant")
		if t.Answer {
			b.tok(t.IDs[3])
			b.text("final")
			b.tok(t.IDs[1])
		}
	case tplMuse:
		b.tok(t.IDs[1])
		b.text("assistant")
		if t.Answer {
			b.text(" to=user")
			b.tok(t.IDs[2])
		}
	case tplDeepSeek:
		if t.Think {
			b.tok(t.IDs[2], t.IDs[3])
		} else {
			b.tok(t.IDs[2], t.IDs[3]+1)
		}
	case tplInkling: // the model names its message
		if t.Answer {
			b.tok(t.IDs[3]+1, t.IDs[1])
		}
	default:
		b.tok(t.IDs[0])
		b.text("assistant\n")
	}
}

// Prompt renders a whole conversation and the generation prompt.
func (t *ArchTemplate) Prompt(msgs []Message) []Segment {
	var b segBuilder
	t.render(&b, msgs, false)
	t.generationPrompt(&b)
	return b.done()
}

// OpenPrompt renders the messages with the last (user) message left open,
// and the segments that close it and start the reply (Muse Glimmer: the
// message to the user, Inkling 2: a message of text, whose text comes next).
func (t *ArchTemplate) OpenPrompt(msgs []Message) (prefix, reply []Segment) {
	var b, r segBuilder
	t.render(&b, msgs, true)
	t.closeUser(&r)
	a := *t
	a.Answer = t.Kind == tplMuse || t.Kind == tplInkling
	a.generationPrompt(&r)
	return b.done(), r.done()
}

// effort: the reasoning effort the prompt names, for templates that have one
func (t *ArchTemplate) effort() string {
	if t.Kind == tplGptOss {
		if t.Effort == "" {
			return "medium"
		}
		return t.Effort
	}
	if t.Kind == tplMuse {
		if t.Effort == "" {
			return "xhigh"
		}
		return t.Effort
	}
	if t.Kind == tplInkling || t.Kind == tplDeepSeek {
		if t.Effort == "" {
			return "high"
		}
		return t.Effort
	}
	return t.qwen4Effort()
}

// hasDate: the prompt carries the date
func (t *ArchTemplate) hasDate() bool { return t.Kind == tplGptOss || t.Kind == tplMuse }

// qwen4Effort: the reasoning effort Qwen4's system turn names
func (t *ArchTemplate) qwen4Effort() string {
	if t.Effort == "" {
		return "off"
	}
	return t.Effort
}

// gemmaStripThought: an assistant message without its thought channels, as
// Gemma 4's template writes earlier answers (strip_thinking): of each piece
// up to a <channel|>, the text before its <|channel>; then trimmed. With
// thinking on, thoughts as gemmaFilter gave them to the client go too: all up to
// the last </think>. With it off that is text, as tie-exact/0.2 has it.
func gemmaStripThought(s string, think bool) string {
	if i := strings.LastIndex(s, "</think>"); think && i >= 0 {
		s = s[i+len("</think>"):]
	}
	var r strings.Builder
	for _, part := range strings.Split(s, "<channel|>") {
		if j := strings.Index(part, "<|channel>"); j >= 0 {
			part = part[:j]
		}
		r.WriteString(part)
	}
	return strings.TrimSpace(r.String())
}

// harmonySystem: gpt-oss's system message as its template writes it with no
// tools (model identity, knowledge cutoff, today's date, the reasoning
// effort, the channels).
func harmonySystem(date, effort string) string {
	if effort == "" {
		effort = "medium"
	}
	return "You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: " +
		date + "\n\nReasoning: " + effort +
		"\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message."
}

// museEsc breaks what Muse Glimmer's special tokens and media placeholders look
// like in a caller's text, as the file's template does (its macro esc). A
// special token's text in a message is never that token anyway: contents go
// as text.
var museEsc = strings.NewReplacer(rules.Escapes[1]...)

// museStrength: the words the template puts for "Reasoning effort" in the instructions
var museStrength = strings.NewReplacer(rules.Escapes[3]...)

// museEfforts: reasoning_effort as the number the system message names
var museEfforts = map[string]string{"low": "8", "medium": "32", "high": "256", "xhigh": "512", "": "512"}

// inklingEfforts: reasoning_effort as the number the system message names
var inklingEfforts = map[string]string{"none": "0", "minimal": "0.1", "low": "0.2", "medium": "0.7", "high": "0.9",
	"xhigh": "0.99", "max": "0.99", "": "0.9"}

// deepseekEfforts: reasoning_effort as the number DeepSeek V4.1's prompt names
var deepseekEfforts = map[string]string{"minimal": "50", "low": "50", "medium": "75", "high": "75", "xhigh": "75", "max": "100", "": "75"}

// museSystem: Muse Glimmer's system message as its template writes it with no
// tools: model identity, knowledge cutoff, the date, the instructions, the
// reasoning strength (unless the instructions name one), the recipients.
func museSystem(date, effort, instr string) string {
	s := "You are an open source large language model trained by Meta Superintelligence Labs\n\n" +
		"Knowledge cutoff: 2026-02-28.\n\nCurrent date: " + date + "."
	instr = museStrength.Replace(museEsc.Replace(instr))
	if instr != "" {
		s += "\n\n" + instr
	}
	if !strings.Contains(asciiLower(instr), "reasoning strength:") {
		s += "\n\nReasoning strength: " + museEfforts[effort] + "."
	}
	return s + "\n\nUse the appropriate recipient for each message:\n\n" +
		"- \"self\": private reasoning and tool planning.\n" +
		"- \"commentary\": user-visible intermediate updates while the assistant will continue working, " +
		"including messages sent to the user before or between tool calls.\n" +
		"- \"user\": messages that end the assistant turn, such as a completed response or clarification question " +
		"that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" +
		"# Valid recipients: \"self\", \"commentary\", \"user\"."
}

// asciiLower: s with A-Z in lower case, every other byte as it is
func asciiLower(s string) string {
	b := []byte(s)
	for i, c := range b {
		if c >= 'A' && c <= 'Z' {
			b[i] = c + 32
		}
	}
	return string(b)
}

// date: the date the prompt carries
func (t *ArchTemplate) date() string {
	if t.Date != "" {
		return t.Date
	}
	return harmonyDate()
}

// harmonyDate: today's date in UTC as the template's strftime_now("%Y-%m-%d"),
// or TIE_DATE when it holds a date of that shape (the engine's CLI reads the
// same variable).
func harmonyDate() string {
	if d := settings.Get("TIE_DATE"); len(d) == 10 {
		return d
	}
	return time.Now().UTC().Format("2006-01-02")
}

// replyFilter turns a reply's tokens into the text the client gets.
type replyFilter interface {
	cut(id uint32, b []byte) []byte
}

// NewFilter: the reply filter of the template, or nil (the text as it is).
// gpt-oss: harmonyFilter; Muse Glimmer: museFilter; Inkling 2: inklingFilter;
// Gemma 4 with thinking on: gemmaFilter.
func (t *ArchTemplate) NewFilter(think bool) replyFilter {
	state := 0
	if t.Answer { // the message is open
		state = 2
	}
	if t.Kind == tplMuse {
		return &museFilter{start: t.IDs[1], msg: t.IDs[2], eot: t.IDs[3], eom: t.IDs[4], think: think, state: state}
	}
	if t.Kind == tplInkling {
		return &inklingFilter{text: t.IDs[1], end: t.IDs[2], thinking: t.IDs[5], think: think, state: state}
	}
	if (t.Kind == tplGemma4 || t.Kind == tplGemma4N) && think {
		return &gemmaFilter{}
	}
	if t.Kind != tplGptOss {
		return nil
	}
	return &harmonyFilter{start: t.IDs[0], msg: t.IDs[1], end: t.IDs[2], ch: t.IDs[3], think: think, state: state, fin: state / 2}
}

// harmonyFilter: a gpt-oss reply is messages, <|channel|>NAME<|message|>TEXT
// <|end|><|start|>assistant...; the client gets the text of the final channel
// and, with thinking on (think / enable_thinking), the other channels' text
// too, each between "<think>\n" and "\n</think>\n\n" (the shape of a Qwen3
// reply with thinking). Control tokens are never written. The engine's CLI
// does the same (main go_emit).
type harmonyFilter struct {
	start, msg, end, ch uint32
	think               bool
	state               int // 0 outside a message, 1 after <|channel|>, 2 writing, 3 not writing
	fin                 int // the channel: 2 its name not seen yet, 1 final, 0 another
}

func (f *harmonyFilter) cut(id uint32, b []byte) []byte {
	switch id {
	case f.ch:
		f.state, f.fin = 1, 2
		return nil
	case f.msg:
		if f.state != 1 {
			return nil
		}
		if f.fin == 1 {
			f.state = 2
			return nil
		}
		if f.think {
			f.state = 2
			return []byte("<think>\n")
		}
		f.state = 3
		return nil
	case f.end, f.start:
		var out []byte
		if f.state == 2 && f.fin != 1 {
			out = []byte("\n</think>\n\n")
		}
		f.state = 0
		return out
	}
	switch f.state {
	case 1:
		if f.fin == 2 {
			f.fin = 0
			if string(b) == "final" {
				f.fin = 1
			}
		}
		return nil
	case 2:
		return b
	}
	return nil
}

// gemmaFilter: a Gemma 4 reply with thinking on is <|channel>thought\nTHOUGHTS
// <channel|>TEXT; the client gets both, the thoughts framed as harmonyFilter
// frames another channel's, without an empty line at their end. The tokens are
// told by their text: the E2B's and E4B's READY doesn't name them. The engine's
// CLI does the same (main go_emit).
type gemmaFilter struct {
	state int  // 0 text, 1 the channel's name, 2 thoughts
	line  bool // the thoughts so far end a line
}

func (f *gemmaFilter) cut(_ uint32, b []byte) []byte {
	switch string(b) {
	case "<|channel>":
		f.state, f.line = 1, true
		return []byte("<think>\n")
	case "<channel|>":
		was := f.state
		if f.state = 0; was == 0 {
			return nil
		}
		if f.line {
			return []byte("</think>\n\n")
		}
		return []byte("\n</think>\n\n")
	}
	if f.state == 1 {
		i := bytes.IndexByte(b, '\n')
		if i < 0 {
			return nil
		}
		b, f.state = b[i+1:], 2
	}
	if len(b) > 0 {
		f.line = b[len(b)-1] == '\n'
	}
	return b
}

// inklingFilter: an Inkling 2 reply is messages, <|message_model|>CONTENT
// TEXT<|end_message|>; the client gets the text of those whose content is
// <|content_text|> and, with thinking on, of <|content_thinking|>, framed as
// harmonyFilter frames another channel's; no other content (a tool call). The
// engine's CLI does the same (main go_emit).
type inklingFilter struct {
	text, end, thinking uint32
	think               bool
	state               int // 0 outside a message's text, 1 thoughts, 2 an answer's, 3 not writing
}

func (f *inklingFilter) cut(id uint32, b []byte) []byte {
	switch id {
	case f.text:
		f.state = 2
		return nil
	case f.thinking:
		if f.think {
			f.state = 1
			return []byte("<think>\n")
		}
		f.state = 3
		return nil
	case f.end:
		thoughts := f.state == 1
		f.state = 0
		if thoughts {
			return []byte("\n</think>\n\n")
		}
		return nil
	}
	if f.state == 1 || f.state == 2 {
		return b
	}
	return nil
}

// museFilter: a Muse Glimmer reply is messages, " to=NAME<|message|>TEXT<|eom|>
// <|start|>assistant to=NAME<|message|>TEXT<|eot|>; the client gets the text of
// all but those to "self", its reasoning, a blank line between two of them,
// and with thinking on the reasoning too, framed as harmonyFilter does.
// Control tokens and headers are never written. The engine's CLI does the
// same (main go_emit).
type museFilter struct {
	start, msg, eot, eom uint32
	think                bool
	header               []byte // the message's header so far
	state                int    // 0 in a header, 2 writing, 3 not writing
	self, shown          bool   // the message goes to "self"; one to the user has begun
}

func (f *museFilter) cut(id uint32, b []byte) []byte {
	switch id {
	case f.msg:
		if f.state != 0 {
			return nil
		}
		f.state, f.self = 2, strings.HasSuffix(string(f.header), "to=self")
		switch {
		case f.self && f.think:
			return []byte("<think>\n")
		case f.self:
			f.state = 3
		case f.shown:
			return []byte("\n\n")
		default:
			f.shown = true
		}
		return nil
	case f.start, f.eot, f.eom:
		var out []byte
		if f.state == 2 && f.self {
			out = []byte("\n</think>\n\n")
		}
		f.state, f.header = 0, f.header[:0]
		return out
	}
	if f.state == 0 {
		f.header = append(f.header, b...)
	}
	if f.state == 2 {
		return b
	}
	return nil
}
