package main

// Qwen3 chat template, built in the front end as worker segments: special
// tokens and role names as token ids, message contents as raw text that the
// engine encodes with its BPE (the same encoder the CLI uses for -p).
//
//   <|im_start|>{role}\n{content}<|im_end|>\n     for every message
//   <|im_start|>assistant\n                         generation prompt
//   <think>\n\n</think>\n\n                         unless thinking is enabled
//
// As in the official Qwen3 template, earlier assistant messages keep only the
// text after their last </think> (leading newlines removed). For a single
// user message without thinking this produces exactly the tokens of the CLI's
// `asm-llm -p TEXT` (tok_build_chat_prompt).
//
// .asmbin v3 models (Qwen3.5) use the same layout with their own token ids,
// which the engine reports in its READY frame (BuildPromptFor); with thinking
// enabled their prompt ends in "<think>\n".

import (
	"fmt"
	"net/http"
	"strings"
	"time"
)

const (
	tokImStart    = 151644
	tokImEnd      = 151645
	tokThinkStart = 151667
	tokThinkEnd   = 151668
	tokNL         = 198
	tokNL2        = 271
	tokSystem     = 8948 // "system"
	tokUser       = 872  // "user"
	tokAssistant  = 77091
)

// Message is one validated chat message.
type Message struct {
	Role    string // system | user | assistant
	Content string
}

// roleToken: the roles a request may use (the Qwen3 id of each role name).
var roleToken = map[string]uint32{"system": tokSystem, "user": tokUser, "assistant": tokAssistant}

// stripThink returns an assistant message's visible answer.
func stripThink(s string) string {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		s = strings.TrimLeft(s[i+len("</think>"):], "\n")
	}
	return s
}

// splitThink: an assistant message's reasoning and its answer, both trimmed.
func splitThink(s string) (reasoning, answer string) {
	if i := strings.LastIndex(s, "</think>"); i >= 0 {
		reasoning = strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(s[:i]), "<think>"))
		s = s[i+len("</think>"):]
	}
	return reasoning, strings.TrimSpace(s)
}

// effortText: what Qwen3.8's template says of each reasoning effort. Its
// default is xhigh, "high" is another name for it, and "medium" says nothing.
var effortText = map[string]string{
	"": effortXhigh, "xhigh": effortXhigh, "high": effortXhigh, "medium": "",
	"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.",
}

const effortXhigh = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, " +
	"consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."

// TemplateIDs are the template token ids of an .asmbin v3 model (Qwen3.5),
// from the engine's READY frame. Limit is the number of ids the engine may
// generate. ThinkNL: with thinking enabled the prompt ends in "<think>\n"
// (Qwen3.5); Qwen3 appends nothing. NoThink: the template opens no think
// block at all (Qwen3-Next Instruct and Coder), with thinking on or off.
// KeepThink: every earlier assistant message has its think block, empty or
// not (Ornith 1.5, Qwen3.8). SysEffort: with thinking on the system turn
// starts with the reasoning effort (Qwen3.8); Effort is the one asked for.
// Coder: calls are Qwen3-Coder's, 1 Next's, 2 the 30B's.
type TemplateIDs struct {
	ImStart, ImEnd, ThinkStart, ThinkEnd, User, Assistant, NL, NL2, Limit uint32
	ThinkNL, NoThink, KeepThink, SysEffort                                bool
	Coder                                                                 int
	Effort                                                                string
}

// qwen3IDs is the template of v1 / v2 models (their READY frame has no ids).
var qwen3IDs = TemplateIDs{ImStart: tokImStart, ImEnd: tokImEnd, ThinkStart: tokThinkStart, ThinkEnd: tokThinkEnd,
	User: tokUser, Assistant: tokAssistant, NL: tokNL, NL2: tokNL2}

// BuildPrompt renders messages (roles already validated) as segments with
// the Qwen3 ids.
func BuildPrompt(msgs []Message, think bool) []Segment {
	return buildPrompt(&qwen3IDs, tokSystem, msgs, think)
}

// BuildPromptFor renders messages for the model the engine loaded: the Qwen3
// template, or for a v3 model the same layout with the ids of its READY
// frame. A v3 frame has no id for "system", so that role name is sent as
// text for the engine to encode. For one user message this gives the tokens
// of the CLI's `asm-llm -p TEXT`, with and without --think.
//
// A Llama 3.x / Qwen2 GGUF file has a template of its own (archtmpl.go);
// ReadyInfo.thinking says which of them have a thinking switch.
func BuildPromptFor(info ReadyInfo, msgs []Message, think bool) []Segment {
	if info.Arch != nil {
		a := *info.Arch
		a.Think = think
		return a.Prompt(msgs)
	}
	if info.Tmpl == nil {
		return BuildPrompt(msgs, think)
	}
	return buildPrompt(info.Tmpl, 0, msgs, think)
}

// buildPrompt: system is the id of "system", 0 = send the role name as text.
func buildPrompt(ids *TemplateIDs, system uint32, msgs []Message, think bool) []Segment {
	segs, toks := renderMessages(ids, system, msgs, false, think)
	toks = append(toks, generationPrompt(ids, think)...)
	return append(segs, Segment{Kind: segTokens, Tokens: toks})
}

// generationPrompt: the assistant header, with the think block closed unless
// thinking is on.
func generationPrompt(ids *TemplateIDs, think bool) []uint32 {
	toks := []uint32{ids.ImStart, ids.Assistant, ids.NL}
	if ids.NoThink {
		return toks
	}
	if !think {
		toks = append(toks, ids.ThinkStart, ids.NL2, ids.ThinkEnd, ids.NL2)
	} else if ids.ThinkNL {
		toks = append(toks, ids.ThinkStart, ids.NL)
	}
	return toks
}

// preserve: a request says whether earlier answers keep their thoughts, as Qwen3.6's makers let it (their template's
// preserve_thinking; without it they lose them).  False: the model does otherwise, and has no such switch here.
func (s *Server) preserve(info *ReadyInfo, asked *bool) bool {
	keeps := info.Tmpl != nil && info.Tmpl.KeepThink || info.Arch != nil && info.Arch.Kind == tplQwen4
	if asked == nil || *asked == keeps {
		return true
	}
	if keeps || info.Tmpl == nil || !info.Tmpl.ThinkNL || !s.cfg.preserves {
		return false
	}
	t := *info.Tmpl
	t.KeepThink = true
	info.Tmpl = &t
	return true
}

// withReasoning gives earlier answers the thoughts that a client sends beside them (reasoning_content), for a model whose template
// keeps them; the others' drop them, as those in the text.
func withReasoning(info *ReadyInfo, msgs []Message, in []chatMessage) {
	if (info.Tmpl == nil || !info.Tmpl.KeepThink) && (info.Arch == nil || info.Arch.Kind != tplQwen4) {
		return
	}
	for i := range msgs {
		if r := in[i].ReasoningContent; msgs[i].Role == "assistant" && r != "" {
			msgs[i].Content = "<think>\n" + r + "\n</think>\n\n" + msgs[i].Content
		}
	}
}

// templateFor: the ids of the model the engine loaded and its "system" id
// (0 = the role name goes as text).
func templateFor(info ReadyInfo) (*TemplateIDs, uint32) {
	if info.Tmpl == nil {
		return &qwen3IDs, tokSystem
	}
	return info.Tmpl, 0
}

// openPrompt renders the messages with the last (user) message left open,
// and the segments that close it and start the reply with thinking off.
func openPrompt(info ReadyInfo, msgs []Message) (prefix, reply []Segment) {
	if info.Arch != nil {
		return info.Arch.OpenPrompt(msgs)
	}
	ids, system := templateFor(info)
	segs, n := openPromptIDs(ids, system, msgs)
	return segs[:n:n], segs[n:]
}

// openPromptIDs is openPrompt for a template of ids: both parts, and how many segments the first has.
func openPromptIDs(ids *TemplateIDs, system uint32, msgs []Message) ([]Segment, int) {
	prefix, toks := renderMessages(ids, system, msgs, true, false)
	if len(toks) > 0 {
		prefix = append(prefix, Segment{Kind: segTokens, Tokens: toks})
	}
	return append(prefix, Segment{Kind: segTokens, Tokens: append([]uint32{ids.ImEnd, ids.NL}, generationPrompt(ids, false)...)}), len(prefix)
}

// templateError: the engine loaded a file whose template kind this server
// does not know (a newer engine).
func templateError(info ReadyInfo) *apiError {
	if info.Arch == nil || info.Arch.Known() {
		return nil
	}
	return &apiError{http.StatusInternalServerError, "server_error", "unsupported_template", "",
		fmt.Sprintf("the engine reports chat template kind %d, which this server cannot render", info.Arch.Kind)}
}

// promptDate settles the day that the prompt carries, "" for a template that has none: the one asked for, or
// today, once, so that the prompt and its receipt name the same.
func promptDate(info *ReadyInfo, asked *string) (string, *apiError) {
	if info.Arch == nil || !info.Arch.hasDate() {
		if asked != nil {
			return "", badRequest("prompt_date", "unsupported_parameter", "this model's prompt carries no date")
		}
		return "", nil
	}
	a := *info.Arch
	a.Date = harmonyDate()
	if asked != nil {
		if _, err := time.Parse(time.DateOnly, *asked); err != nil {
			return "", badRequest("prompt_date", "invalid_value", "prompt_date must be a date, YYYY-MM-DD")
		}
		a.Date = *asked
	}
	info.Arch = &a
	return a.Date, nil
}

// messagesError: messages the file's template refuses (Mistral: only user
// and assistant, in turn).
func messagesError(info ReadyInfo, msgs []Message, param string) *apiError {
	if info.Arch == nil {
		return nil
	}
	if msg := info.Arch.messagesError(msgs); msg != "" {
		return badRequest(param, "invalid_value", "%s", msg)
	}
	return nil
}

// replyLead: what goes in front of reply text sent as a TEXT segment.
func replyLead(info ReadyInfo) string {
	if info.Arch == nil {
		return ""
	}
	return info.Arch.ReplyLead()
}

// renderMessages renders the turns; toks are the ids not yet in a segment.
// With openLast the last message is left open: its closing <|im_end|>\n is
// not added, so more text can follow in the same turn.
func renderMessages(ids *TemplateIDs, system uint32, msgs []Message, openLast, think bool) (segs []Segment, toks []uint32) {
	flush := func() {
		if len(toks) > 0 {
			segs = append(segs, Segment{Kind: segTokens, Tokens: toks})
			toks = nil
		}
	}
	text := func(s string) {
		flush()
		segs = append(segs, Segment{Kind: segText, Text: []byte(s)})
	}
	first := 0
	if e := effortText[ids.Effort]; ids.SysEffort && think && e != "" {
		if len(msgs) > 0 && msgs[0].Role == "system" && !(openLast && len(msgs) == 1) {
			first = 1
			if msgs[0].Content != "" {
				e += "\n\n" + strings.TrimSpace(msgs[0].Content)
			}
		}
		toks = append(toks, ids.ImStart)
		text("system\n" + e)
		toks = append(toks, ids.ImEnd, ids.NL)
	}
	for i := first; i < len(msgs); i++ {
		m := msgs[i]
		content := m.Content
		if m.Role == "assistant" && !ids.KeepThink {
			content = stripThink(content)
		}
		toks = append(toks, ids.ImStart)
		switch {
		case m.Role == "user":
			toks = append(toks, ids.User)
		case m.Role == "assistant":
			toks = append(toks, ids.Assistant)
		case system != 0:
			toks = append(toks, system)
		default:
			flush()
			segs = append(segs, Segment{Kind: segText, Text: []byte(m.Role)})
		}
		toks = append(toks, ids.NL)
		if m.Role == "assistant" && ids.KeepThink {
			r, c := splitThink(content)
			toks = append(toks, ids.ThinkStart)
			text("\n" + r + "\n")
			toks = append(toks, ids.ThinkEnd)
			text("\n\n" + c)
		} else if content != "" {
			flush()
			segs = append(segs, Segment{Kind: segText, Text: []byte(content)})
		}
		if openLast && i == len(msgs)-1 {
			break
		}
		toks = append(toks, ids.ImEnd, ids.NL)
	}
	return segs, toks
}
