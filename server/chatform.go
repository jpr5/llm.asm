package main

import (
	"errors"
	"fmt"
	"log/slog"
	"strconv"
	"strings"

	"llm-asm/server/internal/chatform"
	"llm-asm/server/internal/rules"
)

// chatFormOf is the form of prompt that a model file's own chat template writes, as the engines number it (--chat-form), 0: the
// engine decides by what it knows of the file.  asked: a form by its name or number (TIE_CHAT_FORM).  A template that runs, and writes
// none of TIE's prompts, isn't the end here: a file that was only fine-tuned with another system message still starts, if the
// engine knows its family, and the log says where the prompts differ.
func chatFormOf(path, asked string, log *slog.Logger) (int, error) {
	arch, err := ggufArch(path)
	if err != nil {
		if asked != "" {
			return 0, fmt.Errorf("TIE_CHAT_FORM is for a GGUF file with a chat template, and %s is none: %v", path, err)
		}
		return 0, nil // (an .asmbin file, or none that can be read, which the engine says better)
	}
	if asked != "" {
		var names []string
		for _, f := range chatform.For(arch) {
			if strings.EqualFold(f.Name, asked) || strconv.Itoa(f.Number) == asked {
				log.Info("chat template", "form", f.Name, "by", "TIE_CHAT_FORM")
				return f.Number, nil
			}
			names = append(names, strconv.Quote(f.Name))
		}
		return 0, fmt.Errorf("TIE_CHAT_FORM %q: for a %s file there are %s", asked, arch, strings.Join(names, ", "))
	}
	text, err := ggufText(path, "tokenizer.chat_template")
	if err != nil {
		return 0, nil
	}
	if n := chatform.Marked(text); n > 0 { // the engine reads that itself
		log.Info("chat template", "form", n, "by", "the line that tie build put before it")
		return 0, nil
	}
	m, err := chatform.Find(arch, text, rules.Tools.Template.Text(text))
	switch {
	case errors.Is(err, chatform.ErrArch):
		return 0, nil
	case err != nil:
		log.Warn("the file's chat template can't be compared with the prompts that TIE writes", "why", err,
			"do", "if the model was made for one of them, name it: TIE_CHAT_FORM (docs/USAGE.md, Chat templates)")
		return 0, nil
	case m.Difference != "":
		log.Warn("the file's chat template writes another prompt than TIE will", "where", m.Difference,
			"do", "if the model was made for one of TIE's prompts, name it: TIE_CHAT_FORM (docs/USAGE.md, Chat templates)")
		return 0, nil
	case m.Tools != "":
		log.Warn("the file's chat template writes requests with functions otherwise than TIE", "form", m.Form.Name, "where", m.Tools)
	case m.Think != "":
		log.Warn("the file's chat template writes requests with thinking on otherwise than TIE", "form", m.Form.Name, "where", m.Think)
	case m.But != "":
		log.Info("chat template", "form", m.Form.Name, "by", "its text, the same as TIE's but for one thing", "where", m.But)
	default:
		log.Info("chat template", "form", m.Form.Name, "by", "its text, the same as TIE's")
	}
	return m.Form.Number, nil
}
