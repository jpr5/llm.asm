CT_NOTE The chat templates of the no-OS images, one program per kind (the kind of READY, server/archtmpl.go), assembled into
CT_NOTE both of them: shared/chat.inc (NASM) and aarch64/chat.inc (GAS) read this file and run the programs.
CT_NOTE Every line is a macro call that either assembler reads. A loader of this file sets CT_PASS and includes it
CT_NOTE once per pass: the texts, the programs, the table of kinds. Text of a note: no quotes, no semicolons.
CT_NOTE The programs write what server/archtmpl.go and server/template.go write, segment for segment
CT_NOTE (server/chat_asm_test.go holds them against each other).
CT_NOTE
CT_NOTE CT_ID n: the special token n of READY. It ends the piece of text before it. CT_IDN n: the token whose id is
CT_NOTE one more than that one (Inkling 2: message_model after message_user)
CT_NOTE CT_LIT text, CT_ROLE, CT_BODY how: text into the piece. CT_CUT ends the piece: a piece is one TEXT segment
CT_NOTE CT_ROLE GEMMA: the role, model for an assistant. CT_DATE: today, YYYY-MM-DD
CT_NOTE CT_BODY: the text of the message. RAW as it is, TRIM without white space at its ends, AFTER what follows its
CT_NOTE last end-of-think tag, AFTERTRIM that, trimmed, AFTEREND that without white space at its end, VISIBLE that without leading newlines, REASON what is before the
CT_NOTE tag, without the opening one, THOUGHTS without Gemma thought channels, trimmed, with thinking on what follows its last end-of-think tag. ESC with a space in each
CT_NOTE start of a special token and in the media placeholders, ESCVIS VISIBLE and ESC, INSTR ESC with strength for the
CT_NOTE effort of Reasoning effort, all three Muse Glimmer
CT_NOTE White space at the ends of a message stays, also where the template of a maker cuts it (Qwen3.5 and later): as it was released
CT_NOTE CT_NAME text: the one token whose text this is
CT_NOTE CT_SEP text: the text, but not the first time
CT_NOTE CT_EACH to CT_NEXT: once per message left. CT_TAKE: this message is done with. CT_AGAIN: from the first one again
CT_NOTE CT_WHEN condition to CT_END: only if it holds. They do not nest. FIRSTSYS: the message at hand is a system message
CT_NOTE THINKSYS: that, and thinking is on
CT_NOTE NOSTRENGTH: the piece so far names no reasoning strength
CT_NOTE ANSWER: the reply is JSON (response_format): a program whose replies are messages then opens the answer
CT_NOTE SYSNOTHINK: the message at hand is a system message, and thinking is off. OPENS: it is a user message and the one
CT_NOTE before it is not, JOINS: both are. ANSWERS: it is an assistant message and the one before it is a user message or
CT_NOTE a system message that is not the first message
CT_NOTE NOTSYS1: the message at hand is no system message, or none is left: the first time only
CT_NOTE CT_TURNS: refuse messages that are not user and assistant in turn. CT_DONE: the prompt is complete

CT_TEXT nl
CT_B 10
CT_TEXT nl2
CT_B 10
CT_B 10
CT_TEXT sp
CT_S " "
CT_TEXT sp2
CT_S "  "
CT_TEXT system
CT_S "system"
CT_TEXT system_nl
CT_S "system"
CT_B 10
CT_TEXT assistant
CT_S "assistant"
CT_TEXT assistant_nl
CT_S "assistant"
CT_B 10
CT_TEXT user
CT_S "user"
CT_TEXT llama31
CT_B 10
CT_B 10
CT_S "Cutting Knowledge Date: December 2023"
CT_B 10
CT_S "Today Date: 26 Jul 2024"
CT_B 10
CT_B 10
CT_TEXT qwen25
CT_S "system"
CT_B 10
CT_S "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
CT_TEXT smollm
CT_S "system"
CT_B 10
CT_S "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
CT_TEXT granite3
CT_S "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant."
CT_TEXT granite4
CT_S "You are a helpful assistant. Please ensure responses are professional, accurate, and safe."
CT_TEXT model
CT_S "model"
CT_TEXT model_nl
CT_S "model"
CT_B 10
CT_TEXT gemma_think
CT_S "<|think|>"
CT_TEXT thought_nl
CT_S "thought"
CT_B 10
CT_TEXT harmony1
CT_S "You are ChatGPT, a large language model trained by OpenAI."
CT_B 10
CT_S "Knowledge cutoff: 2024-06"
CT_B 10
CT_S "Current date: "
CT_TEXT harmony2
CT_B 10
CT_B 10
CT_S "Reasoning: medium"
CT_B 10
CT_B 10
CT_S "# Valid channels: analysis, commentary, final. Channel must be included for every message."
CT_TEXT developer
CT_S "developer"
CT_TEXT instructions
CT_S "# Instructions"
CT_B 10
CT_B 10
CT_TEXT final
CT_S "final"
CT_TEXT qwen4_off
CT_S "system"
CT_B 10
CT_S "Reasoning effort is set to off."
CT_TEXT qwen4_high
CT_S "system"
CT_B 10
CT_S "Reasoning effort is set to high."
CT_TEXT effort_xhigh
CT_S "system"
CT_B 10
CT_S "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
CT_S "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
CT_TEXT muse1
CT_S "You are an open source large language model trained by Meta Superintelligence Labs"
CT_B 10
CT_B 10
CT_S "Knowledge cutoff: 2026-02-28."
CT_B 10
CT_B 10
CT_S "Current date: "
CT_TEXT dot
CT_S "."
CT_TEXT muse2
CT_B 10
CT_B 10
CT_S "Reasoning strength: 512."
CT_TEXT muse3
CT_B 10
CT_B 10
CT_S "Use the appropriate recipient for each message:"
CT_B 10
CT_B 10
CT_S "- "
CT_B 34
CT_S "self"
CT_B 34
CT_S ": private reasoning and tool planning."
CT_B 10
CT_S "- "
CT_B 34
CT_S "commentary"
CT_B 34
CT_S ": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls."
CT_B 10
CT_S "- "
CT_B 34
CT_S "user"
CT_B 34
CT_S ": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses."
CT_B 10
CT_B 10
CT_S "# Valid recipients: "
CT_B 34
CT_S "self"
CT_B 34
CT_S ", "
CT_B 34
CT_S "commentary"
CT_B 34
CT_S ", "
CT_B 34
CT_S "user"
CT_B 34
CT_S "."
CT_TEXT to_user
CT_S " to=user"
CT_TEXT inkling_effort
CT_S "Thinking effort level: 0.9"
CT_TEXT deepseek_effort
CT_S "Reasoning Effort: 75 (range 1-100, the higher the value, the more thorough the reasoning)"
CT_B 10
CT_B 10
CT_TEXT end

CT_NOTE ---- 0: Qwen3, and Qwen3.5 with the ids of its READY frame: im_start, im_end, think, end of think, user
CT_NOTE and assistant, newline, two newlines, system (0: as text). CLOSED: thinking is off and the template has think
CT_NOTE blocks. OPENED: thinking is on and the prompt opens the block (Qwen3.5) ----
CT_KIND 0, "qwen3"
CT_EACH
CT_ID 0
CT_WHEN USER
CT_ID 4
CT_END
CT_WHEN ASST
CT_ID 5
CT_END
CT_WHEN SYS_ID
CT_ID 8
CT_END
CT_WHEN SYS_TEXT
CT_LIT system
CT_END
CT_ID 6
CT_WHEN ASST
CT_BODY VISIBLE
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 1
CT_ID 6
CT_NEXT
CT_ID 0
CT_ID 5
CT_ID 6
CT_WHEN CLOSED
CT_ID 2
CT_ID 7
CT_ID 3
CT_ID 7
CT_END
CT_WHEN OPENED
CT_ID 2
CT_ID 6
CT_END
CT_DONE

CT_NOTE ---- 1 Llama 3.1 and later, 2 Llama 3.0 ----
CT_KIND 1, "llama-3"
CT_ID 0
CT_ID 1
CT_LIT system
CT_ID 2
CT_LIT llama31
CT_CUT
CT_WHEN FIRSTSYS
CT_BODY TRIM
CT_TAKE
CT_END
CT_ID 3
CT_EACH
CT_ID 1
CT_ROLE PLAIN
CT_ID 2
CT_LIT nl2
CT_CUT
CT_BODY TRIM
CT_ID 3
CT_NEXT
CT_ID 1
CT_LIT assistant
CT_ID 2
CT_LIT nl2
CT_DONE
CT_KIND 2, "llama-3"
CT_ID 0
CT_EACH
CT_ID 1
CT_ROLE PLAIN
CT_ID 2
CT_LIT nl2
CT_CUT
CT_BODY TRIM
CT_ID 3
CT_NEXT
CT_ID 1
CT_LIT assistant
CT_ID 2
CT_LIT nl2
CT_DONE

CT_NOTE ---- 3 DeepSeek-R1, 4 the same with an open think block: the system messages first, then the turns ----
CT_KIND 3, "deepseek-r1"
CT_ID 0
CT_EACH
CT_WHEN SYSTEM
CT_SEP nl2
CT_BODY RAW
CT_END
CT_NEXT
CT_AGAIN
CT_CUT
CT_EACH
CT_WHEN USER
CT_ID 1
CT_BODY RAW
CT_END
CT_WHEN ASST
CT_ID 2
CT_BODY AFTER
CT_ID 3
CT_END
CT_NEXT
CT_ID 2
CT_DONE
CT_KIND 4, "deepseek-r1"
CT_ID 0
CT_EACH
CT_WHEN SYSTEM
CT_SEP nl2
CT_BODY RAW
CT_END
CT_NEXT
CT_AGAIN
CT_CUT
CT_EACH
CT_WHEN USER
CT_ID 1
CT_BODY RAW
CT_END
CT_WHEN ASST
CT_ID 2
CT_BODY AFTER
CT_ID 4
CT_END
CT_NEXT
CT_ID 2
CT_ID 3
CT_LIT nl
CT_DONE

CT_NOTE ---- 5 Qwen2.5, 6 ChatML, 8 SmolLM2 ----
CT_KIND 5, "qwen2.5"
CT_WHEN NOTFIRSTSYS
CT_ID 0
CT_LIT qwen25
CT_ID 1
CT_LIT nl
CT_END
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_BODY RAW
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_DONE
CT_KIND 6, "chatml"
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_BODY RAW
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_DONE

CT_NOTE ---- 7 Mistral v0.3: SentencePiece, a space in front of every piece of text ----
CT_KIND 7, "mistral"
CT_TURNS
CT_ID 0
CT_EACH
CT_WHEN USER
CT_ID 1
CT_LIT sp2
CT_BODY RAW
CT_LIT sp
CT_ID 2
CT_END
CT_WHEN ASST_TEXT
CT_LIT sp
CT_BODY RAW
CT_END
CT_WHEN ASST
CT_ID 3
CT_END
CT_NEXT
CT_DONE

CT_KIND 8, "smollm2"
CT_WHEN NOTFIRSTSYS
CT_ID 0
CT_LIT smollm
CT_ID 1
CT_LIT nl
CT_END
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_BODY RAW
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_DONE

CT_NOTE ---- 9 Granite 3 ----
CT_KIND 9, "granite-3"
CT_ID 0
CT_LIT system
CT_ID 1
CT_WHEN NOTFIRSTSYS
CT_LIT granite3
CT_END
CT_WHEN FIRSTSYS
CT_BODY RAW
CT_TAKE
CT_END
CT_ID 2
CT_LIT sp
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_LIT sp
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_ID 1
CT_DONE

CT_NOTE ---- 10 Phi-4-mini ----
CT_KIND 10, "phi-4-mini"
CT_EACH
CT_WHEN USER
CT_ID 0
CT_END
CT_WHEN ASST
CT_ID 2
CT_END
CT_WHEN SYSTEM
CT_ID 3
CT_END
CT_BODY RAW
CT_ID 1
CT_NEXT
CT_ID 2
CT_DONE

CT_NOTE ---- 11 Gemma 4, 12 without the empty thought channel. Assistant messages in a row are one turn:
CT_NOTE TURN: this message starts one, TURNEND: it ends one. With thinking on a token of the system message says
CT_NOTE so, and the model opens its thoughts itself ----
CT_KIND 11, "gemma-4"
CT_ID 0
CT_WHEN THINK
CT_ID 1
CT_LIT system_nl
CT_NAME gemma_think
CT_LIT nl
CT_END
CT_WHEN THINKSYS
CT_BODY TRIM
CT_TAKE
CT_END
CT_WHEN THINK
CT_ID 2
CT_LIT nl
CT_END
CT_EACH
CT_WHEN TURN
CT_ID 1
CT_ROLE GEMMA
CT_LIT nl
CT_END
CT_CUT
CT_WHEN ASST
CT_BODY THOUGHTS
CT_END
CT_WHEN NOTASST
CT_BODY TRIM
CT_END
CT_WHEN TURNEND
CT_ID 2
CT_LIT nl
CT_END
CT_NEXT
CT_ID 1
CT_LIT model_nl
CT_WHEN NOTHINK
CT_ID 3
CT_LIT thought_nl
CT_ID 4
CT_END
CT_DONE
CT_KIND 12, "gemma-4"
CT_ID 0
CT_WHEN THINK
CT_ID 1
CT_LIT system_nl
CT_NAME gemma_think
CT_LIT nl
CT_END
CT_WHEN THINKSYS
CT_BODY TRIM
CT_TAKE
CT_END
CT_WHEN THINK
CT_ID 2
CT_LIT nl
CT_END
CT_EACH
CT_WHEN TURN
CT_ID 1
CT_ROLE GEMMA
CT_LIT nl
CT_END
CT_CUT
CT_WHEN ASST
CT_BODY THOUGHTS
CT_END
CT_WHEN NOTASST
CT_BODY TRIM
CT_END
CT_WHEN TURNEND
CT_ID 2
CT_LIT nl
CT_END
CT_NEXT
CT_ID 1
CT_LIT model_nl
CT_DONE

CT_NOTE ---- 13 gpt-oss (harmony), reasoning effort medium ----
CT_KIND 13, "gpt-oss"
CT_ID 0
CT_LIT system
CT_ID 1
CT_LIT harmony1
CT_DATE
CT_LIT harmony2
CT_ID 2
CT_WHEN FIRSTSYS_TEXT
CT_ID 0
CT_LIT developer
CT_ID 1
CT_LIT instructions
CT_BODY RAW
CT_LIT nl2
CT_ID 2
CT_END
CT_WHEN FIRSTSYS
CT_TAKE
CT_END
CT_EACH
CT_WHEN USER
CT_ID 0
CT_LIT user
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_END
CT_WHEN ASST
CT_ID 0
CT_LIT assistant
CT_ID 3
CT_LIT final
CT_ID 1
CT_BODY VISIBLE
CT_ID 2
CT_END
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_WHEN ANSWER
CT_ID 3
CT_LIT final
CT_ID 1
CT_END
CT_DONE

CT_NOTE ---- 14 Granite 4.0, 15 Granite 4.1: no default system message ----
CT_KIND 14, "granite-4"
CT_ID 0
CT_LIT system
CT_ID 1
CT_WHEN NOTFIRSTSYS
CT_LIT granite4
CT_END
CT_WHEN FIRSTSYS
CT_BODY RAW
CT_TAKE
CT_END
CT_ID 2
CT_LIT nl
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_ID 1
CT_DONE
CT_KIND 15, "granite-4"
CT_WHEN FIRSTSYS
CT_ID 0
CT_LIT system
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_LIT nl
CT_TAKE
CT_END
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_ID 1
CT_DONE

CT_NOTE ---- 16 Granite 4.2, Nemotron 3.5: ChatML with a system turn, a closed think block before every earlier
CT_NOTE answer, an open one for the reply when thinking is on. 17 Nemotron 3: the same after a BOS ----
CT_KIND 16, "granite-4"
CT_ID 0
CT_LIT system_nl
CT_WHEN FIRSTSYS
CT_BODY RAW
CT_TAKE
CT_END
CT_ID 1
CT_LIT nl
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_WHEN ASST
CT_ID 2
CT_ID 3
CT_BODY AFTEREND
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_ID 2
CT_WHEN THINK
CT_LIT nl
CT_END
CT_WHEN NOTHINK
CT_ID 3
CT_END
CT_DONE
CT_KIND 17, "nemotron-3"
CT_ID 0
CT_ID 1
CT_LIT system_nl
CT_WHEN FIRSTSYS
CT_BODY RAW
CT_TAKE
CT_END
CT_ID 2
CT_LIT nl
CT_EACH
CT_ID 1
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_WHEN ASST
CT_ID 3
CT_ID 4
CT_BODY AFTEREND
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 2
CT_LIT nl
CT_NEXT
CT_ID 1
CT_LIT assistant_nl
CT_ID 3
CT_WHEN THINK
CT_LIT nl
CT_END
CT_WHEN NOTHINK
CT_ID 4
CT_END
CT_DONE

CT_NOTE ---- 18 Qwen4: the reasoning effort off, or high with thinking ----
CT_KIND 18, "qwen4"
CT_ID 0
CT_WHEN THINK
CT_LIT qwen4_high
CT_END
CT_WHEN NOTHINK
CT_LIT qwen4_off
CT_END
CT_ID 1
CT_LIT nl
CT_EACH
CT_ID 0
CT_WHEN ASST
CT_LIT assistant_nl
CT_ID 2
CT_BODY REASON
CT_ID 3
CT_BODY AFTERTRIM
CT_END
CT_WHEN NOTASST
CT_ROLE PLAIN
CT_LIT nl
CT_BODY RAW
CT_END
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_ID 2
CT_WHEN NOTHINK
CT_ID 3
CT_END
CT_DONE

CT_NOTE ---- 19 Qwen3.5 layout whose earlier answers keep their think block (Ornith 1.5), 20 the same with the
CT_NOTE reasoning effort first when thinking is on (Qwen3.8). READY has no kind for them: its last word is 3, 4 ----
CT_KIND 19, "qwen3"
CT_EACH
CT_ID 0
CT_WHEN USER
CT_ID 4
CT_END
CT_WHEN ASST
CT_ID 5
CT_END
CT_WHEN SYSTEM
CT_LIT system
CT_END
CT_ID 6
CT_WHEN ASST
CT_ID 2
CT_LIT nl
CT_BODY REASON
CT_LIT nl
CT_ID 3
CT_LIT nl2
CT_BODY AFTERTRIM
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 1
CT_ID 6
CT_NEXT
CT_ID 0
CT_ID 5
CT_ID 6
CT_ID 2
CT_WHEN NOTHINK
CT_ID 7
CT_ID 3
CT_ID 7
CT_END
CT_WHEN THINK
CT_ID 6
CT_END
CT_DONE
CT_KIND 20, "qwen3"
CT_WHEN THINK
CT_ID 0
CT_LIT effort_xhigh
CT_END
CT_WHEN THINKSYS_TEXT
CT_LIT nl2
CT_BODY TRIM
CT_END
CT_WHEN THINKSYS
CT_TAKE
CT_END
CT_WHEN THINK
CT_ID 1
CT_ID 6
CT_END
CT_EACH
CT_ID 0
CT_WHEN USER
CT_ID 4
CT_END
CT_WHEN ASST
CT_ID 5
CT_END
CT_WHEN SYSTEM
CT_LIT system
CT_END
CT_ID 6
CT_WHEN ASST
CT_ID 2
CT_LIT nl
CT_BODY REASON
CT_LIT nl
CT_ID 3
CT_LIT nl2
CT_BODY AFTERTRIM
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 1
CT_ID 6
CT_NEXT
CT_ID 0
CT_ID 5
CT_ID 6
CT_ID 2
CT_WHEN NOTHINK
CT_ID 7
CT_ID 3
CT_ID 7
CT_END
CT_WHEN THINK
CT_ID 6
CT_END
CT_DONE
CT_NOTE ---- 21 Muse Glimmer, reasoning strength 512 (the default of its template) ----
CT_KIND 21, "muse-glimmer"
CT_ID 0
CT_ID 1
CT_LIT system
CT_ID 2
CT_LIT muse1
CT_DATE
CT_LIT dot
CT_WHEN FIRSTSYS_TEXT
CT_LIT nl2
CT_BODY INSTR
CT_END
CT_WHEN FIRSTSYS
CT_TAKE
CT_END
CT_WHEN NOSTRENGTH
CT_LIT muse2
CT_END
CT_LIT muse3
CT_ID 3
CT_EACH
CT_ID 1
CT_ROLE PLAIN
CT_WHEN ASST
CT_LIT to_user
CT_END
CT_ID 2
CT_WHEN ASST
CT_BODY ESCVIS
CT_END
CT_WHEN NOTASST
CT_BODY ESC
CT_END
CT_ID 3
CT_NEXT
CT_ID 1
CT_LIT assistant
CT_WHEN ANSWER
CT_CUT
CT_LIT to_user
CT_ID 2
CT_END
CT_DONE

CT_NOTE ---- 22 Inkling 2, thinking effort 0.9 (the default of its template): before the first message that is no
CT_NOTE system message. No generation prompt: the model names its messages ----
CT_KIND 22, "inkling-2"
CT_EACH
CT_WHEN NOTSYS1
CT_ID 0
CT_ID 1
CT_LIT inkling_effort
CT_ID 2
CT_END
CT_WHEN SYSTEM
CT_ID 0
CT_END
CT_WHEN USER
CT_ID 3
CT_END
CT_WHEN ASST
CT_IDN 3
CT_END
CT_ID 1
CT_WHEN ASST
CT_BODY VISIBLE
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 2
CT_WHEN ASST
CT_ID 4
CT_END
CT_NEXT
CT_WHEN NOTSYS1
CT_ID 0
CT_ID 1
CT_LIT inkling_effort
CT_ID 2
CT_END
CT_WHEN ANSWER
CT_IDN 3
CT_ID 1
CT_END
CT_DONE

CT_NOTE ---- 23 Granite 3.0: the turns of 15 (its functions are another form: tools.rules) ----
CT_KIND 23, "granite-3"
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_ID 1
CT_DONE

CT_NOTE ---- 24 Qwen3 without thoughts (Instruct-2507): ChatML, an earlier answer without its reasoning ----
CT_KIND 24, "qwen3"
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_LIT nl
CT_CUT
CT_WHEN ASST
CT_BODY VISIBLE
CT_END
CT_WHEN NOTASST
CT_BODY RAW
CT_END
CT_ID 1
CT_LIT nl
CT_NEXT
CT_ID 0
CT_LIT assistant_nl
CT_DONE

CT_NOTE ---- 25 Phi-4: <|im_sep|> behind the role, no newlines ----
CT_KIND 25, "phi-4"
CT_EACH
CT_ID 0
CT_ROLE PLAIN
CT_ID 1
CT_BODY RAW
CT_ID 2
CT_NEXT
CT_ID 0
CT_LIT assistant
CT_ID 1
CT_DONE

CT_NOTE ---- 26 DeepSeek V4.1, reasoning effort 75 (the default of its template) when thinking is on. IDs: start of
CT_NOTE text, User, Assistant, think, end of text, System. The end-of-think tag is the id after think. User messages in a
CT_NOTE row are one turn. Earlier answers come after a closed think block, without their reasoning ----
CT_KIND 26, "deepseek-v4.1"
CT_ID 0
CT_WHEN THINK
CT_ID 5
CT_LIT deepseek_effort
CT_END
CT_WHEN SYSNOTHINK
CT_ID 5
CT_END
CT_WHEN FIRSTSYS
CT_BODY RAW
CT_TAKE
CT_END
CT_EACH
CT_WHEN SYSTEM
CT_ID 5
CT_BODY RAW
CT_END
CT_WHEN OPENS
CT_ID 1
CT_END
CT_WHEN JOINS
CT_LIT nl2
CT_END
CT_WHEN USER
CT_BODY RAW
CT_END
CT_WHEN ANSWERS
CT_ID 2
CT_IDN 3
CT_END
CT_WHEN ASST
CT_BODY AFTER
CT_ID 4
CT_END
CT_NEXT
CT_ID 2
CT_WHEN THINK
CT_ID 3
CT_END
CT_WHEN NOTHINK
CT_IDN 3
CT_END
CT_DONE
CT_KIND 27, "end"
