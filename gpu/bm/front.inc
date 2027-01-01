; ============================================================================
; gpu/bm/front.inc -- the GPU engine's front end (gpu/bm/front.asm): its table
; (fe_base: the CPU engine's default build, fe_q35: its Qwen3.5 build) and
; the record it fills. Every call is System V.
; ============================================================================
%define FE_INIT         0               ; (rdi = GGUF, rsi = bytes, rdx = rule_template or 0: shared/gguf.asm g_tpl_seen,
                                        ;   rcx = the form of the prompt or 0: g_tpl_form)
                                        ;   -> rax 0, or its error line
%define FE_ENCODE       8               ; (rdi = text, rsi = bytes, rdx = ids out, rcx = room)
                                        ;   -> rax ids, or -1: they do not fit
%define FE_PIECE        16              ; (edi = id) -> rax = bytes, rdx = length
%define FE_USER         24              ; (rdi = NUL-terminated text, rsi = ids out, rdx = room,
                                        ;   rcx = 1: a conversation starts, r8 = think) -> rax ids | -1
%define FE_CHAT         32              ; (rdi = messages (bm.inc MSG_*), rsi = count, or with FCF_TOOLS the
                                        ;   request's functions (TL_*) and tools_render; rdx = ids out,
                                        ;   rcx = room, r8 = think | FCF_ANSWER, r9d = the date in the prompt,
                                        ;   days since 1970, 0: today) -> rax ids, -1: they do not
                                        ;   fit, -2: refused, rdx = why
%define FE_READY        40              ; (rdi = out) -> rax bytes: READY's part after its first 36
%define FE_DATA         48              ; -> the record below
%define FE_REPLY        56              ; (rsi = bytes, rdx = length, ecx = token id) -> rsi, rdx:
                                        ;   a token of the reply to FE_CHAT's conversation, as
                                        ;   the client gets it
; The next token, chosen on the host out of the logits, by the CPU engine's own
; code (shared/pick.inc): for a sampled request and for one with a grammar, a
; logit bias or log-probabilities. All that belongs to the request is in its
; record of FR_SIZE bytes, zeroed once at the start: rdi, for each of these.
; They need the engine's stack (call_es).
%define FE_FIELDS       64              ; (rsi = a GENERATE's payload, rdx = its bytes, ecx = the offset after its
                                        ;   segments) -> eax 0, or the protocol's error code and rdx = its message,
                                        ;   0: the code's own. Reads its bias, grammar and LOGPROBS
%define FE_GRAMMAR      72              ; (esi = 0 none, 1 any JSON object, 2 a schema, 3 a program for tools,
                                        ;   rdx = its text, rcx = its
                                        ;   bytes) -> as FE_FIELDS: a request without a payload
%define FE_BEGIN        80              ; (rsi = the logits' f32s on the host, rdx = room for as many, rcx = seed,
                                        ;   r8d = temperature, r9d = top_p, f32 bits) -> eax = FR_HOST: after either
%define FE_PICK         88              ; -> eax the next token out of those logits, -1: one isn't finite
%define FE_LOGPROBS     96              ; (esi = that token) -> rax a LOGPROBS payload, rdx its bytes, good until
                                        ;   the next call
%define FE_TOLD         104             ; (esi = 0) -> rax a CALL payload for the token chosen last, rdx its bytes, 0:
                                        ;   none; (esi = 1) the NOTES payload of the request
%define FE_NAMED        112             ; (rdi = a text, rsi = bytes) -> rax the token that is this text, or -1; no
                                        ;   record
%define FE_OPEN         120             ; (rdi = messages, rsi = count, rdx = segments out, rcx = the end of that
                                        ;   room, r8d = the date in the prompt) -> as engine_open (/v1/decide)
%define FE_ROOM         128             ; (rdi = the context, rsi = --max-request or 0) -> rax the bytes of the largest frame,
                                        ;   for whose texts it has room from now on, or 0: no memory. Once, before any text
%define FE_WHY          136             ; (rdi = GGUF, rsi = bytes) -> rax what the file is, if it is none that this build runs
                                        ;   (shared/gguf_what.inc), or 0: a line for a file that is refused
%define FE_OVER         144             ; (): FE_CHAT's conversation is over, whatever its end was (reader_rules.inc)
%define FE_GATE         152             ; (rdi = a file in memory, rsi = its bytes, edx = the least alignment of its data or 0, rcx = GATE_ROOM bytes for its
                                        ;   records) -> rax 0, rdx its tensors and rcx the data's place, or the line that says what is wrong with its header (shared/model_gate.asm).  FE_INIT looks at the model itself
%define FR_HOST         0               ; u32 1: the host chooses its tokens, 0: the GPU's argmax is the answer
%define FR_LP           4               ; u32 not 0: its tokens have log-probabilities (FE_LOGPROBS)
%define FR_ARENA        72              ; u64 its room for grammars, kept from request to request (PK_ARENA)
%define FR_SIZE         8288
%define FCF_ANSWER      2               ; FE_CHAT: the reply is JSON (structured output): gpt-oss and the
                                        ;   others whose replies are messages start inside the answer's
%define FCF_TOOLS       4               ; FE_CHAT: a request with functions
%define FI_VOCAB        0               ; u32 token ids
%define FI_EOS1         4               ; u32 the tokens that end a reply
%define FI_EOS2         8
%define FI_LIMIT        12              ; u32 ids the sampler may pick (the first N)
%define FI_KIND         16              ; u32 chat template (server/archtmpl.go), 0: Qwen's ChatML
%define FI_THINK        20              ; u32 what a think switch can do (bm.inc EI_THINK)
%define FI_DAY          24              ; u32 the date in FE_CHAT's prompt, days since 1970; 0: none
%define FI_CTX          28              ; u32 the model file's own context, as the CPU engine takes it
%define FI_V3           32              ; u32 1: Qwen3.5's template or one after it, which kind 0 doesn't tell from Qwen3's
%define FI_EOM          36              ; u32 the token that ends a message (tpl_eom)
%define FI_SIZE         40

; A result's bytes at most (GR_RESULT's payload: a frame of the worker protocol, shared/wproto.inc W_MAX_PAYLOAD), and
; so the values of an embedding: a HIDDEN has 16 bytes before them
%define RESULT_MAX      65536
%define VEC_MAX         ((RESULT_MAX - 16) / 4)

; engine_files' answer (engine.asm): the run drafts with the guessing layer; Qwen4's table is read, or was given to a model that has no use for it
%define EF_DRAFTS       1
%define EF_TABLE        2
%define EF_NO_TABLE     4
