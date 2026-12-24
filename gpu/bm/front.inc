; ============================================================================
; gpu/bm/front.inc -- the GPU engine's front end (gpu/bm/front.asm): its table
; (fe_base: the CPU engine's default build, fe_q35: its Qwen3.5 build) and
; the record it fills. Every call is System V.
; ============================================================================
%define FE_INIT         0               ; (rdi = GGUF, rsi = bytes) -> rax 0, or its error line
%define FE_ENCODE       8               ; (rdi = text, rsi = bytes, rdx = ids out, rcx = room)
                                        ;   -> rax ids, or -1: they do not fit
%define FE_PIECE        16              ; (edi = id) -> rax = bytes, rdx = length
%define FE_USER         24              ; (rdi = NUL-terminated text, rsi = ids out, rdx = room,
                                        ;   rcx = 1: a conversation starts, r8 = think) -> rax ids | -1
%define FE_CHAT         32              ; (rdi = messages (bm.inc MSG_*), rsi = count, rdx = ids out,
                                        ;   rcx = room, r8 = think, r9d = the date in the prompt,
                                        ;   days since 1970, 0: today) -> rax ids, -1: they do not
                                        ;   fit, -2: refused, rdx = why
%define FE_READY        40              ; (rdi = out) -> rax bytes: READY's part after its first 36
%define FE_DATA         48              ; -> the record below
%define FE_REPLY        56              ; (rsi = bytes, rdx = length, ecx = token id) -> rsi, rdx:
                                        ;   a token of the reply to FE_CHAT's conversation, as
                                        ;   the client gets it
%define FI_VOCAB        0               ; u32 token ids
%define FI_EOS1         4               ; u32 the tokens that end a reply
%define FI_EOS2         8
%define FI_LIMIT        12              ; u32 ids the sampler may pick (the first N)
%define FI_KIND         16              ; u32 chat template (server/archtmpl.go), 0: Qwen's ChatML
%define FI_THINK        20              ; u32 what a think switch can do (bm.inc EI_THINK)
%define FI_DAY          24              ; u32 the date in FE_CHAT's prompt, days since 1970; 0: none
%define FI_SIZE         28
