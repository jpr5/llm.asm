; ============================================================================
; wproto.inc -- the worker protocol's numbers (aarch64/DESIGN.md, "Worker
; mode"), for the CPU engine (01-qwen3-inference/main.asm) and for the GPU
; engine's front end (gpu/bm/front.asm)
; ============================================================================
; All integers are little-endian. Frame = 8-byte header {u32 payload_len,
; u8 version, u8 type, u16 reserved = 0} + payload.
%define SYS_ppoll           271
%define W_VERSION           1
%define W_MAX_PAYLOAD       65536       ; a frame the engine sends (HIDDEN)
%define W_MAX_REQUEST       1048576     ; a frame the engine reads
%define W_MAX_SEGMENTS      4096
%define W_REQ_FIXED         32          ; fixed part of a GENERATE payload
%define WT_GENERATE         0x01        ; front end -> engine
%define WT_CANCEL           0x02
%define WT_SCORE            0x03
%define WT_POINT            0x04
%define WT_SPEC             0x05        ; speculative decoding step
%define WT_SPECD            0x88
%define SF_PROMPT           4           ; SPEC flags (RESET, THINK as GENERATE)
%define SF_DRAFT            8
%define W_SPEC_MAX          16          ; tokens per verify pass / draft
%define PREFILL_SLICE       128         ; worker mode: prompt tokens between cancel polls
%define WT_READY            0x81        ; engine -> front end
%define WT_TOKEN            0x82
%define WT_DONE             0x83
%define WT_ERROR            0x84
%define WT_SCORED           0x85
%define WT_LOGPROBS         0x86
%define WT_PROMPT           0x89        ; prompt token ids (WF_PROMPT)
%define WT_CALL             0x8A        ; before a TOKEN: what it adds to a call (jgram.asm's events)
%define WT_NOTES            0x8B        ; before the first: what the tools' schemas had to give up
%define W_PROMPT_IDS        2000        ; the most ids in one PROMPT frame (w_lpb holds it)
%define WT_HIDDEN           0x87
%define W_MAX_TOP           20          ; top_logprobs of a GENERATE
%define W_MAX_BIAS          1024        ; logit bias entries of a GENERATE
%define W_LP_BYTES          255         ; longest token text in a LOGPROBS frame
%define W_SCORE_FIXED       16          ; fixed part of a SCORE or POINT payload
%define W_MAX_MARKS         1024        ; GROUP + CAND segments of one SCORE
%define WF_RESET            1           ; GENERATE flags
%define WF_THINK            2
%define WF_SEED             4
%define WF_LOGPROBS         8
%define WF_BIAS             16
%define WF_GRAMMAR          32          ; a grammar block follows (structured output, tools)
%define WF_PROMPT           64          ; PROMPT frames with the prompt's token ids first
%define SEG_TOKENS          1           ; segment kinds
%define SEG_TEXT            2
%define SEG_CHAT            3
%define SEG_GROUP           4           ; SCORE only: a group starts (no data)
%define SEG_CAND            5           ; SCORE only: a candidate starts (no data)
%define SEG_MARK            6           ; POINT only: report the token before it (no data)
%define SEG_NAMED           7           ; the one token whose text this is
%define SEG_QUOTED          8           ; a token's text, and a text with that token in the place of every byte 0xFF
%define WS_EOS              1           ; DONE stop reasons
%define WS_MAX_TOKENS       2
%define WS_CTX_FULL         3
%define WS_CANCELLED        4
%define WS_ERROR            5
%define WS_SCORED           6
%define WS_POINTED          7
%define WS_NOT_FINITE       8           ; never sent: ERROR in place of DONE
%define WS_FAILED           9           ; never sent: ERROR WE_FAILED in place of DONE
%define WD_CTX_RESET        1           ; DONE flags
%define WD_KV_DISCARDED     2
%define WE_FRAME            1           ; ERROR codes (index into w_err_tab)
%define WE_VERSION          2
%define WE_TOO_LARGE        3
%define WE_TYPE             4
%define WE_FIELD            5
%define WE_SEGMENT          6
%define WE_TOKEN            7
%define WE_PROMPT_LEN       8
%define WE_EMPTY            9
%define WE_PROTOCOL         10
%define WE_TRUNCATED        11
%define WE_NOMEM            12
%define WE_BUSY             13          ; --slots: the slot is in use
%define WE_SCHEMA           14          ; the grammar block's schema is refused
%define WE_NOT_FINITE       15          ; an infinity or a NaN in the logits or a hidden vector
%define WE_FAILED           16          ; the answer cannot go on: the model has no usable token (a GPU: no result)
