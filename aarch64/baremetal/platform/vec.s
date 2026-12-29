// ============================================================================
// vec.s -- POST /v1/embeddings and POST /v1/rerank, the same requests and the
// same answers as the Go front end (server/embeddings.go, server/rerank.go):
//
//   /v1/embeddings  input (a string, an array of strings, an array of token
//                   ids or an array of arrays of them), encoding_format
//                   (float, base64), dimensions, model, user. Each input is a
//                   group of the engine's POINT request: its text or ids,
//                   then <|endoftext|> and a mark; the final-norm hidden
//                   vector of that token, cut to dimensions and L2-normalised
//                   in float64 with fused multiply-adds (as server/), printed
//                   as strconv prints a float32 (fmt.s) or as base64.
//   /v1/rerank      query, documents (strings or {"text": ...}), top_n,
//                   return_documents, instruction, model. Qwen3-Reranker's
//                   prompt with the query part as the shared prefix of a
//                   SCORE request, a group per document whose candidates are
//                   "yes" and "no"; relevance_score = 1 / (1 + exp(lp_no -
//                   lp_yes)) with server/'s exactExp (fmt.s), sorted
//                   (stable), the first top_n.
//
// A request becomes a job of api.s, as a chat request does (J_VKIND). Its
// inputs are packed into as few engine frames as the engine takes, the way
// server/ packs them (so the prompt tokens add up the same), and the frames
// run one after the other in the job's slot. Without the engine's "SCORE
// and POINT in a slot" feature a job runs while no other does (api_sched).
// The embeddings answer goes into the job's answer buffer as each vector
// arrives; it must fit there (4 MiB with its head): beyond that, 413.
// x26 = JSON cursor and x27 = end of the body while a request is read.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    VIN_MAX,        2048            // inputs of one request (embeddings), as server/
        .equ    DOC_MAX,        1024            // documents of one rerank request
        .equ    VIN_SZ,         24              // per input: text, length, id count | 1 << 63
        .equ    VIN_CONN,       VIN_MAX * VIN_SZ
        .equ    W_MAXPAY,       1048576         // limits of one frame (server/protocol.go)
        .equ    W_MAXSEG,       4096
        .equ    W_MAXMARK,      1024
        .equ    BODY_OFF,       4096            // where an embeddings body starts in J_OUT
        .equ    OUT_LIMIT,      4194304 - 4096 - 1024   // body bytes it may take; behind them its end without the model's name

        // the job (api.s): its kind, then this file's state where a chat job
        // keeps its messages
        .equ    J_OUTV,         40              // J_OUT
        .equ    J_TEXTV,        64              // J_TEXT
        .equ    J_GRV,          136             // J_GR
        .equ    J_VKIND,        312
        .equ    J_V,            320
        .equ    V_N,            0               // inputs / documents
        .equ    V_NEXT,         8               // first of the frame running
        .equ    V_END,          16              // its end (exclusive)
        .equ    V_FMT,          24              // embeddings: 1 base64
        .equ    V_DIM,          32              // dimensions asked for
        .equ    V_HASDIM,       40
        .equ    V_TOPN,         48              // rerank: results kept
        .equ    V_RETDOC,       56
        .equ    V_INSTR,        64
        .equ    V_INSTR_LEN,    72
        .equ    V_QUERY,        80
        .equ    V_QUERY_LEN,    88
        .equ    V_NPROMPT,      96              // prompt tokens of the frames so far
        .equ    V_GOT,          104             // results of the frame running
        .equ    V_ERR,          112             // VE_*
        .equ    V_BODY,         120             // embeddings: body bytes written
        .equ    V_VDIM,         128             // the model's vector length
        .equ    V_ACK,          136             // 1: the frame's end is taken in
        .equ    V_IN,           144             // the request's inputs (g_vin of its connection)
        .equ    V_EOS,          152
        .equ    V_SIZE,         160
        .equ    VE_ENGINE,      1               // the engine's results do not add up: 500
        .equ    VE_DIMS,        2               // dimensions out of range: 400
        .equ    VE_BIG,         3               // the answer does not fit: 413

        // g_vraw: what the request named, before it is checked
        .equ    R_MODEL,        0               // text, length
        .equ    R_EFMT,         16
        .equ    R_HAS_EFMT,     32
        .equ    R_RAW,          40              // input / documents: the JSON value
        .equ    R_RAW_END,      48
        .equ    R_HAS_RAW,      56
        .equ    R_HAS_QUERY,    64
        .equ    R_HAS_INSTR,    72
        .equ    R_TOPN,         80
        .equ    R_HAS_TOPN,     88
        .equ    VRAW_SIZE,      96

        // Qwen3 vocabulary ids of the reranker prompt (server/rerank.go)
        .equ    Q3_IM_START,    151644
        .equ    Q3_IM_END,      151645
        .equ    Q3_THINK_S,     151667
        .equ    Q3_THINK_E,     151668
        .equ    Q3_YES,         9693
        .equ    Q3_NO,          2152
        .equ    Q3_VOCAB_MIN,   151669

.equ    SYS_LEN,        150             // the reranker prompt's pieces (rodata below)
        .equ    PRE_A_LEN,      17              // "user\n<Instruct>: "
        .equ    PRE_B_LEN,      10              // "\n<Query>: "
        .equ    DOC_LEN,        12              // "<Document>: "
        .equ    DEF_INSTR_LEN,  74
        // the prefix's fixed bytes: <|im_start|>, system text, <|im_end|>, "\n",
        // <|im_start|>, the head of the user text and its fixed pieces
        .equ    RR_PRE_FIXED,   12 + 8 + SYS_LEN + 12 + 9 + 12 + 8 + PRE_A_LEN + PRE_B_LEN + 1
        // a document's group: GROUP, nine segments of its own, two CAND and
        // their tokens; its text is "<Document>: " + the document
        .equ    RR_DOC_FIXED,   8 + (8 + DOC_LEN) + 12 + 9 + 12 + 18 + 12 + 10 + 12 + 10 + 2 * (8 + 12)

        .equ    SEG_TOKENS,     1
        .equ    SEG_TEXT,       2
        .equ    SEG_GROUP,      4
        .equ    SEG_CAND,       5
        .equ    SEG_MARK,       6

        .text
        .global api_vec, vec_done, vec_finalize, vec_path

// if the key (x20, length x21) is \name, go to \label
.macro  KEY name, label
        .pushsection .rodata
.Lkey\@: .ascii "\name"
.Lkeyend\@:
        .popsection
        cmp     x21, #(.Lkeyend\@ - .Lkey\@)
        b.ne    .Lnokey\@
        mov     x0, x20
        ADRL    x1, .Lkey\@
        mov     x2, x21
        bl      k_memeq
        cbnz    x0, \label
.Lnokey\@:
.endm

// answer 400 (or \status) with code / param / message and leave api_vec
.macro  FAIL code, param, msg, status=400
        .pushsection .rodata
.Lfc\@: .asciz "\code"
.Lfp\@: .asciz "\param"
.Lfm\@: .asciz "\msg"
        .popsection
        mov     w0, #\status
        ADRL    x2, .Lfc\@
        ADRL    x3, .Lfp\@
        ADRL    x4, .Lfm\@
        b       .Lfail
.endm

// append the literal \text to the message being built (g_vmsg)
.macro  MS text
        .pushsection .rodata
.Lms\@: .asciz "\text"
        .popsection
        ADRL    x0, .Lms\@
        bl      m_s
.endm

.macro  WS
        bl      js_ws
.endm

.macro  EXPECT ch
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #\ch
        b.ne    .Lbad_json
.endm

// vec_path(x0 = job) -> x0 = its path, for the console line (api.s job_enter)
vec_path:
        ldr     x9, [x0, #J_VKIND]
        ADRL    x0, s_path_emb
        cmp     x9, #1
        b.eq    1f
        ADRL    x0, s_path_rr
1:      ret

// ---- the error message builder ---------------------------------------------
// m_reset; m_s(x0 = string); m_n(x0 = signed number); m_end -> x0 = message.
// Leaves; clobber x9-x13.
m_reset:
        ADRL    x9, g_vmsg
        ADRL    x10, g_vmsg_p
        str     x9, [x10]
        ret
m_s:    ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
1:      ldrb    w11, [x0], #1
        cbz     w11, 2f
        strb    w11, [x9], #1
        b       1b
2:      str     x9, [x10]
        ret
m_n:    ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
        tbz     x0, #63, 1f
        mov     w11, #'-'
        strb    w11, [x9], #1
        neg     x0, x0
1:      sub     sp, sp, #32
        add     x12, sp, #32
        mov     x11, #10
2:      udiv    x13, x0, x11
        msub    x0, x13, x11, x0
        add     w0, w0, #'0'
        strb    w0, [x12, #-1]!
        mov     x0, x13
        cbnz    x0, 2b
        add     x13, sp, #32
3:      cmp     x12, x13
        b.hs    4f
        ldrb    w11, [x12], #1
        strb    w11, [x9], #1
        b       3b
4:      add     sp, sp, #32
        str     x9, [x10]
        ret
m_end:  ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
        strb    wzr, [x9]
        ADRL    x0, g_vmsg
        ret

// js_int -> x0 = value and x1 = 1 if the value is an integer literal (as Go
// reads one into an int); else x1 = 0 and the cursor where it was
js_int:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x26
        bl      js_num
        cmp     x1, #1
        b.eq    1f
        mov     x26, x19
        mov     x1, #0
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// count_items: the cursor just past '[' -> x0 = the array's items (the
// cursor moved; nothing in the array changed)
count_items:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, #0
        WS
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.eq    2f
1:      bl      js_raw                          // (strings left as they are)
        add     x19, x19, #1
        WS
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.ne    2f
        WS
        b       1b
2:      mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// api_vec(x0 = tcb, x1 = body, x2 = length, x3 = 1 embeddings, 2 rerank):
// the request read and checked as server/ does, then a job of api.s, or an
// error answer
// ----------------------------------------------------------------------------
        .type api_vec, %function
api_vec:
        ENTER   32
        mov     x19, x0
        mov     x26, x1
        add     x27, x1, x2
        mov     x28, x3
        ADRL    x9, g_vtcb
        str     x19, [x9]
        ADRL    x22, g_vreq
        ADRL    x23, g_vraw
        mov     x0, x22
        mov     w1, #0
        mov     x2, #V_SIZE
        bl      k_memset
        mov     x0, x23
        mov     w1, #0
        mov     x2, #VRAW_SIZE
        bl      k_memset
        ADRL    x9, g_tcbs                      // this connection's input list
        sub     x9, x19, x9
        lsr     x9, x9, #7                      // T_SIZE 128
        ADRL    x10, g_vin
        mov     x11, #VIN_CONN
        madd    x10, x9, x11, x10
        str     x10, [x22, #V_IN]
        ADRL    x9, g_engine_info               // an engine without a vocabulary (echo):
        ldr     x10, [x9, #EI_VOCAB]            // none (echo, a GPU engine): refused
        cbz     x10, .Lnot_found
        ldr     x10, [x9, #EI_EOS]
        str     x10, [x22, #V_EOS]

        WS
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lkey
        add     x26, x26, #1
        b       .Lobj_done
.Lkey:  WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Lnext                      // null: as if absent
        KEY     "model", .Lk_model
        cmp     x28, #2
        b.eq    1f
        KEY     "input", .Lk_raw
        KEY     "encoding_format", .Lk_efmt
        KEY     "dimensions", .Lk_dims
        KEY     "user", .Lk_str
        b       2f
1:      KEY     "query", .Lk_query
        KEY     "documents", .Lk_raw
        KEY     "top_n", .Lk_topn
        KEY     "return_documents", .Lk_retdoc
        KEY     "instruction", .Lk_instr
2:      bl      js_skip                         // anything else: passed over
        cbnz    x0, .Lbad_json
        b       .Lnext
.Lk_model:
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x23, #R_MODEL]
        b       .Lnext
.Lk_str:
        bl      js_str
        cbz     x0, .Lbad_json
        b       .Lnext
.Lk_raw:                                        // passed over as it is (js_skip would
        mov     x9, #1                          // unescape its strings in place); read once
        str     x9, [x23, #R_HAS_RAW]           // when it is checked
        str     x26, [x23, #R_RAW]
        bl      js_raw
        cbnz    x0, .Lbad_json
        str     x26, [x23, #R_RAW_END]
        b       .Lnext
.Lk_efmt:
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x23, #R_EFMT]
        mov     x9, #1
        str     x9, [x23, #R_HAS_EFMT]
        b       .Lnext
.Lk_dims:
        bl      js_int
        cbz     x1, .Lbad_json
        str     x0, [x22, #V_DIM]
        mov     x9, #1
        str     x9, [x22, #V_HASDIM]
        b       .Lnext
.Lk_query:
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x22, #V_QUERY]
        mov     x9, #1
        str     x9, [x23, #R_HAS_QUERY]
        b       .Lnext
.Lk_instr:
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x22, #V_INSTR]
        mov     x9, #1
        str     x9, [x23, #R_HAS_INSTR]
        b       .Lnext
.Lk_topn:
        bl      js_int
        cbz     x1, .Lbad_json
        str     x0, [x23, #R_TOPN]
        mov     x9, #1
        str     x9, [x23, #R_HAS_TOPN]
        b       .Lnext
.Lk_retdoc:
        bl      js_bool
        cbz     x1, .Lbad_json
        str     x0, [x22, #V_RETDOC]
.Lnext:
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lobj_done:
        WS
        cmp     x26, x27
        b.ne    .Ltrailing

        // ---- checked in server/'s order ----
        ldp     x20, x21, [x23, #R_MODEL]       // model: absent, "" or the one served
        cbz     x21, 1f
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_NAME]
        bl      k_strlen
        cmp     x0, x21
        b.ne    .Lno_model
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_NAME]
        mov     x1, x20
        mov     x2, x21
        bl      k_memeq
        cbz     x0, .Lno_model
1:      cmp     x28, #2
        b.eq    .Lrerank

        // ---- embeddings ----
        ldr     x9, [x23, #R_HAS_EFMT]
        cbz     x9, 3f
        ldp     x20, x21, [x23, #R_EFMT]
        cbz     x21, 3f                         // "": float
        KEY     "float", 3f
        KEY     "base64", 2f
        FAIL    "invalid_value", "encoding_format", "encoding_format must be float or base64"
2:      mov     x9, #1
        str     x9, [x22, #V_FMT]
3:      ldr     x9, [x23, #R_HAS_RAW]
        cbnz    x9, 4f
        FAIL    "invalid_value", "input", "input is required"
4:      bl      emb_inputs                      // x0 = 0, or the error answered
        cbnz    x0, .Lret
        b       .Ljob

        // ---- rerank ----
.Lrerank:
        ADRL    x9, g_engine_info
        ldr     x10, [x9, #EI_VOCAB]
        ldr     x9, [x9, #EI_TMPL]
        mov     x11, #(Q3_VOCAB_MIN & 0xffff)
        movk    x11, #(Q3_VOCAB_MIN >> 16), lsl #16
        cmp     x9, #0
        ccmp    x10, x11, #0, eq                // (another template: as a small vocabulary)
        b.hs    1f
        FAIL    "not_a_reranker", "", "the served model does not have the Qwen3 vocabulary the reranker prompt needs", 404
1:      ldr     x9, [x23, #R_HAS_QUERY]
        cbz     x9, 2f
        ldr     x9, [x22, #V_QUERY_LEN]
        cbnz    x9, 3f
2:      FAIL    "invalid_value", "query", "query must be a non-empty UTF-8 string"
3:      ldr     x9, [x23, #R_HAS_INSTR]
        cbnz    x9, 4f
        ADRL    x9, s_def_instr                 // the model card's instruction
        mov     x10, #DEF_INSTR_LEN
        stp     x9, x10, [x22, #V_INSTR]
        b       5f
4:      ldr     x9, [x22, #V_INSTR_LEN]
        cbnz    x9, 5f
        FAIL    "invalid_value", "instruction", "instruction must be a non-empty UTF-8 string"
5:      bl      rr_docs                         // x0 = 0, or the error answered
        cbnz    x0, .Lret
        ldr     x9, [x22, #V_N]
        str     x9, [x22, #V_TOPN]
        ldr     x10, [x23, #R_HAS_TOPN]
        cbz     x10, 7f
        ldr     x10, [x23, #R_TOPN]
        cmp     x10, #1
        b.ge    6f
        FAIL    "invalid_value", "top_n", "top_n must be at least 1"
6:      cmp     x10, x9
        csel    x10, x10, x9, lt
        str     x10, [x22, #V_TOPN]
7:      bl      docs_fit                        // x0 = 0, or the error answered
        cbnz    x0, .Lret

        // ---- a job of api.s; the engine request is this file's frames ----
.Ljob:
        mov     x0, x19
        bl      api_vec_job                     // x0 = job, or 0: the queue is full
        cbnz    x0, 8f
        mov     w0, #503
        ADRL    x1, s_t_server
        ADRL    x2, s_queue_full
        mov     x3, #0
        ADRL    x4, s_m_queue_full
        b       .Lfail_typed
8:      mov     x20, x0
        str     x28, [x20, #J_VKIND]
        add     x0, x20, #J_V
        mov     x1, x22
        mov     x2, #V_SIZE
        bl      k_memcpy
        mov     w9, #GK_POINT
        mov     w10, #GK_SCORE
        cmp     x28, #2
        csel    w9, w10, w9, eq
        str     w9, [x20, #J_GRV + GR_KIND]
        ADRL    x9, vec_build
        str     x9, [x20, #J_GRV + GR_BUILD]
        ADRL    x9, vec_result
        str     x9, [x20, #J_GRV + GR_RESULT]
        str     x20, [x20, #J_GRV + GR_CTX]
        str     xzr, [x20, #J_GRV + GR_EMIT]
        b       .Lret

.Ltrailing:
        FAIL    "invalid_json", "", "unexpected data after the JSON object"
.Lbad_json:
        FAIL    "invalid_json", "", "invalid JSON body"
.Lno_model:
        FAIL    "model_not_found", "model", "this server does not serve that model", 404
.Lnot_found:
        FAIL    "not_supported", "", "the served engine does not compute embeddings or rerank scores", 404
.Lfail: ADRL    x1, s_t_invalid                 // w0 = status, x2 code, x3 param, x4 message
.Lfail_typed:
        bl      vec_fail
.Lret:  LEAVE   32
        .size api_vec, . - api_vec
        .ltorg

// vec_fail(w0 = status, x1 = type, x2 = code, x3 = param, x4 = message): the
// error answer ("" or 0 param: null)
vec_fail:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x19, [sp, #48]
        ADRL    x9, g_vtcb                      // http_reply sends to x19's connection
        ldr     x19, [x9]
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        cbz     x23, 1f
        ldrb    w9, [x23]
        cmp     w9, #0
        csel    x23, xzr, x23, eq
1:      bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x19, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// fail_msg(x2 = code, x3 = param): 400 with the message built in g_vmsg
fail_msg:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x2, x3, [sp, #16]
        bl      m_end
        mov     x4, x0
        ldp     x2, x3, [sp, #16]
        mov     w0, #400
        ADRL    x1, s_t_invalid
        bl      vec_fail
        ldp     x29, x30, [sp], #32
        ret

// m_input(x0 = index): the message so far "input[i]"
m_input:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        bl      m_reset
        MS      "input["
        mov     x0, x19
        bl      m_n
        MS      "]"
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// emb_inputs: the input value (g_vraw R_RAW .. R_RAW_END) as server/'s
// embedInputs reads it, into the list (V_IN, V_N). x22 = g_vreq. -> x0 =
// 0, or 1 with the error answered. An entry: text and length; for token ids
// the JSON between the brackets and the count with bit 63 set (read again
// when the frame is built).
// ----------------------------------------------------------------------------
emb_inputs:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        ADRL    x9, g_vraw
        ldr     x26, [x9, #R_RAW]
        ldr     x27, [x9, #R_RAW_END]
        ldr     x24, [x22, #V_IN]               // write pointer
        mov     x25, #0                         // inputs
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    1f
        bl      js_str                          // a string: one input
        cbz     x0, .Lei_json
        cbz     x1, .Lei_empty
        bl      .Lei_put_text
        b       .Lei_done
1:      cmp     w9, #'['
        b.ne    .Lei_shape
        add     x26, x26, #1
        mov     x19, x26                        // after '['
        bl      count_items
        mov     x20, x0
        mov     x26, x19
        WS
        cbnz    x20, 2f
        bl      m_reset
        MS      "input is an empty array"
        b       .Lei_fail
2:      ldrb    w9, [x26]                       // an integer first: one input of ids
        cmp     w9, #'-'
        b.eq    3f
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.hi    .Lei_many
3:      mov     x21, x26
        bl      js_int
        mov     x26, x21
        cbz     x1, .Lei_many                   // not an integer: as an element
        sub     x26, x19, #1
        mov     x0, #0
        bl      ids_scan                        // x0 = count, -1 not integers, -2 an id out of range
        cmn     x0, #2
        b.eq    .Lei_fail
        tbz     x0, #63, 4f
        bl      m_reset
        MS      "input mixes token ids with other values"
        b       .Lei_fail
4:      bl      .Lei_put_ids
        b       .Lei_done
.Lei_many:                                      // strings and id arrays, at most 2048
        cmp     x20, #VIN_MAX
        b.ls    5f
        bl      m_reset
        MS      "input holds "
        mov     x0, x20
        bl      m_n
        MS      " items; at most 2048"
        b       .Lei_fail
5:      cmp     x25, #VIN_MAX                   // what was counted is not what is read: malformed
        b.hs    .Lei_json
        WS
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    6f
        bl      js_str
        cbz     x0, .Lei_json
        cbz     x1, .Lei_empty
        bl      .Lei_put_text
        b       8f
6:      cmp     w9, #'['
        b.ne    .Lei_elem
        mov     x0, x25
        bl      ids_scan
        cmn     x0, #2
        b.eq    .Lei_fail
        tbnz    x0, #63, .Lei_elem
        cbz     x0, .Lei_empty
        bl      .Lei_put_ids
8:      WS
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    5b
        cmp     w9, #']'                        // the list ends where js_raw found its end
        b.ne    .Lei_json
        cmp     x26, x27
        b.ne    .Lei_json
        b       .Lei_done
.Lei_elem:
        mov     x0, x25
        bl      m_input
        MS      " must be a string or an array of token ids"
        b       .Lei_fail
.Lei_empty:
        mov     x0, x25
        bl      m_input
        MS      " is empty"
        b       .Lei_fail
.Lei_json:
        mov     w0, #400
        ADRL    x1, s_t_invalid
        ADRL    x2, s_invalid_json
        mov     x3, #0
        ADRL    x4, s_m_badjson
        bl      vec_fail
        mov     x0, #1
        b       .Lei_ret
.Lei_shape:
        bl      m_reset
        MS      "input must be a string, an array of strings, an array of token ids or an array of arrays of token ids"
.Lei_fail:
        ADRL    x2, s_invalid_value
        ADRL    x3, s_input
        bl      fail_msg
        mov     x0, #1
        b       .Lei_ret
.Lei_done:
        str     x25, [x22, #V_N]
        bl      inputs_fit                      // each input alone fits a frame
.Lei_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldp     x29, x30, [sp], #96
        ret
.Lei_put_text:                                  // x0 = text, x1 = length (leaf)
        stp     x0, x1, [x24]
        str     xzr, [x24, #16]
        add     x24, x24, #VIN_SZ
        add     x25, x25, #1
        ret
.Lei_put_ids:                                   // x0 = count, x20 / x21 text (leaf)
        orr     x0, x0, #(1 << 63)
        stp     x20, x21, [x24]
        str     x0, [x24, #16]
        add     x24, x24, #VIN_SZ
        add     x25, x25, #1
        ret

// ids_scan(x0 = input index): the cursor on '[' of a list: checked as Go
// reads it into []int64, then each id against the vocabulary; the cursor
// past its ']' -> x0 = count, x20 = text after '[', x21 = its length up to
// ']'. x0 = -1: not all integers; -2: an id out of range (the message
// "input[i][j] = v is not a token id (vocabulary V)" built)
ids_scan:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x22, x23, [sp, #16]
        stp     x24, x25, [sp, #32]
        str     x19, [sp, #48]
        mov     x22, x0
        add     x26, x26, #1
        mov     x20, x26
        mov     x19, #0                         // pass: 0 types, 1 range
        ADRL    x9, g_engine_info
        ldr     x24, [x9, #EI_VOCAB]
.Lis_pass:
        mov     x26, x20
        mov     x23, #0                         // count
        WS
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.eq    .Lis_end
1:      bl      js_int
        cbz     x1, .Lis_notint
        cbz     x19, 2f
        tbnz    x0, #63, .Lis_range
        cmp     x0, x24
        b.hs    .Lis_range
2:      add     x23, x23, #1
        WS
        ldrb    w9, [x26]
        cmp     w9, #','
        b.ne    .Lis_end
        add     x26, x26, #1
        WS
        b       1b
.Lis_end:
        cmp     w9, #']'
        b.ne    .Lis_notint
        cbnz    x19, 3f
        mov     x19, #1
        b       .Lis_pass
3:      sub     x21, x26, x20
        add     x26, x26, #1
        mov     x0, x23
        b       9f
.Lis_notint:
        mov     x0, #-1
        b       9f
.Lis_range:
        mov     x25, x0
        mov     x0, x22
        bl      m_input
        MS      "["
        mov     x0, x23
        bl      m_n
        MS      "] = "
        mov     x0, x25
        bl      m_n
        MS      " is not a token id (vocabulary "
        mov     x0, x24
        bl      m_n
        MS      ")"
        mov     x0, #-2
9:      ldp     x22, x23, [sp, #16]
        ldp     x24, x25, [sp, #32]
        ldr     x19, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

// emb_size(x0 = entry) -> x0 = bytes of its group in a POINT payload: GROUP,
// the text or ids, the <|endoftext|> segment, MARK. Leaf; x9, x10.
emb_size:
        ldr     x9, [x0, #8]                    // text length
        ldr     x10, [x0, #16]
        tbz     x10, #63, 1f
        and     x10, x10, #0x7fffffffffffffff
        lsl     x9, x10, #2                     // ids: 4 bytes each
1:      add     x0, x9, #(8 + 8 + 12 + 8)
        ret

// inputs_fit -> x0 = 0, or 1 with "input[i] is too long for one engine
// request (1048576 bytes)" answered: each input alone in a frame
inputs_fit:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ldr     x19, [x22, #V_IN]
        mov     x20, #0
1:      ldr     x9, [x22, #V_N]
        cmp     x20, x9
        b.hs    3f
        mov     x0, x19
        bl      emb_size
        add     x0, x0, #16
        mov     x9, #W_MAXPAY
        cmp     x0, x9
        b.hi    2f
        add     x19, x19, #VIN_SZ
        add     x20, x20, #1
        b       1b
2:      mov     x0, x20
        bl      m_input
        MS      " is too long for one engine request (1048576 bytes)"
        ADRL    x2, s_ctx_exceeded
        ADRL    x3, s_input
        bl      fail_msg
        mov     x0, #1
        b       9f
3:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// rr_docs: the documents (g_vraw R_RAW) as server/ reads them, into the list
// (V_IN, V_N): strings, or objects whose "text" is a string. x22 = g_vreq.
// -> x0 = 0, or 1 with the error answered
// ----------------------------------------------------------------------------
rr_docs:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x23, [sp, #32]
        stp     x24, x25, [sp, #48]
        stp     x26, x27, [sp, #64]
        ADRL    x9, g_vraw
        ldr     x10, [x9, #R_HAS_RAW]
        cbz     x10, .Lrd_count                 // absent or null
        ldr     x26, [x9, #R_RAW]
        ldr     x27, [x9, #R_RAW_END]
        ldrb    w9, [x26]
        cmp     w9, #'"'                        // "" is as none; any other string is
        b.ne    1f                              // not a list
        add     x9, x26, #2
        cmp     x9, x27
        b.eq    .Lrd_count
        b       .Lrd_badjson
1:      cmp     w9, #'['
        b.ne    .Lrd_badjson
        add     x26, x26, #1
        mov     x19, x26
        bl      count_items
        cbz     x0, .Lrd_count
        cmp     x0, #DOC_MAX
        b.hi    .Lrd_count
        mov     x26, x19
        ldr     x24, [x22, #V_IN]
        mov     x25, #0
2:      WS
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    3f
        bl      js_str
        cbz     x0, .Lrd_badjson
        b       5f
3:      cmp     w9, #'{'
        b.ne    .Lrd_shape
        bl      doc_text                        // x0 = text or 0, x1 = length
        cbnz    x0, 5f
        cmn     x1, #1
        b.eq    .Lrd_badjson
        b       .Lrd_shape
5:      cmp     x25, #DOC_MAX                   // what was counted is not what is read: malformed
        b.hs    .Lrd_badjson
        cbz     x1, .Lrd_empty
        stp     x0, x1, [x24]
        str     xzr, [x24, #16]
        add     x24, x24, #VIN_SZ
        add     x25, x25, #1
        WS
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    2b
        cmp     w9, #']'                        // the list ends where js_raw found its end
        b.ne    .Lrd_badjson
        cmp     x26, x27
        b.ne    .Lrd_badjson
        str     x25, [x22, #V_N]
        mov     x0, #0
        b       .Lrd_ret
.Lrd_count:
        bl      m_reset
        MS      "documents must hold 1 to 1024 items"
        b       .Lrd_fail
.Lrd_shape:
        bl      m_reset
        MS      "documents["
        mov     x0, x25
        bl      m_n
        MS      "] must be a string or {\"text\": string}"
        b       .Lrd_fail
.Lrd_empty:
        bl      m_reset
        MS      "documents["
        mov     x0, x25
        bl      m_n
        MS      "] must be a non-empty UTF-8 string"
.Lrd_fail:
        ADRL    x2, s_invalid_value
        ADRL    x3, s_documents
        bl      fail_msg
        mov     x0, #1
        b       .Lrd_ret
.Lrd_badjson:
        mov     w0, #400
        ADRL    x1, s_t_invalid
        ADRL    x2, s_invalid_json
        mov     x3, #0
        ADRL    x4, s_m_badjson
        bl      vec_fail
        mov     x0, #1
.Lrd_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x23, [sp, #32]
        ldp     x24, x25, [sp, #48]
        ldp     x26, x27, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// doc_text: the cursor on '{' -> x0 = the string of its last "text" key (0
// if none, null, or not a string), x1 = its length; the cursor past '}'.
// x0 = 0, x1 = -1: malformed (js_raw, which has passed over it, looks at
// quotes and brackets only)
doc_text:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        mov     x22, #0                         // text
        mov     x23, #0
        add     x26, x26, #1
        WS
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.eq    8f
1:      WS
        bl      js_str
        cbz     x0, .Ldt_mal
        mov     x20, x0
        mov     x21, x1
        WS
        cmp     x26, x27
        b.hs    .Ldt_mal
        ldrb    w9, [x26], #1
        cmp     w9, #':'
        b.ne    .Ldt_mal
        WS
        KEY     "text", 3f
        bl      js_skip
        cbnz    x0, .Ldt_mal
        b       5f
3:      bl      js_null
        cbz     x0, 4f
        cmn     x22, #1
        b.eq    5f
        mov     x22, #0                         // "text": null
        b       5f
4:      ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    7f                              // not a string: the whole object fails
        bl      js_str
        cbz     x0, .Ldt_mal
        cmn     x22, #1
        b.eq    5f
        mov     x22, x0
        mov     x23, x1
5:      WS
        cmp     x26, x27
        b.hs    .Ldt_mal
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    1b
        cmp     w9, #'}'
        b.eq    9f
.Ldt_mal:
        mov     x22, #0
        mov     x23, #-1
        b       9f
7:      bl      js_skip
        cbnz    x0, .Ldt_mal
        mov     x22, #-1                        // poisoned
        b       5b
8:      add     x26, x26, #1
9:      cmn     x22, #1
        csel    x22, xzr, x22, eq
        mov     x0, x22
        mov     x1, x23
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// rr_prefix_size -> x0 = bytes of the shared prefix (x22 = request): six
// segments. Leaf; x9, x10.
rr_prefix_size:
        ldr     x9, [x22, #V_INSTR_LEN]
        ldr     x10, [x22, #V_QUERY_LEN]
        add     x9, x9, x10
        add     x0, x9, #RR_PRE_FIXED
        ret

// docs_fit -> x0 = 0, or 1 with "the query plus documents[i] is too long for
// one engine request (1048576 bytes)" answered
docs_fit:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        bl      rr_prefix_size
        add     x19, x0, #16
        mov     x20, #0
1:      ldr     x9, [x22, #V_N]
        cmp     x20, x9
        b.hs    3f
        ldr     x9, [x22, #V_IN]
        mov     x10, #VIN_SZ
        madd    x9, x20, x10, x9
        ldr     x9, [x9, #8]
        add     x9, x9, x19
        add     x9, x9, #RR_DOC_FIXED
        mov     x10, #W_MAXPAY
        cmp     x9, x10
        b.hi    2f
        add     x20, x20, #1
        b       1b
2:      bl      m_reset
        MS      "the query plus documents["
        mov     x0, x20
        bl      m_n
        MS      "] is too long for one engine request (1048576 bytes)"
        ADRL    x2, s_ctx_exceeded
        ADRL    x3, s_documents
        bl      fail_msg
        mov     x0, #1
        b       9f
3:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// vec_build(x0 = job, x1 = dst, x2 = end) -> x0 = end of the payload, 0: no
// room (cannot happen after the checks above): the next frame, as many
// inputs from V_NEXT as fit the engine's limits, packed as server/ packs
// them; V_END is where it stops. (engine_start, asmllm.s)
// ----------------------------------------------------------------------------
        .type vec_build, %function
vec_build:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        add     x22, x19, #J_V
        str     xzr, [x22, #V_GOT]
        str     xzr, [x22, #V_ACK]
        add     x20, x1, #16                    // write pointer
        mov     x24, x1                         // payload start
        mov     x23, #0                         // segments
        mov     x25, #0                         // marks
        mov     x26, #16                        // bytes
        ldr     x27, [x22, #V_NEXT]
        ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.ne    1f
        bl      rr_prefix_size
        add     x26, x26, x0
        mov     x23, #6
        bl      put_prefix
1:      ldr     x9, [x22, #V_N]
        cmp     x27, x9
        b.hs    8f
        ldr     x10, [x22, #V_IN]
        mov     x11, #VIN_SZ
        madd    x21, x27, x11, x10              // the entry
        ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.eq    2f
        mov     x0, x21
        bl      emb_size
        mov     x10, #4                         // segments, marks of the group
        mov     x11, #2
        b       3f
2:      ldr     x0, [x21, #8]
        add     x0, x0, #RR_DOC_FIXED
        mov     x10, #14
        mov     x11, #3
3:      add     x12, x23, x10
        add     x13, x25, x11
        add     x14, x26, x0
        cmp     x13, #W_MAXMARK
        b.hi    8f
        cmp     x12, #W_MAXSEG
        b.hi    8f
        mov     x15, #W_MAXPAY
        cmp     x14, x15
        b.hi    8f
        mov     x23, x12
        mov     x25, x13
        mov     x26, x14
        ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.eq    4f
        bl      put_emb_group
        b       5f
4:      bl      put_doc_group
5:      add     x27, x27, #1
        b       1b
8:      ldr     x9, [x22, #V_NEXT]
        cmp     x27, x9
        b.eq    9f                              // nothing fits: no frame
        str     x27, [x22, #V_END]
        str     wzr, [x24]                      // flags
        str     w23, [x24, #4]                  // segments
        str     xzr, [x24, #8]
        mov     x0, x20
        b       10f
9:      mov     x0, #0
10:     ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret
        .size vec_build, . - vec_build

// segment writers at x20 (advanced). Leaves unless they copy.
// seg_tok(w0 = id): a TOKENS segment of one id
seg_tok:
        mov     w9, #SEG_TOKENS
        mov     w10, #1
        stp     w9, w10, [x20], #8
        str     w0, [x20], #4
        ret
// seg_mark(w0 = kind): GROUP, CAND or MARK (no data)
seg_mark:
        stp     w0, wzr, [x20], #8
        ret
// seg_text_open(x0 = length): a TEXT segment's head; then the bytes, put_bytes
seg_text_open:
        mov     w9, #SEG_TEXT
        stp     w9, w0, [x20], #8
        ret
// put_bytes(x0 = bytes, x1 = length)
put_bytes:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x2, x1
        mov     x1, x0
        mov     x0, x20
        add     x20, x20, x2
        bl      k_memcpy
        ldp     x29, x30, [sp], #16
        ret
// put_text(x0 = bytes, x1 = length): a whole TEXT segment
put_text:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        mov     x0, x1
        bl      seg_text_open
        ldp     x0, x1, [sp, #16]
        bl      put_bytes
        ldp     x29, x30, [sp], #32
        ret

// put_emb_group (x21 = entry, x22 = request): GROUP, the text or ids, the
// <|endoftext|> segment, MARK
put_emb_group:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x26, x27, [sp, #16]
        stp     x23, x24, [sp, #32]
        mov     w0, #SEG_GROUP
        bl      seg_mark
        ldp     x0, x1, [x21]
        ldr     x9, [x21, #16]
        tbnz    x9, #63, 1f
        bl      put_text
        b       3f
1:      and     x9, x9, #0x7fffffffffffffff     // the ids, read again from the JSON
        mov     w10, #SEG_TOKENS
        stp     w10, w9, [x20], #8
        mov     x26, x0
        add     x27, x0, x1
2:      bl      js_ws
        cmp     x26, x27
        b.hs    3f
        ldrb    w9, [x26]
        cmp     w9, #','
        b.ne    21f
        add     x26, x26, #1
        b       2b
21:     bl      js_num
        str     w0, [x20], #4
        b       2b
3:      ldr     x0, [x22, #V_EOS]
        bl      seg_tok
        mov     w0, #SEG_MARK
        bl      seg_mark
        ldp     x26, x27, [sp, #16]
        ldp     x23, x24, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// put_prefix (x22 = request): the reranker prompt up to the document
put_prefix:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w0, =Q3_IM_START
        bl      seg_tok
        ADRL    x0, s_sys
        mov     x1, #SYS_LEN
        bl      put_text
        ldr     w0, =Q3_IM_END
        bl      seg_tok
        ADRL    x0, s_nl
        mov     x1, #1
        bl      put_text
        ldr     w0, =Q3_IM_START
        bl      seg_tok
        ldr     x0, [x22, #V_INSTR_LEN]         // "user\n<Instruct>: " I "\n<Query>: " Q "\n"
        ldr     x9, [x22, #V_QUERY_LEN]
        add     x0, x0, x9
        add     x0, x0, #(PRE_A_LEN + PRE_B_LEN + 1)
        bl      seg_text_open
        ADRL    x0, s_pre_a
        mov     x1, #PRE_A_LEN
        bl      put_bytes
        ldp     x0, x1, [x22, #V_INSTR]
        bl      put_bytes
        ADRL    x0, s_pre_b
        mov     x1, #PRE_B_LEN
        bl      put_bytes
        ldp     x0, x1, [x22, #V_QUERY]
        bl      put_bytes
        ADRL    x0, s_nl
        mov     x1, #1
        bl      put_bytes
        ldp     x29, x30, [sp], #16
        ret

// put_doc_group (x21 = entry): GROUP, "<Document>: " D, <|im_end|>, "\n",
// <|im_start|>, "assistant\n", <think>, "\n\n", </think>, "\n\n", then CAND
// "yes" and CAND "no"
put_doc_group:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     w0, #SEG_GROUP
        bl      seg_mark
        ldr     x0, [x21, #8]
        add     x0, x0, #DOC_LEN
        bl      seg_text_open
        ADRL    x0, s_doc
        mov     x1, #DOC_LEN
        bl      put_bytes
        ldp     x0, x1, [x21]
        bl      put_bytes
        ldr     w0, =Q3_IM_END
        bl      seg_tok
        ADRL    x0, s_nl
        mov     x1, #1
        bl      put_text
        ldr     w0, =Q3_IM_START
        bl      seg_tok
        ADRL    x0, s_asst
        mov     x1, #10
        bl      put_text
        ldr     w0, =Q3_THINK_S
        bl      seg_tok
        ADRL    x0, s_nl2
        mov     x1, #2
        bl      put_text
        ldr     w0, =Q3_THINK_E
        bl      seg_tok
        ADRL    x0, s_nl2
        mov     x1, #2
        bl      put_text
        mov     w0, #SEG_CAND
        bl      seg_mark
        mov     w0, #Q3_YES
        bl      seg_tok
        mov     w0, #SEG_CAND
        bl      seg_mark
        mov     w0, #Q3_NO
        bl      seg_tok
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// ----------------------------------------------------------------------------
// vec_result(x0 = job, w1 = frame type, x2 = payload, x3 = length): a HIDDEN
// frame (embeddings: the vector printed into the answer at once) or a
// SCORED one (rerank: its log-probability kept in J_TEXT). (asmllm.s,
// guest_stdout)
// ----------------------------------------------------------------------------
        .type vec_result, %function
vec_result:
        stp     x29, x30, [sp, #-144]!
        mov     x29, sp
        stp     d8, d9, [sp, #112]
        str     d10, [sp, #128]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        add     x22, x19, #J_V
        mov     x20, x2
        mov     x21, x3
        ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.eq    .Lvr_score
        cmp     w1, #WT_HIDDEN
        b.ne    .Lvr_bad
        cmp     x21, #16
        b.lo    .Lvr_bad
        ldp     w23, w24, [x20]                 // group, mark
        ldr     w25, [x20, #8]                  // values
        lsl     x9, x25, #2
        add     x9, x9, #16
        cmp     x9, x21
        b.ne    .Lvr_bad
        ldr     x9, [x22, #V_GOT]               // in order, mark 0, not empty
        cmp     x23, x9
        b.ne    .Lvr_bad
        cbnz    w24, .Lvr_bad
        cbz     w25, .Lvr_bad
        add     x9, x9, #1
        str     x9, [x22, #V_GOT]
        ldr     x9, [x22, #V_ERR]
        cbnz    x9, .Lvr_ret
        ldr     x9, [x22, #V_VDIM]              // the first vector: its length, and
        cbnz    x9, 1f                          // dimensions checked against it
        str     x25, [x22, #V_VDIM]
        ldr     x10, [x22, #V_HASDIM]
        cbz     x10, 1f
        ldr     x10, [x22, #V_DIM]
        cmp     x10, #1
        b.lt    .Lvr_dims
        cmp     x10, x25
        b.hi    .Lvr_dims
1:      mov     x26, x25                        // values printed: dimensions, or all
        ldr     x10, [x22, #V_HASDIM]
        cbz     x10, 2f
        ldr     x26, [x22, #V_DIM]
        cmp     x26, x25
        b.hi    .Lvr_bad
2:      ADRL    x9, g_engine_info               // room for the worst case, and for the
        ldr     x24, [x9, #EI_NAME]             // model's name behind the last vector
        mov     x0, x24
        bl      k_strlen
        mov     x1, x0
        mov     x0, x24
        bl      json_room                       // -> x9
        add     x9, x9, x26, lsl #4
        add     x9, x9, #128
        ldr     x10, [x22, #V_BODY]
        add     x9, x9, x10
        ldr     x11, =OUT_LIMIT
        cmp     x9, x11
        b.hi    .Lvr_big
        // L2 norm of the first x26 values, float64, fused (server/'s embedVector)
        add     x27, x20, #16
        movi    d0, #0
        mov     x9, #0
3:      cmp     x9, x26
        b.hs    4f
        ldr     s1, [x27, x9, lsl #2]
        fcvt    d1, s1
        fmadd   d0, d1, d1, d0
        add     x9, x9, #1
        b       3b
4:      fmov    d8, d0                          // ss (d8: callee-saved, kept below)
        str     d8, [sp, #96]
        // the answer at J_OUT + BODY_OFF + V_BODY
        ldr     x28, [x19, #J_OUTV]
        add     x28, x28, #BODY_OFF
        ldr     x9, [x22, #V_BODY]
        add     x28, x28, x9
        LDG     x9, g_ob
        str     x9, [sp, #104]                  // g_ob is borrowed: put back at the end
        STG     x28, g_ob
        ldr     x9, [x22, #V_BODY]
        cbnz    x9, 5f
        ADRL    x0, s_emb_head
        bl      ob_s
        b       6f
5:      mov     w0, #','
        bl      ob_c
6:      ADRL    x0, s_emb_obj
        bl      ob_s
        ldr     x0, [x22, #V_NEXT]
        add     x0, x0, x23
        bl      ob_u
        ADRL    x0, s_emb_vec
        bl      ob_s
        LDG     x28, g_ob
        ldr     d8, [sp, #96]
        fcmp    d8, #0.0
        b.eq    7f
        fsqrt   d9, d8
        fmov    d10, #1.0
        fdiv    d9, d10, d9                     // inv = 1 / sqrt(ss)
        b       8f
7:      movi    d9, #0                          // ss 0: zeros
8:      ldr     x9, [x22, #V_FMT]
        cbnz    x9, .Lvr_b64
        mov     w9, #'['
        strb    w9, [x28], #1
        mov     x24, #0
9:      cmp     x24, x26
        b.hs    10f
        cbz     x24, 91f
        mov     w9, #','
        strb    w9, [x28], #1
91:     bl      .Lvr_value                      // s0 = the value, normalised
        fmov    w0, s0
        mov     x1, x28
        bl      fmt_g32
        mov     x28, x0
        add     x24, x24, #1
        b       9b
10:     mov     w9, #']'
        strb    w9, [x28], #1
        b       .Lvr_close
.Lvr_b64:                                       // base64 of the little-endian float32s
        mov     w9, #'"'
        strb    w9, [x28], #1
        ADRL    x25, b64_digits
        mov     x24, #0                         // value index
        mov     x23, #0                         // bits held
        mov     x21, #0                         // count of bits held
11:     cmp     x24, x26
        b.hs    13f
        bl      .Lvr_value
        fmov    w10, s0
        mov     x11, #4
12:     and     x12, x10, #0xff                 // byte by byte, low first
        lsr     x10, x10, #8
        lsl     x23, x23, #8
        orr     x23, x23, x12
        add     x21, x21, #8
        bl      .Lvr_b64out
        subs    x11, x11, #1
        b.ne    12b
        add     x24, x24, #1
        b       11b
13:     cbz     x21, 15f                        // the rest, padded
        mov     x9, #6
        sub     x9, x9, x21                     // 2 or 4 bits held: pad to 6
        lsl     x23, x23, x9
        and     x23, x23, #0x3f
        ldrb    w9, [x25, x23]
        strb    w9, [x28], #1
        mov     w9, #'='
        strb    w9, [x28], #1
        cmp     x21, #2
        b.ne    15f
        strb    w9, [x28], #1                   // 2 bits held (one byte over): "=="
15:     mov     w9, #'"'
        strb    w9, [x28], #1
.Lvr_close:
        mov     w9, #'}'
        strb    w9, [x28], #1
        ldr     x9, [x19, #J_OUTV]
        add     x9, x9, #BODY_OFF
        sub     x9, x28, x9
        str     x9, [x22, #V_BODY]
        ldr     x9, [sp, #104]
        STG     x9, g_ob
        b       .Lvr_ret
.Lvr_score:
        cmp     w1, #WT_SCORED
        b.ne    .Lvr_bad
        cmp     x21, #24
        b.ne    .Lvr_bad
        ldp     w23, w24, [x20]                 // group, candidate
        ldr     x9, [x22, #V_END]
        ldr     x10, [x22, #V_NEXT]
        sub     x9, x9, x10
        cmp     x23, x9
        b.hs    .Lvr_bad
        cmp     w24, #1
        b.hi    .Lvr_bad
        add     x10, x10, x23                   // the document
        ldr     x11, [x19, #J_TEXTV]
        add     x11, x11, x10, lsl #4
        ldr     x12, [x20, #16]
        str     x12, [x11, x24, lsl #3]
        ldr     x9, [x22, #V_GOT]
        add     x9, x9, #1
        str     x9, [x22, #V_GOT]
        b       .Lvr_ret
.Lvr_dims:
        mov     x9, #VE_DIMS
        str     x9, [x22, #V_ERR]
        b       .Lvr_ret
.Lvr_big:
        mov     x9, #VE_BIG
        str     x9, [x22, #V_ERR]
        b       .Lvr_ret
.Lvr_bad:
        mov     x9, #VE_ENGINE
        str     x9, [x22, #V_ERR]
.Lvr_ret:
        mov     x0, #0
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     d8, d9, [sp, #112]
        ldr     d10, [sp, #128]
        ldp     x29, x30, [sp], #144
        ret
// .Lvr_value: s0 = float32(float64(value x24) * inv); x27 values, d9 inv.
// Leaf.
.Lvr_value:
        ldr     s0, [x27, x24, lsl #2]
        fcvt    d0, s0
        fmul    d0, d0, d9
        fcvt    s0, d0
        ret
// .Lvr_b64out: the six-bit groups of x23 (x21 bits) out to x28. Leaf.
.Lvr_b64out:
1:      cmp     x21, #6
        b.lo    2f
        sub     x21, x21, #6
        lsr     x9, x23, x21
        and     x9, x9, #0x3f
        ldrb    w9, [x25, x9]
        strb    w9, [x28], #1
        b       1b
2:      mov     x9, #1
        lsl     x9, x9, x21
        sub     x9, x9, #1
        and     x23, x23, x9
        ret
        .size vec_result, . - vec_result
        .ltorg

// ----------------------------------------------------------------------------
// vec_done(x0 = job) -> x0 = 1: the job runs on (its next frame started, or
// to be started at the next look); 0: it is over (job_finalize). Its frame's
// end (GR_DONE) is taken in once.
// ----------------------------------------------------------------------------
        .type vec_done, %function
vec_done:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x22, [sp, #16]
        mov     x19, x0
        add     x22, x19, #J_V
        ldr     x9, [x22, #V_ACK]
        cbnz    x9, 3f
        mov     x9, #1
        str     x9, [x22, #V_ACK]
        ldr     w9, [x19, #J_GRV + GR_STATUS]
        cbnz    w9, 8f                          // refused: the error answer
        ldr     w9, [x19, #J_GRV + GR_WSTOP]    // SCORED / POINTED, else the engine
        ldr     x10, [x19, #J_VKIND]            // stopped it short
        mov     w11, #WS_POINTED
        cmp     x10, #2
        mov     w12, #WS_SCORED
        csel    w11, w12, w11, eq
        cmp     w9, w11
        b.ne    2f
        ldr     x9, [x22, #V_END]               // every result of the frame
        ldr     x11, [x22, #V_NEXT]
        sub     x9, x9, x11
        cmp     x10, #2
        b.ne    1f
        lsl     x9, x9, #1                      // two candidates a document
1:      ldr     x11, [x22, #V_GOT]
        cmp     x9, x11
        b.eq    21f
2:      ldr     x9, [x22, #V_ERR]
        cbnz    x9, 21f
        mov     x9, #VE_ENGINE
        str     x9, [x22, #V_ERR]
21:     ldr     x9, [x19, #J_GRV + GR_NPROMPT]
        ldr     x10, [x22, #V_NPROMPT]
        add     x10, x10, x9
        str     x10, [x22, #V_NPROMPT]
        ldr     x9, [x22, #V_END]
        str     x9, [x22, #V_NEXT]
3:      ldr     x9, [x22, #V_ERR]
        cbnz    x9, 8f
        ldr     x9, [x22, #V_NEXT]
        ldr     x10, [x22, #V_N]
        cmp     x9, x10
        b.hs    8f
        ldr     x9, [x19, #32]                  // J_FLAGS: JF_GONE
        tbnz    x9, #2, 8f
        add     x0, x19, #J_GRV                 // the next frame in the same slot
        ldr     x1, [x19, #8]                   // J_SLOT
        bl      engine_start
        cmp     x0, #START_AGAIN
        b.eq    7f
        cbnz    x0, 6f
        mov     x0, #1
        b       9f
6:      str     w0, [x19, #J_GRV + GR_STATUS]   // refused at once
        mov     w9, #1
        str     w9, [x19, #J_GRV + GR_DONE]
        b       8f
7:      mov     x0, #1                          // not now: the next look
        b       9f
8:      mov     x0, #0
9:      ldp     x19, x22, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size vec_done, . - vec_done

// ----------------------------------------------------------------------------
// vec_finalize(x0 = job): the answer or the error, the job entered
// (job_finalize, api.s; g_gen holds a copy of its request)
// ----------------------------------------------------------------------------
        .type vec_finalize, %function
vec_finalize:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        add     x22, x19, #J_V
        ldr     w0, [x19, #J_GRV + GR_STATUS]
        cbz     w0, 1f
        sxtw    x0, w0
        add     x22, x19, #J_GRV                // gen_error reads GR_ERRMSG at x22
        bl      gen_error                       // w0 status, x21 type, x22 code, x23 param, x24 message
        mov     x2, x22
        add     x22, x19, #J_V
        ldrb    w9, [x23]                       // "messages" -> input / documents
        cmp     w9, #'m'
        b.ne    11f
        ADRL    x23, s_input
        ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.ne    11f
        ADRL    x23, s_documents
11:     mov     x1, x21
        mov     x3, x23
        mov     x4, x24
        b       .Lvf_fail_regs
1:      ldr     x9, [x22, #V_ERR]
        cmp     x9, #VE_ENGINE
        b.ne    2f
        mov     w0, #500
        ADRL    x1, s_t_server
        ADRL    x2, s_engine_error
        mov     x3, #0
        ADRL    x4, s_m_engine
        b       .Lvf_fail_regs
2:      cmp     x9, #VE_DIMS
        b.ne    3f
        bl      m_reset
        MS      "dimensions must be between 1 and "
        ldr     x0, [x22, #V_VDIM]
        bl      m_n
        ADRL    x2, s_invalid_value
        ADRL    x3, s_dimensions
        bl      fail_msg
        b       .Lvf_ret
3:      cmp     x9, #VE_BIG
        b.ne    4f
        mov     w0, #413
        ADRL    x1, s_t_invalid
        ADRL    x2, s_too_large
        mov     x3, #0
        ADRL    x4, s_m_too_large
        b       .Lvf_fail_regs
4:      ldr     x9, [x19, #J_VKIND]
        cmp     x9, #2
        b.eq    .Lvf_rerank
        // ---- embeddings: the vectors are in J_OUT; the tail, then the reply
        ldr     x20, [x19, #J_OUTV]
        add     x20, x20, #BODY_OFF             // body start
        ldr     x9, [x22, #V_BODY]
        add     x9, x20, x9
        LDG     x21, g_resp
        LDG     x23, g_ob
        STG     x20, g_resp
        STG     x9, g_ob
        ADRL    x0, s_emb_tail
        bl      ob_s
        bl      model_json
        bl      usage_json
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        STG     x21, g_resp
        STG     x23, g_ob
        b       .Lvf_ret
.Lvf_rerank:
        // ---- rerank: scores, a stable sort, the first top_n
        ldr     x20, [x19, #J_TEXTV]            // lp pairs, then scores, then the order
        ldr     x21, [x22, #V_N]
        add     x23, x20, x21, lsl #4           // scores (f64)
        add     x24, x23, x21, lsl #3           // order (u32)
        mov     x25, #0
5:      cmp     x25, x21
        b.hs    6f
        add     x9, x20, x25, lsl #4
        ldp     d1, d2, [x9]                    // yes, no
        fsub    d0, d2, d1
        bl      exp_exact
        fmov    d1, #1.0
        fadd    d0, d1, d0
        fdiv    d0, d1, d0
        str     d0, [x23, x25, lsl #3]
        str     w25, [x24, x25, lsl #2]
        add     x25, x25, #1
        b       5b
6:      mov     x25, #1                         // insertion sort, higher first, stable
7:      cmp     x25, x21
        b.hs    10f
        ldr     w26, [x24, x25, lsl #2]
        ldr     d3, [x23, x26, lsl #3]
        mov     x27, x25
8:      cbz     x27, 9f
        sub     x9, x27, #1
        ldr     w10, [x24, x9, lsl #2]
        ldr     d4, [x23, x10, lsl #3]
        fcmp    d4, d3                          // move on while the one before is lower
        b.ge    9f
        str     w10, [x24, x27, lsl #2]
        mov     x27, x9
        b       8b
9:      str     w26, [x24, x27, lsl #2]
        add     x25, x25, #1
        b       7b
10:     bl      ob_reset
        ADRL    x0, s_rr_model
        bl      ob_s
        bl      model_json
        ADRL    x0, s_rr_results
        bl      ob_s
        ldr     x26, [x22, #V_TOPN]
        mov     x25, #0
11:     cmp     x25, x26
        b.hs    13f
        cbz     x25, 12f
        mov     w0, #','
        bl      ob_c
12:     ldr     w27, [x24, x25, lsl #2]         // the document
        ADRL    x0, s_rr_index
        bl      ob_s
        mov     x0, x27
        bl      ob_u
        ADRL    x0, s_rr_score
        bl      ob_s
        ldr     x0, [x23, x27, lsl #3]
        LDG     x1, g_ob
        bl      fmt_json64
        STG     x0, g_ob
        ldr     x9, [x22, #V_RETDOC]
        cbz     x9, 121f
        ADRL    x0, s_rr_doc
        bl      ob_s
        ldr     x9, [x22, #V_IN]
        mov     x10, #VIN_SZ
        madd    x9, x27, x10, x9
        ldp     x0, x1, [x9]
        bl      json_room                       // as a JSON string it can be six times as long
        LDG     x10, g_ob
        LDG     x11, g_resp
        add     x9, x9, x10
        sub     x9, x9, x11
        ldr     x10, =OUT_LIMIT
        cmp     x9, x10
        b.hi    .Lvf_big
        bl      ob_json
        mov     w0, #'}'
        bl      ob_c
121:    mov     w0, #'}'
        bl      ob_c
        add     x25, x25, #1
        b       11b
13:     ADRL    x0, s_rr_usage
        bl      ob_s
        bl      usage_json
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        b       .Lvf_ret
.Lvf_big:
        mov     w0, #413
        ADRL    x1, s_t_invalid
        ADRL    x2, s_too_large
        mov     x3, #0
        ADRL    x4, s_m_too_large
.Lvf_fail_regs:
        bl      vec_fail
.Lvf_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret
        .size vec_finalize, . - vec_finalize

// json_room(x0 = bytes, x1 = length) -> x9 = at least the bytes that ob_json
// makes of them (six for a control character and < > &, two for a quote, a
// backslash and each byte of U+2028). Leaf; x0, x1 as they were; x10-x12.
json_room:
        mov     x9, #2
        mov     x10, #0
1:      cmp     x10, x1
        b.hs    9f
        ldrb    w11, [x0, x10]
        add     x10, x10, #1
        mov     x12, #6
        cmp     w11, #0x20
        b.lo    2f
        cmp     w11, #'&'
        b.eq    2f
        cmp     w11, #'<'
        b.eq    2f
        cmp     w11, #'>'
        b.eq    2f
        mov     x12, #2
        cmp     w11, #'"'
        b.eq    2f
        cmp     w11, #'\\'
        b.eq    2f
        mov     x12, #4
        cmp     w11, #0xE2
        b.eq    2f
        mov     x12, #1
2:      add     x9, x9, x12
        b       1b
9:      ret

// model_json: the served model's name as a JSON string, at g_ob
model_json:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x9, g_engine_info
        ldr     x19, [x9, #EI_NAME]
        mov     x0, x19
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// usage_json (x22 = request): {"prompt_tokens":N,"total_tokens":N}}\n
usage_json:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADRL    x0, s_usage_a
        bl      ob_s
        ldr     x0, [x22, #V_NPROMPT]
        bl      ob_u
        ADRL    x0, s_usage_b
        bl      ob_s
        ldr     x0, [x22, #V_NPROMPT]
        bl      ob_u
        ADRL    x0, s_usage_c
        bl      ob_s
        ldp     x29, x30, [sp], #16
        ret

        .section .rodata
s_path_emb:     .asciz "/v1/embeddings"
s_path_rr:      .asciz "/v1/rerank"
s_input:        .asciz "input"
s_documents:    .asciz "documents"
s_dimensions:   .asciz "dimensions"
s_invalid_value: .asciz "invalid_value"
s_invalid_json: .asciz "invalid_json"
s_ctx_exceeded: .asciz "context_length_exceeded"
s_engine_error: .asciz "engine_error"
s_too_large:    .asciz "answer_too_large"
s_t_server:     .asciz "server_error"
s_queue_full:   .asciz "queue_full"
s_m_queue_full: .asciz "too many requests waiting; retry later"
s_m_engine:     .asciz "engine failure"
s_m_badjson:    .asciz "invalid JSON body"
s_m_too_large:  .asciz "the answer would exceed 4 MiB; send fewer inputs at a time"
s_emb_head:     .asciz "{\"object\":\"list\",\"data\":["
s_emb_obj:      .asciz "{\"object\":\"embedding\",\"index\":"
s_emb_vec:      .asciz ",\"embedding\":"
s_emb_tail:     .asciz "],\"model\":"
s_usage_a:      .asciz ",\"usage\":{\"prompt_tokens\":"
s_usage_b:      .asciz ",\"total_tokens\":"
s_usage_c:      .asciz "}}\n"
s_rr_model:     .asciz "{\"model\":"
s_rr_results:   .asciz ",\"object\":\"list\",\"results\":["
s_rr_index:     .asciz "{\"index\":"
s_rr_score:     .asciz ",\"relevance_score\":"
s_rr_doc:       .asciz ",\"document\":{\"text\":"
s_rr_usage:     .asciz "]"
s_sys:          .ascii "system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
s_sys_end:
s_pre_a:        .ascii "user\n<Instruct>: "
s_pre_a_end:
s_pre_b:        .ascii "\n<Query>: "
s_pre_b_end:
s_doc:          .ascii "<Document>: "
s_doc_end:
s_def_instr:    .ascii "Given a web search query, retrieve relevant passages that answer the query"
s_def_instr_end:
s_nl:           .ascii "\n"
s_nl2:          .ascii "\n\n"
s_asst:         .ascii "assistant\n"
b64_digits:     .ascii "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        .if     (s_sys_end - s_sys) != SYS_LEN || (s_pre_a_end - s_pre_a) != PRE_A_LEN
        .error  "SYS_LEN / PRE_A_LEN"
        .endif
        .if     (s_pre_b_end - s_pre_b) != PRE_B_LEN || (s_doc_end - s_doc) != DOC_LEN
        .error  "PRE_B_LEN / DOC_LEN"
        .endif
        .if     (s_def_instr_end - s_def_instr) != DEF_INSTR_LEN
        .error  "DEF_INSTR_LEN"
        .endif

        .bss
        .balign 16
g_vreq:         .skip V_SIZE
g_vraw:         .skip VRAW_SIZE
g_vmsg_p:       .quad 0
g_vtcb:         .quad 0                         // the connection of the request being read
g_vmsg:         .skip 512
g_vin:          .skip TCP_MAX_CONN * VIN_CONN
