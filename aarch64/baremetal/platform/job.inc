// job.inc -- a request that passed its checks, as api.s keeps it, for that file and tools.s (vec.s and decide.s keep
// what is theirs from J_MSGS on)
        .equ    CONTENT_SIZE,   524288
        .equ    STOP_MAX,       4               // stop texts of a request, and the bytes of one (server/stop.go)
        .equ    STOP_BYTES,     256
        .equ    J_STATE,        0               // JS_*
        .equ    J_SLOT,         8               // engine slot while JS_RUN, or -1
        .equ    J_TCB,          16
        .equ    J_SEQ,          24              // order of arrival
        .equ    J_FLAGS,        32              // JF_*
        .equ    J_OUT,          40              // answer buffer (OUT_SIZE), or 0
        .equ    J_OUT_LEN,      48              // bytes in it
        .equ    J_OUT_SENT,     56              // of which handed to TCP
        .equ    J_TEXT,         64              // text buffer (CONTENT_SIZE): g_content
        .equ    J_TEXT_LEN,     72
        .equ    J_LAST,         80              // last look at a full send buffer (ns), or 0
        .equ    J_CREATED,      88
        .equ    J_AB,           96              // which answer buffer pair
        .equ    J_ID,           104             // 32 bytes
        .equ    J_GR,           136             // the engine request (GR_SIZE)
        .equ    J_VKIND,        344             // 0 chat; 1 embeddings, 2 rerank (vec.s), 3 decide.s
        .equ    J_MSGS,         352             // MAX_MESSAGES * MSG_SIZE; vec.s's state
        .if     J_GR + GR_SIZE > J_VKIND
        .error  "J_GR"
        .endif
        .equ    J_RC,           J_MSGS + MAX_MESSAGES * MSG_SIZE // its receipt (RC_SIZE); chat jobs only
        .equ    J_STOP,         J_RC + RC_SIZE  // its stop texts: how many,
        .equ    J_STOP_HIT,     J_STOP + 8      // which one ended the answer (from 1), or 0
        .equ    J_TOKENS,       J_STOP + 16     // the answer's tokens so far
        .equ    J_STOP_LEN,     J_STOP + 24     // their lengths,
        .equ    J_STOP_TEXT,    J_STOP_LEN + 8 * STOP_MAX // and STOP_BYTES for each
// Its log-probabilities, as JSON, wait at the end of its answer buffer until the text of their tokens goes out,
// the first at the very end: {text, u32 bytes of it, u32 where its token ends in the answer's text}
        .equ    J_GOT,          J_STOP_TEXT + STOP_MAX * STOP_BYTES // bytes of the answer's text from the engine,
        .equ    J_GONE,         J_GOT + 8       // and those before a stop text, or what may be one
        .equ    J_LP,           J_GOT + 16      // bytes taken at the end of J_OUT,
        .equ    J_LP_PAST,      J_GOT + 24      // of which are over,
        .equ    J_LP_FROM,      J_GOT + 32      // and where the next one's token begins in the text
        .equ    J_LOG,          J_GOT + 40      // with tools: bytes at the beginning of J_OUT that a whole answer keeps (tools.s),
        .equ    J_TL,           J_GOT + 48      // and the request (TL_SIZE)
        .equ    J_OWNER,        J_TL + TL_SIZE  // 32 bytes at GR_OWNER (keep.s)
        .equ    J_SIZE,         8192
        .if     J_OWNER + 32 > J_SIZE
        .error  "J_SIZE"
        .endif
        .if     T_SIZE != 128
        .error  "job_of assumes T_SIZE 128"
        .endif
        .equ    JS_FREE,        0
        .equ    JS_QUEUED,      1
        .equ    JS_RUN,         2
        .equ    JS_SEND,        3
        .equ    JF_STREAM,      1
        .equ    JF_USAGE,       2
        .equ    JF_GONE,        4               // the client left or stalled: cancelled, no answer
        .equ    JF_OVER,        8               // its answer buffer filled, or it stalled: reset
        .equ    JF_DEFER,       16              // a structured stream, or one with a receipt: its head waits for the first token
        .equ    JF_LARGE,       32              // its log-probabilities don't fit: an error
        .equ    LP_FRAME,       8192            // a LOGPROBS frame: at most 21 tokens of 255 bytes
        .equ    OUT_SIZE,       4194304         // the largest answer (as RESP_SIZE of http.s)
        .equ    DEF_QUEUE,      24              // with 4 running it leaves 4 of the 32 connections for health checks
        .equ    SEND_STALL_NS,  10000000000     // a client may leave its send buffer full this long
