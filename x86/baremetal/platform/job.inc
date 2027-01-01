; job.inc -- a request that passed its checks, as api.asm keeps it, for that file and tools.asm (vec.asm and decide.asm keep
; what is theirs from J_MSGS on)
%define STOP_BYTES      256
%define STOP_MAX        4               ; stop texts of a request, and the bytes of one (server/stop.go)
%define J_STATE         0               ; JS_*
%define J_SLOT          8               ; engine slot while JS_RUN, or -1
%define J_TCB           16
%define J_SEQ           24              ; order of arrival
%define J_FLAGS         32              ; JF_*
%define J_OUT           40              ; answer buffer (OUT_SIZE), or 0
%define J_OUT_LEN       48              ; bytes in it
%define J_OUT_SENT      56              ; of which handed to TCP
%define J_TEXT          64              ; text buffer (CONTENT_SIZE): g_content
%define J_TEXT_LEN      72
%define J_LAST          80              ; last look at a full send buffer (ns), or 0
%define J_CREATED       88
%define J_AB            96              ; which answer buffer pair
%define J_ID            104             ; 32 bytes
%define J_GR            136             ; the engine request (GR_SIZE)
%define J_VKIND         368             ; 0 chat; 1 embeddings, 2 rerank (vec.asm), 3 decide.asm
%define J_MSGS          376             ; JOB_MESSAGES * MSG_SIZE; vec.asm's state
%if J_GR + GR_SIZE > J_VKIND
%error "J_GR"
%endif
%define J_RC            (J_MSGS + JOB_MESSAGES * MSG_SIZE) ; its receipt (RC_SIZE); chat jobs only
%define J_STOP          (J_RC + RC_SIZE) ; its stop texts: how many,
%define J_STOP_HIT      (J_STOP + 8)    ; which one ended the answer (from 1), or 0
%define J_TOKENS        (J_STOP + 16)   ; the answer's tokens so far
%define J_STOP_LEN      (J_STOP + 24)   ; their lengths,
%define J_STOP_TEXT     (J_STOP_LEN + 8 * STOP_MAX) ; and STOP_BYTES for each
; Its log-probabilities, as JSON, wait at the end of its answer buffer until the text of their tokens goes out,
; the first at the very end: {text, u32 bytes of it, u32 where its token ends in the answer's text}
%define J_GOT           (J_STOP_TEXT + STOP_MAX * STOP_BYTES) ; bytes of the answer's text from the engine,
%define J_GONE          (J_GOT + 8)     ; and those before a stop text, or what may be one
%define J_LP            (J_GOT + 16)    ; bytes taken at the end of J_OUT,
%define J_LP_PAST       (J_GOT + 24)    ; of which are over,
%define J_LP_FROM       (J_GOT + 32)    ; and where the next one's token begins in the text
%define J_LOG           (J_GOT + 40)    ; with tools: bytes at the beginning of J_OUT that a whole answer keeps (tools.asm),
%define J_TL            (J_GOT + 48)    ; and the request (TL_SIZE)
%define J_WHY           (J_TL + TL_SIZE) ; why the engine refused it (job_refused), texts with a zero byte: the words that
%define WHY_SIZE        256             ; GR_ERRMSG points to,
%define J_WHY_CODE      (J_WHY + WHY_SIZE) ; and with tools the rules' code and param, or none
%define WHY_CODE_SIZE   40
%define J_WHY_PARAM     (J_WHY_CODE + WHY_CODE_SIZE)
%define WHY_PARAM_SIZE  64
%define J_SIZE          8704            ; (UN_SIZE times something: unused.asm)
%if J_WHY_PARAM + WHY_PARAM_SIZE > J_SIZE
%error "J_SIZE"
%endif
%if T_SIZE != 128
%error "job_of assumes T_SIZE 128"
%endif
%define JS_FREE         0
%define JS_QUEUED       1
%define JS_RUN          2
%define JS_SEND         3
%define JF_STREAM       1
%define JF_USAGE        2
%define JF_GONE         4               ; the client left or stalled: cancelled, no answer
%define JF_OVER         8               ; its answer buffer filled, or it stalled: reset
%define JF_DEFER        16              ; a structured stream, or one with a receipt: its head waits for the first token
%define JF_LARGE        32              ; its log-probabilities don't fit: an error
%define LP_FRAME        8192            ; a LOGPROBS frame: at most 21 tokens of 255 bytes
%define DEF_QUEUE       24              ; with 4 running it leaves 4 of the 32 connections for health checks
%define SEND_STALL_NS   10000000000     ; a client may leave its send buffer full this long
