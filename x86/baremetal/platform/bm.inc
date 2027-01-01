; ============================================================================
; bm.inc -- shared definitions of the x86-64 bare-metal platform
; (x86/baremetal/, docs/BAREMETAL-X86.md). Structure offsets of the engine
; interface are those of aarch64/baremetal/platform/bm.inc.
;
; Calling convention: System V AMD64 (rdi, rsi, rdx, rcx, r8, r9; rax back;
; rbx, rbp, r12-r15 preserved; rsp 16-byte aligned at every call). Firmware
; calls (efi.asm) use the UEFI (Microsoft) convention.
; ============================================================================

bits 64
default rel

; What an image leaves out because it can't meet it (the build sets these from the image's row, as on
; ARM: aarch64/baremetal/platform/bm.inc). BM_CLOUD: 1 AWS, 2 Azure, 3 Google Cloud: only that cloud's
; network cards, metadata service and stop signal; 0: all of them. BM_VIRTIO=1: virtio-net too, for
; QEMU
%ifndef BM_CLOUD
%define BM_CLOUD 0
%endif
%ifndef BM_VIRTIO
%define BM_VIRTIO 0
%endif
%assign WITH_AWS   (BM_CLOUD == 0) || (BM_CLOUD == 1)
%assign WITH_AZURE (BM_CLOUD == 0) || (BM_CLOUD == 2)
%assign WITH_GCP   (BM_CLOUD == 0) || (BM_CLOUD == 3)

; An image that attests: the confidential VM image (attest.asm), or with NitroTPM on
; AWS (nitro.asm: BM_NITRO_CPU the CPU engine's image, BM_NITRO a GPU's). BM_COPY: the
; model is read whole into memory before the engine's load step, which gets it from there
%include "../../../shared/modules.inc"
; ATTESTATION=0: neither, and the model is read as the engine asks for it. (A confidential VM is worth nothing to a client that can't tell it.)
%if ATTESTATION == 0
%ifdef BM_CVM
%error "an image for a confidential VM has attestation: make ATTESTATION=1"
%elifdef BM_NITRO_CPU
%undef BM_NITRO_CPU
%elifdef BM_NITRO
%undef BM_NITRO
%define BM_PAGER
%endif
%endif
%ifdef BM_NITRO_CPU
%define BM_NITRO
%define BM_COPY
%elifdef BM_NITRO
%define BM_PAGER                        ; a model larger than the memory (pager.asm), a second file (ple.asm)
%endif
%ifdef BM_CVM
%define BM_ATTEST
%ifndef BM_PAGER                        ; (a GPU's image reads the model by its parts)
%define BM_COPY
%endif
%elifdef BM_NITRO
%define BM_ATTEST
%endif

; KPUTS "text": print a literal on the console (after ExitBootServices).
; Clobbers what kputs clobbers (caller-saved registers).
%macro  KPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    kputs
%endmacro

; What lives as long as one request, or one answer's piece, stands in a section of its own, whichever file it is in, and is cleared
; there in one place (api.asm):
;   request   the body that is being read, until it is a job or refused: api_read, at both ends
;   pass      the answer that is being written: job_enter and job_leave
; A connection's job has its own record (job.inc), which job_free clears.  OVER is the byte that all of them are filled with at
; their end; a test build has another one than 0, for whoever reads what is over.
%ifndef OVER
%define OVER 0
%endif

; Port I/O. In the confidential VM image each goes through tdx.asm, which asks
; the host for it in an Intel TDX guest and does the instruction elsewhere.
%ifdef BM_CVM
%ifndef IO_DEFINED                      ; (tdx.asm has them)
extern io_out8, io_out16, io_out32, io_in8, io_in16, io_in32
%endif
%macro  OUTB 0                          ; port dx, value al
    call    io_out8
%endmacro
%macro  OUTW 0                          ; ax
    call    io_out16
%endmacro
%macro  OUTD 0                          ; eax
    call    io_out32
%endmacro
%macro  INB 0
    call    io_in8
%endmacro
%macro  INW 0
    call    io_in16
%endmacro
%macro  IND 0
    call    io_in32
%endmacro
%else
%macro  OUTB 0
    out     dx, al
%endmacro
%macro  OUTW 0
    out     dx, ax
%endmacro
%macro  OUTD 0
    out     dx, eax
%endmacro
%macro  INB 0
    in      al, dx
%endmacro
%macro  INW 0
    in      ax, dx
%endmacro
%macro  IND 0
    in      eax, dx
%endmacro
%endif

%define VF_CTX_SIZE     224             ; verify.asm: what one file's check keeps

; --- exception frame (kernel.asm): pushed by the stubs and the CPU ---
%define FR_RAX          0
%define FR_RBX          8
%define FR_RCX          16
%define FR_RDX          24
%define FR_RSI          32
%define FR_RDI          40
%define FR_RBP          48
%define FR_R8           56
%define FR_R9           64
%define FR_R10          72
%define FR_R11          80
%define FR_R12          88
%define FR_R13          96
%define FR_R14          104
%define FR_R15          112
%define FR_VEC          120
%define FR_ERR          128
%define FR_RIP          136
%define FR_CS           144
%define FR_RFLAGS       152
%define FR_RSP          160
%define FR_SS           168
%define FR_SIZE         176

; --- per-CPU record (g_cpus, CPU_SIZE bytes each); GS base points at it ---
%define CPU_APIC_ID     0               ; local APIC id (x2APIC id: 32 bits)
%define CPU_STATE       8               ; CPU_OFF / CPU_RUN / CPU_PARKED / CPU_DEAD
%define CPU_KSTACK      16              ; top of the kernel stack
%define CPU_SEQ         24              ; bumped when a new function is placed in CPU_FN
%define CPU_INDEX       32
%define CPU_FN          40              ; function to run, and its argument
%define CPU_ARG         48
%define CPU_SELF        56              ; the record's own address ([gs:CPU_SELF])
%define CPU_ESTACK      64              ; top of the stack exceptions switch to (TSS IST1)
%define CPU_SIZE        128
%define CPU_OFF         0
%define CPU_RUN         1
%define CPU_PARKED      2
%define CPU_DEAD        3
%define MAX_CPUS        64
%define KSTACK_SIZE     65536
%define MAIN_STACK_SIZE 262144
%define ESTACK_SIZE     8192
; stack arena (mmu.asm): room per core for its kernel stack, its exception
; stack and one engine thread stack, each with a guard page; plus the main
; stack and the engine's own stack
%define STACK_ARENA_PER_CPU 0x60000
%define STACK_ARENA_FIXED 0x200000
%define TSS_SEL         0x28            ; GDT selector of core 0's TSS; core n: + 16 n

; --- configuration (LLM.CFG), g_cfg: pointers to NUL-terminated values or 0;
; the same keys and order as aarch64/baremetal/platform/cfg.s ---
%define CFG_MODE        0
%define CFG_MODEL       8
%define CFG_THREADS     16
%define CFG_CTX         24
%define CFG_PORT        32
%define CFG_TOKEN       40
%define CFG_NAME        48
%define CFG_PROMPT      56
%define CFG_ENGINE      64
%ifndef NET_WAIT_S
%define NET_WAIT_S      300             ; how long an image without a prompt asks for an address
%endif
%define CFG_ONEXIT      72
%define CFG_IP          80
%define CFG_GW          88
%define CFG_MAXTOK      96
%define CFG_TRACE       104
%define CFG_UART        112
%define CFG_POWER       120
%define CFG_STOP_MS     128
%define CFG_SLEEP       136
%define CFG_GVNIC       144
%define CFG_METADATA    152
%define CFG_MD_ADDR     160
%define CFG_CLOCK       168             ; x86: tsc clock source override (clock.asm)
%define CFG_X2APIC      176             ; x86: 1 = switch the local APIC to x2APIC mode
%define CFG_SLOTS       184             ; requests the engine runs at once (api.asm)
%define CFG_QUEUE       192             ; requests that may wait for a slot (api.asm)
%define CFG_UNPROT      200             ; allow_unprotected_memory=1: serve without memory protection
%define CFG_PEERS       208             ; tcp_peer_conns=N: the TCP per-peer cap (tcp.asm)
%define CFG_TCP_OFF     216             ; allow_unprotected_tcp=1: no TCP per-peer cap
%define CFG_VERIFY      224             ; verify=0: no model check (verify.asm)
%define CFG_MODEL_SHA   232             ; model_sha256=, model_crc=, engine_version=, engine_commit=:
%define CFG_MODEL_CRC   240             ; what a replay receipt says of the image (receipt.asm)
%define CFG_VERSION     248
%define CFG_COMMIT      256
%define CFG_PLE         264             ; the GPU images: ple_path=, a Qwen4 model's second file (ple.asm),
%define CFG_PLE_SHA     272             ; and ple_sha256=, ple_crc= for the receipts
%define CFG_PLE_CRC     280
%define CFG_WATCHDOG    288             ; watchdog=N: seconds without a step (watchdog.asm)
%define CFG_ATTEST_OPEN 296             ; attest_open=1: evidence without the token (http.asm)
%define CFG_PROMPT_CACHE 304            ; client|token|key|off: for whom a prompt is kept (cfg_keep, keep.asm)
%define KEEP_TOKEN      1               ; cfg_keep's: everybody with the token
%define KEEP_CLIENT     2               ; requests from one address that name the same user
%define KEEP_KEY        3               ; those of them that have a prompt_cache_key
%define KEEP_OFF        4               ; nobody (the greater, the stricter: keep_note)
%define KEEP_NAME       7               ; bytes of a word in keep_names, in this order
%define CFG_STEER       312             ; steer=, a file made from steering files (steer.asm), and
%define CFG_STEER_SHA   320             ; steer_sha256=, its fingerprint
%define CFG_STEERING    328             ; steering=1: the switch of both
%ifdef BM_SELFTEST
%define CFG_SELFTEST    336             ; test image only: selftest.asm
%define CFG_COUNT       43
%else
%define CFG_COUNT       42
%endif
%define CFG_BUF_SIZE    4096

; --- the address space below 128 TiB: four parts, each with one use (tests/security/rules/two_uses.py) ---
%define VA_ROOM         (1 << 45)       ; the first, at 0: the identity map. An address that is to be found again
                                        ; in the second or third has to be below this
%define SHARED_VA       (1 * VA_ROOM)   ; a confidential VM: memory the host may see, at this + its address (tdx.asm)
%define MMIO_VA         (2 * VA_ROOM)   ; a TDX guest: device registers, at this + their address (tdx.asm);
                                        ; on Azure the memory shared with the host, at this or below (cvm.asm)
%define PG_BASE         (3 * VA_ROOM)   ; a model that is not all in memory (pager.asm), one PML4 entry:
%define PG_PML4         (PG_BASE >> 39)
%define PG_ROOM         (1 << 39)

; --- boot milestones (boot.asm): milliseconds since entry ---
%define BOOT_MODEL      0
%define BOOT_EBS        1
%define BOOT_PLATFORM   2
%define BOOT_ENGINE     3
%define BOOT_NIC        4
%define BOOT_DHCP       5
%define BOOT_LISTEN     6
%define BOOT_FIRST_REQ  7
%define BOOT_FIRST_TOKEN 8
%define BOOT_FIRST_DONE 9
%define BOOT_COUNT      10
%define MEM_PT          0
%define MEM_ENGINE0     1
%define MEM_ENGINE1     2
%define MEM_COUNT       3
; the load step (efi.asm), g_load
%define LOAD_FILE       0
%define LOAD_READ       8
%define LOAD_TICKS      16              ; TSC ticks inside the firmware's read calls
%define LOAD_MEM        24
%define LOAD_FAILED     32              ; 1: engine_load returned an error; 2: the model check failed; 3: LLM.CFG is unclear
%define LOAD_FAILED_CHECK 2
%define LOAD_FAILED_CFG 3
%define LOAD_PEAK       40              ; the most LOAD_MEM was during the load step
%define LOAD_WANT       48              ; the last allocation there was no room for, or 0
%define LOAD_SIZE       56
%define PARTS_MAX       255             ; files a model may be stored in (parts.asm)

; --- engine interface (docs/BAREMETAL.md, "Engine interface") ---
%define ENV_PAYLOAD     0
%define ENV_PAYLOAD_LEN 8
%define ENV_NAME        16
%define ENV_THREADS     24
%define ENV_CTX         32
%define ENV_OPTIONS     40
%define ENV_FILE_SIZE   48
%define ENV_READ        56
%define ENV_ALLOC       64
%define ENV_FREE        72
%define ENV_ERRMSG      80
%define ENV_SLOTS       88              ; slots= (requests at once), 0 = engine default
%define ENV_PLE         96              ; a second file in memory (ple.asm), or 0, and its bytes
%define ENV_PLE_LEN     104
%define ENV_SIZE        112
%define LOAD_ALLOC_ZERO 2               ; ENV_ALLOC's flags: filled with zeros
%define LOAD_DONE       0
%define LOAD_WHOLE      1
%define EI_NAME         0
%define EI_CTX          8
%define EI_MAX_TOKENS   16
%define EI_THREADS      24
%define EI_SLOTS        32              ; requests engine_start can run at once (1..16)
%define EI_VOCAB        40              ; vocabulary size (0: an engine without one, e.g. echo)
%define EI_EOS          48              ; <|endoftext|>, the token embeddings pool (READY's EOS2)
%define EI_VEC_SLOT     56              ; 1: SCORE and POINT run in a slot beside the others
%define EI_EXACT        64              ; -> the KV cache's number format ("f32") when the engine runs in
                                        ; exact mode and reports a prompt's ids (receipts); else 0
; the chat templates that the images' code asks about, of EI_TMPL and CR_KIND: server/archtmpl.go's tpl numbers
%define KIND_LLAMA31    1
%define KIND_LLAMA30    2
%define KIND_R1         3
%define KIND_R1THINK    4
%define KIND_CHATML     6
%define KIND_MISTRAL    7
%define KIND_SMOLLM     8
%define KIND_GPTOSS     13
%define KIND_QWEN4      18
%define KIND_MUSE       21
%define KIND_INKLING    22
%define KIND_DEEPSEEK   26
%define EI_TMPL         72              ; the chat template: 0 Qwen3's (a reranker's prompt needs it), else another
%define EI_THINK        80              ; what a think switch can do: 1 on, 2 off, 4 on without it (chat.inc CTH_*); 8: levels of effort, which
                                        ; the image does not offer, 16: and it always reasons
%define EI_SIZE         88
%define GR_NMSG         0
%define GR_MSGS         8
%define GR_MAX_TOKENS   16
%define GR_TEMP         24
%define GR_TOP_P        28
%define GR_SEED         32
%define GR_FLAGS        40
%define GR_EMIT         48
%define GR_POLL         56
%define GR_CTX          64
%define GR_STOP         72
%define GR_NPROMPT      80
%define GR_NGEN         88
%define GR_PREFILL_NS   96
%define GR_DECODE_NS    104
%define GR_ERRMSG       112
%define GR_DONE         120             ; out, engine_start: u32 1 once the request has ended
%define GR_STATUS       124             ; out, engine_start: u32 GEN_* (or -1: the engine is gone)
%define GR_GKIND        128             ; u32 structured output: 0 none, 1 any JSON object, 2 a JSON Schema, 3 a program for tools
%define GR_SCHEMA_LEN   132             ; u32 its length
%define GR_SCHEMA       136             ; the schema text (kind 2), the packed program (kind 3)
%define GR_KIND         144             ; u32 0: GENERATE of the messages; else the frame type
                                        ; (GK_SCORE, GK_POINT) built by GR_BUILD
%define GR_STEER        148             ; u32 the steering file (steer.asm), from 1, 0: none; its strength: GR_STRENGTH
%define GR_BUILD        152             ; build(ctx, dst, end) -> rax = end of the payload, 0: too long
%define GR_RESULT       160             ; result(ctx, type, payload, len): SCORED, HIDDEN, PROMPT, NOTES, and LOGPROBS and
                                        ; CALL in front of the token that they are about
%define GR_WSTOP        168             ; out: u32 the stop of the engine's DONE frame
%define GR_DAY          172             ; u32 the date the prompt carries (gpt-oss, Muse Glimmer), days since 1970; in: 0: today, out: 0: none
%define GR_OWNER        176             ; 32 bytes whose prompt it is (GRF_OWNER): the engine may keep its start for the
                                        ; same owner's next one, and for nobody else's (gpu/bm/engine.asm)
%define GR_CACHED       208             ; out: u32 the prompt's tokens that were kept from the owner's last one; an image's API
                                        ; begins with -1: the engine says nothing of that
%define GR_LP           212             ; u32 log-probabilities: 0 none, 1 + the alternatives for each token
%define GR_NBIAS        216             ; u32 logit_bias: entries at GR_BIAS, {u32 token id, float32}
%define GR_STRENGTH     220             ; float32
%define GR_BIAS         224
%define GR_SIZE         232             ; (a multiple of 8)
%if GR_OWNER + 32 > GR_CACHED || GR_BIAS + 8 > GR_SIZE ; (a name defined twice: NASM takes the last one without a word)
%error "GR_OWNER, GR_SIZE"
%endif
%define GK_SCORE        3
%define GK_POINT        4
%define VK_DECIDE       3               ; J_VKIND of a job of decide.asm (1, 2: vec.asm's)
%define WT_SCORED       0x85
%define WT_LOGPROBS     0x86            ; ln p of the token that follows, and of the likeliest (the worker protocol)
%define WT_HIDDEN       0x87
%define WT_PROMPT       0x89
%define WT_CALL         0x8A
%define WT_NOTES        0x8B
%define WS_SCORED       6               ; DONE stops of SCORE and POINT
%define WS_POINTED      7
%define GRF_THINK       1
%define GRF_PROMPT      2               ; GR_RESULT gets the prompt's ids first (PROMPT frames)
%define GRF_OWNER       4               ; GR_OWNER is set
%define GRF_KEYED       8               ; and is a prompt_cache_key's (shared/keep_rules.inc WF_KEYED)
%define MSG_ROLE        0
%define MSG_TEXT        8
%define MSG_LEN         16
%define MSG_SIZE        24
%define JOB_MESSAGES    256             ; a job has room for the table of so many; that of more goes into the body (msgs_keep)
; What a request may have follows the context (shared/limits.inc): up to 65,536 tokens the numbers here, and above that
; g_more bytes more in a body, and in proportion in an answer, its text and what is made of them (http.asm sets it once).
; A request's JSON values cost far more than its text: there is room for VALUES_MOST of them, less g_less where the context is
; so short that 8 for each of its tokens are fewer, VALUES_LEAST at least.
; Every file that asks has both as common symbols: 0 where nobody sets them, as in the tests' drivers.
%define VALUES_MOST     131072
%define VALUES_LEAST    32768
%macro HAS_MORE 0
common g_more 8:8
common g_less 8:8
%endmacro
%macro LM_NOTE 1+
%endmacro
%macro LM_NUM 2
%define %1 %2
%endmacro
%include "limits.inc"
%define ROLE_SYSTEM     0
%define ROLE_USER       1
%define ROLE_ASSISTANT  2
; what the rules for tools read of a request (rulevm.asm): JSON as it came, {address, bytes} each, 0 bytes: not there
%define TL_RAW          0
%define TL_TOOLS        0
%define TL_CHOOSE       16              ; tool_choice
%define TL_FUNCTIONS    32              ; functions, function_call: the older ones, which are refused
%define TL_FCALL        48
%define TL_GIVEN        64              ; messages
%define TL_VALUES       5
%define TL_PARALLEL     80              ; parallel_tool_calls, 1 without it
%define TL_THINK        88              ; and of the model: whether it thinks,
%define TL_FAMILY       96              ; its template's kind (READY; 0: Qwen3 and those after it),
%define TL_CLASS        104             ; which of these (READY's word 18),
%define TL_IDS          112             ; -> its template's ids,
%define TL_EFFORT       120             ; -> the level of effort, a zero byte after it, or 0,
%define TL_DATE         128             ; -> YYYY-MM-DD
%define TL_WORK         136             ; and where its answer is worked on (tools.asm TW_*)
%define TL_SIZE         144
%define GS_STOP         1
%define GS_LENGTH       2
%define GS_CANCELLED    3
%define GS_CALLS        4               ; (the API's own) a natural end behind a call: "tool_calls"
%define GEN_OK          0
%define GEN_BAD_REQUEST 1
%define GEN_TOO_LONG    2
%define GEN_BAD_SCHEMA  4               ; the schema of GR_GKIND 2 is refused (GR_ERRMSG says why)
%define GEN_NOT_FINITE  5               ; an infinity or a NaN in the model's output (docs/EXACT.md)
%define GEN_LARGE       7               ; (the API's own) the answer doesn't fit its buffer
%define GEN_FAILED      6               ; the answer could not go on: no usable token, or on a GPU no kernel for a graph, or a time-out
%define LOST_GPU        1               ; engine_lost: the GPU has work whose end nobody saw
%define LOST_ENDED      2               ; the engine's program has ended
%define LOST_WRONG      3               ; the GPU computes wrongly (gpu/bm/prove.inc)
%define START_AGAIN     3               ; engine_start: not now, call again after engine_step
%define MAX_SLOTS       16
%define BM_DEF_SLOTS    4               ; slots= absent (DEF_SLOTS of the engines)
%define OUT_SIZE        4194304         ; the largest answer: the body buffer (http.asm) and a job's (api.asm)
%define CONTENT_SIZE    524288          ; and its text: an eighth
; SIZE_OF reg, X_SIZE, g_more's share as a shift to the left (or right, if negative)
%macro SIZE_OF 3
    mov     %1, [rel g_more]
%if %3 > 0
    shl     %1, %3
%elif %3 < 0
    shr     %1, -(%3)
%endif
    add     %1, %2
%endmacro
%define NOTES_SIZE      4096            ; the header line of tools.asm's notes, with its zero byte
%define RF_CHAT         0               ; whose fields unused_scan goes by (shared/request_fields.inc)
%define RF_DECIDE       1
%define RF_EMBED        2
%define RF_RERANK       3
%define HEAD_SIZE       (NOTES_SIZE + 1024) ; a reply's head: that line, and what http_reply writes around it

; --- replay receipts (receipt.asm): a chat job's part ---
%define SHA_SIZE        104             ; sha256.asm's state
%define RC_ON           0               ; 0: no receipt asked for
%define RC_NPROMPT      8               ; tokens hashed
%define RC_NOUT         16
%define RC_INPUT        24              ; sha256 of the request body
%define RC_PROMPT       56              ; hash states: the prompt's and the output's ids
%define RC_OUTPUT       (RC_PROMPT + SHA_SIZE)
%define RC_TEXT         (RC_OUTPUT + SHA_SIZE) ; and the answer's text
%define RC_SIZE         (RC_TEXT + SHA_SIZE)
%define VF_ON           3               ; g_vf_state: checking; after vf_end: verified (verify.asm)
%define VF_FAILED       4

; --- local APIC (smp.asm) ---
%define LAPIC_ID        0x20
%define LAPIC_SVR       0xF0
%define LAPIC_ESR       0x280
%define LAPIC_ICR_LO    0x300
%define LAPIC_ICR_HI    0x310
%define MSR_APIC_BASE   0x1B
%define MSR_X2APIC_ID   0x802
%define MSR_X2APIC_SVR  0x80F
%define MSR_X2APIC_ESR  0x828
%define MSR_X2APIC_ICR  0x830
%define MSR_GS_BASE     0xC0000101
%define MSR_EFER        0xC0000080

; --- network card driver record (nic.asm), as aarch64/.../bm.inc ---
%define NICD_PROBE      0
%define NICD_TX         8
%define NICD_RX         16
%define NICD_MAC        24
%define NICD_NAME       32
%define NICD_RETRY      40              ; or 0
%define NICD_JSON       48              ; or 0
%define NICD_SIZE       56
; counters of the network stack (g_net_stat, nic.asm), 8 bytes each; the
; ARM numbering and meaning
%define NS_SEND_REFUSED 0
%define NS_IP_SUM       1
%define NS_TCP_SUM      2
%define NS_TCP_ACCEPT   3
%define NS_TCP_FULL     4
%define NS_TCP_NOCONN   5
%define NS_TCP_SYN      6
%define NS_TCP_SYN_AGAIN 7
%define NS_TCP_SYNACK_AGAIN 8
%define NS_TCP_RESENT   9
%define NS_TCP_GIVEN_UP 10
%define NS_TCP_RST_IN   11
%define NS_TCP_RST_STRAY 12
%define NS_TCP_REUSED   13
%define NS_TCP_SYN_OPEN 14
%define NS_TCP_EVICTED  15
%define NS_POLL_GAP_MS  16
%define NS_POLL_GAPS    17
%define NS_RX_BURST     18
%define NS_TCP_COOKIE_SENT 19
%define NS_TCP_COOKIE_OK 20
%define NS_TCP_COOKIE_WAIT 21
%define NS_TCP_PEER_FULL 22             ; SYNs (and cookie ACKs) dropped: the peer holds its share (the TCP per-peer cap)
%define NS_TLS_MEMORY   23              ; the TLS code gave a connection up (shared/tls/src/image.rs): no memory,
%define NS_TLS_RANDOM   24              ; no random number,
%define NS_TLS_OTHER    25              ; anything else
%define NS_COUNT        26
; why the server resets a connection (g_tcp_why, tcp.asm), as on ARM
%define WHY_SERVER      0               ; a stop, or an answer that nobody read
%define WHY_TIMEOUT     1
%define WHY_FULL        2               ; its record went to another client
%define WHY_UNKNOWN     3               ; no such connection
%define WHY_NUMBER      4               ; an ACK in the handshake for what we didn't send
%define WHY_TLS         5               ; the TLS code gave up in its handshake: 5 to 7 as NS_TLS_*, 8 to 10 after it
%define WHY_UNREAD      11              ; it left its answer in the send buffer for longer than it may
%define WHY_NO_END      12              ; its request did not come to its end
; NSTAT n: count one
%macro  NSTAT 1
    inc     qword [rel g_net_stat + 8 * %1]
%endmacro
%define NIC_MTU_BUF     2048            ; buffer size for one frame

; --- TCP connection record (tcp.asm); T_APP.. belongs to the application ---
%define T_STATE         0               ; TS_* (32 bits)
%define T_FLAGS         4               ; TF_* (32 bits)
%define T_PEER_IP       8
%define T_PEER_PORT     12              ; network byte order
%define T_LOCAL_PORT    14
%define T_MAC           16              ; peer's (or the router's) Ethernet address
%define T_SND_UNA       24              ; oldest unacknowledged sequence number
%define T_SENT          28              ; bytes of T_TX already sent
%define T_RCV_NXT       32
%define T_SND_WND       36
%define T_MSS           40
%define T_BACKOFF       44
%define T_RTO_AT        48              ; retransmission deadline (ns), 0 = none
%define T_SEEN_AT       56              ; last segment from the peer (ns)
%define T_RX            64              ; received bytes, T_RX_LEN of them
%define T_RX_LEN        72
%define T_TX            80              ; bytes from T_SND_UNA on, T_TX_LEN of them
%define T_TX_LEN        88
%define T_APP           96              ; 16 bytes for the application
%define T_STALL_NS      112             ; time tcp_send_all has waited for this peer's window
%define T_CLOSED_AT     120             ; when the application closed it (ns), 0 = not yet
%define T_SIZE          128
%define TS_FREE         0
%define TS_SYN_RCVD     1
%define TS_OPEN         2
%define TF_FIN_RCVD     1               ; peer closed its side
%define TF_FIN_QUEUED   2               ; close after the queued data
%define TF_FIN_SENT     4
%define TF_ACK_NOW      8
%define TF_DEAD         16              ; reset or timed out
%define TF_APP_DONE     32              ; application let go of it
%define TF_FIN_ACKED    64
%define TCP_MAX_CONN    32              ; as on ARM: 36 MiB of buffers
%ifndef TCP_PEER_MAX                    ; the TCP per-peer cap's default size, as on
%define TCP_PEER_MAX    16              ; ARM (nasm -DTCP_PEER_MAX=N)
%endif
%define TCP_KEEP        4               ; the last records: only for a peer that holds none
%define TCP_RX_SIZE     1114112         ; one request: a 1 MiB GENERATE frame's text and the JSON around it
%define STEP_COUNTS_NS  100000000       ; what a step of the engine may cost a client of its time (http.asm timed_step)
; CLIENT_NS: rax = the clock by which a client is given up. It stands still while the engine runs a step longer than
; STEP_COUNTS_NS: nobody looks at the network then, and a client that takes what there is after each step has done nothing
; wrong. Clobbers as plat_clock_ns
%macro CLIENT_NS 0
    call    plat_clock_ns
    sub     rax, [rel g_steps_ns]
%endmacro
%define TCP_TX_SIZE     65536
%ifdef BM_TLS                           ; what TCP received is encrypted, and the request a copy
%define TCP_RAW_SIZE    131072          ; (shared/tls): room for a window and a record
%else
%define TCP_RAW_SIZE    TCP_RX_SIZE
%endif
; what an image measures through the firmware: LLM.CFG, the manifest, the model; and last of all,
; in every image that has it, the key of its HTTPS
%ifdef BM_TLS
%define ATT_TLS         1
%define TLS_INFO        91              ; the public key as a SubjectPublicKeyInfo
%else
%define ATT_TLS         0
%endif
%define ATT_EVENTS      3 + ATT_TLS
%define TPM_NO_INDEX    0x18B           ; tpm_nv_size: TPM_RC_HANDLE for the first handle
; ---- of a file that reads a request's JSON (%define REQ_MACROS before this one): r12 = cursor, r13 = end ----
%ifdef REQ_MACROS
; if the key (r14, length r15) is %1, go to %2
%macro  KEY 2
    [section .rodata]
%%k:    db      %1
%%e:
    __SECT__
    cmp     r15, %%e - %%k
    jne     %%no
    mov     rdi, r14
    lea     rsi, [rel %%k]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jnz     %2
%%no:
%endmacro

; answer 400 (or %4) with code / param / message and go to .fail
%macro  FAIL 3-4 400
    [section .rodata]
%%c:    db      %1, 0
%%p:    db      %2, 0
%%m:    db      %3, 0
    __SECT__
    mov     edi, %4
    lea     rdx, [rel %%c]
    lea     rcx, [rel %%p]
    lea     r8, [rel %%m]
    jmp     .fail
%endmacro

; append the literal %1 to the message being built
%macro  MS 1
    [section .rodata]
%%t:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%t]
    call    m_s
%endmacro

%macro  WS 0
    call    js_ws
%endmacro

; next byte must be %1
%macro  EXPECT 1
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, %1
    jne     .bad_json
%endmacro

; push / pop of every callee-saved register (6 pushes: rsp stays aligned
; as at the call)
%macro  SAVE 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%endmacro
%macro  RESTORE 0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
%endmacro
%endif
