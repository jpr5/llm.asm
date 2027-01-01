; ============================================================================
; gguf.asm -- GGUF files (container version 3) for the x86-64 engine.
;
; A file that starts with "GGUF" goes to gguf_load (transformer.asm
; model_load), which builds the .asmbin of the same model in memory, byte for
; byte the file `scripts/gguf_to_asmbin.py --widen` writes, and model_init
; carries on with that image as if it were a mapped .asmbin file. Everything
; after this point (checks, pointers, kernels) is the .asmbin path.
;
; The file comes through three functions of whoever starts the load -- read a
; byte range, allocate, free (LD_OPS_* in constants.inc, the interface of
; aarch64/loader.s) -- and is never in memory as a whole: its metadata and
; tensor table are held until the image is made; a tensor's rows come through
; a window of GG_WIN bytes (ours, or the platform's: ld_view) and are written in
; the image as they come, vectors straight to their place. Each tensor is read
; once. Nothing here makes a system call: the no-OS image runs this before it
; leaves the firmware (engine_load, x86/baremetal/engine/asmllm.asm).
;
;   ld_*, gg_src  the file and the window
;   gg_parse    header (another version than 3 is "not a model file"),
;               metadata key / value table, tensor table: the keys, checks,
;               known chat templates and messages of aarch64/gguf.s
;   gg_header   the .asmbin header of the model; dimensions model_check
;               refuses (or a file for the other build) give an image of the
;               header alone, which model_init then refuses with its own line
;   gg_walk     the layout of scripts/gguf_to_asmbin.py, twice: once to check
;               every tensor (type, shape, place in the file) and size the
;               image, once to write it: the tokenizer tables built from
;               tokenizer.ggml.tokens / token_type / merges, the matrices in
;               the engine's row layouts, the norm vectors
;
; A Qwen3 file with output.weight (an untied LM head, Qwen3-8B and larger),
; default build only: the .asmbin of an untied model, output.weight as Q8_0
; rows after the final norm (gg_walk_lm), its offset at header offset 112 and
; the tied flag clear; with Q4_K groups, version 4 (the mask at 120).
;
; A Llama 3.x (llama) or Qwen2 / Qwen2.5 (qwen2) file, default build only:
; the Qwen3 image of the model (no QK-norm vectors: zeros in their places),
; then past its end what the .asmbin format has no place for: q / k / v
; biases, rope_freqs.weight, output.weight (an untied LM head), the
; whole-token hash of llama-bpe; the chat template's special tokens found by
; text (gg_tpl_compile). gg_publish hands their addresses to arch.asm. The
; keys, checks and lines of aarch64/gguf.s.
;
; Matrix types: Q8_0 and Q4_K are moved (no arithmetic); Q6_K, Q3_K, Q5_K,
; Q2_K, Q4_1, Q5_1, IQ4_NL, IQ4_XS, IQ3_S and the smaller IQ types, MXFP4, NVFP4, Q1_0, Q2_0, F32, F16 and BF16 become Q8_0 by the rules of aarch64/gguf.s. A
; projection group (q|k|v, o, gate|up, down) that is Q4_K in some layers
; only (a Q4_K_M file's attn_v and ffn_down) gets the Q8_0 slot in every
; layer: Q4_K rows from its start in the layers where all the group's
; tensors are Q4_K, the file's Q6_K rows where all are Q6_K, Q8_0 in the
; others (their Q4_K tensors through float32 as Q5_K does), and a word at
; the end of each layer says which
; (HDR_FLAG_Q4_PL; the ARM64 engine keeps every tensor's type per layer); in a Qwen3.5 file every matrix
; is Q8_0 (the x86 Qwen3.5 build has no Q4 kernels). Integer steps and single
; correctly rounded float operations only, no FMA, software fp16: the bytes
; of the Python reference on any x86-64 CPU.
;
; Every length and offset read from the file is checked against the file
; size before it is used. A failure anywhere unwinds to gguf_load (gg_fail)
; with one "error: ...\n" line; memory taken so far is given back.
;
; -DGG_TOK_ONLY: the tokenizer's part of the image alone (gg_e_tok, llama-bpe's
; whole-token hash, the SentencePiece tables, the compiled chat template), for
; a front end whose weights are elsewhere: no tensor is checked or converted.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "cr_names.inc"

%if ARCH_GG
extern arch_tpls
extern g_arch_flags
extern g_arch_bias
extern g_arch_ropeff
%if LR_ON
extern g_lr_long, g_lr_orig
%endif
extern g_arch_lm
extern g_tok_whole
extern g_tok_tpl
extern g_tpl_seq
extern g_spm
extern g_tok_num3
extern g_tok_gpt2
extern g_tok_gpt4o
extern g_bpe_bos
extern g_arch_rot
extern g_arch_af
extern g_arch_ys
extern g_arch_yoctx
extern g_arch_emb
extern g_arch_attsc
extern g_arch_logit
extern g_gm_on
extern g_mu_on
extern g_gm_lmq4
extern g_ik_lt
extern g_ik_h
extern g_ik_en
extern g_ik_oq
extern g_ik_lm
extern g_ik_ready
extern g_gm_lt
extern g_gm_hdg
extern g_gm_kvg
extern g_gm_win
extern g_gm_softcap
extern g_gm_thetag
extern g_gm_ropeff
extern g_gm_emb
extern g_gm_embq4
extern g_gm_ready
extern g_gm_s
extern g_gm_kva
extern g_gm_ne
extern g_gm_nk
extern g_gm_nf
extern g_gm_ple
extern g_gm_plemb
extern g_gm_plprj
extern g_gm_plnrm
extern g_go_lt
extern g_go_win
extern g_go_yarn
extern g_go_lm
extern g_go_ready
extern g_go_e
extern g_go_k
global g_gh_on
global g_gh_lt
global g_nme_e
global g_nme_k
global g_nme_f
global g_nme_norm
global g_nme_scale
global g_gh_nssm
global g_gh_ready
global g_gh_h
global g_gh_p
global g_gh_n
global g_gh_g
global g_gh_inner
global g_gh_c
global g_gh_gsize
global g_gh_eps
%endif

global gguf_load
global g_any_weights, gg_numbers, ab_rows
global ld_view
global g_gg_q6
global g_gg_mxg
%if MTP_ON
global g_gg_mtp, g_gg_mtpw
%endif
global g_gg_cr
global g_gg_embt
global g_gg_lmt
global g_gg_embq6
global g_gg_lmq6
global g_gg_q6grp
global g_gg_q4any
global g_gg_q6r
global g_gg_qkvmix
global g_gg_mixa
global g_gg_mixr
global g_gg_ctab
global g_gg_cdelta
global g_gg_fill
%if SPLIT
global g_gg_part
%endif
global g_gg_fill2m
global g_gg_work
global g_gg_kvn
global g_gg_hd
global g_gg_kv1
global g_gg_row
global g_gg_st
global g_gg_sb
global g_gg_lay
global g_gg_coff
%ifdef QWEN35
extern q35_lt
extern q35_moe_e                        ; transformer.asm (moe.inc): the experts' shape,
extern q35_moe_k                        ; their weight types per layer, the tiled value-head
extern q35_moe_f                        ; order
extern q35_moe_wt
extern q35_moe_nosh
extern q35_tiled
extern pt_nomarks                       ; pretok.asm: a qwen3next file takes Qwen3's expression
extern g_q4_on                          ; transformer.asm (qwen4.inc): a Qwen4 model
extern g_q4_tpl                         ; and 1: with Qwen4's own chat template
global g_q4k                            ; qwen4exp: its keys and tensors (qwen4.inc)
global q4_lt
global g_q4g
global g_q4rec
global g_q4cr
%endif

%define GG_META         0x800000        ; bytes read for the metadata at first (gg_need asks for more)
%define GG_WIN          0x1000000       ; the window tensors are read through (gg_src)
%define GG_HASH_BITS    21              ; token text -> id (working memory)
%define GG_MAX_MERGES   ((MODEL_HT_MASK + 1) / 8 * 7) ; Llama 3: 280,147 merges, 53%; gpt-oss: 446,189, 85%
%define GG_TOK_NORMAL   1
%define GG_TOK_UNUSED   5
%define GG_TOK_BYTE     6
%include "model_gate.asm"

; ----------------------------------------------------------------------------
; shared/model_rules.inc, read once per pass (MR_PASS): the numbers here, the
; texts and tables in .rodata. An entry another build knows has no number, no
; text and no place in the tables.
; ----------------------------------------------------------------------------
%ifdef QWEN35
%define MR_BUILD        2
%else
%define MR_BUILD        1
%endif
%define MR_NUM          0               ; GT_*, K_*, KEY_*, the limits
%define MR_TEXT         1               ; the names
%define MR_KEYTAB       2               ; gg_keys, gg_suffixes: {address, length}
%define MR_KINDTAB      3
%define MR_FMT          4               ; gg_fmt: {type, bytes of a block, weights in it}
%define MR_TYPENAMES    5
%define MR_TPL_qwen3    6               ; the hashes of a template set
%define MR_TPL_qwen35   7
%define MR_TPL_qwen4    8
%define MR_TPL_qwen35k  14
%define MR_TPL_qwen35e  15
%define MR_TPL_qwen3n   16
%define MR_TPL_qwen3c   17
%define TPL_Q3N         24              ; Qwen3's chat template without thoughts (2507; arch.asm arch_tpls)
%define MR_OWNTAB       18              ; gg_ds_own: how ds_rules.inc's keys are read
%define MR_JOINS        19              ; gg_joins: a tensor that is two matrices (JR_*)
%define JR_INNER        0
%define JR_HALF         1
%define JR_HC           2
%define MR_FAMTEXT      12              ; the names of the families, and gg_families (FAM_*)
%define MR_FAMTAB       13
%define MR_GROUPS       9               ; the matrices of the programs: a kind's group (gg_group_of),
%define MR_Q6BYTES      10              ; a group's Q6_K rows (gg_q6r, gg_e_q6reg)
%define MR_Q6ROWS       11
; (the programs, MR_PROG: 100 and up, numbered in the first pass)
%macro MR_NOTE 0+
%endmacro
%macro MR_TYPE 5
%if MR_PASS == MR_NUM
%assign GT_%1 %2
%assign MR_TN_%1 %3                     ; weights and bytes of a block, by its name and by its number
%assign MR_TB_%1 %4
%assign MR_NN_%2 %3
%assign MR_NB_%2 %4
%elif MR_PASS == MR_FMT && %5
    db %2, %4
    dw %3
%elif MR_PASS == MR_TYPENAMES
    db %2, %str(%1), 0
%endif
%endmacro
%macro MR_KT 3
%endmacro
%macro MR_RANGE 4
%endmacro
%macro MR_SIZE 4                        ; (the gate's: model_gate.asm)
%endmacro
%macro MR_GATE 3
%endmacro
%macro MR_LIMIT 2
%if MR_PASS == MR_NUM
%assign %1 %2
%endif
%endmacro
%macro MR_KIND 3
%if (%3) & MR_BUILD
%if MR_PASS == MR_NUM
%assign K_%1 mr_kinds
%assign mr_kinds mr_kinds + 1
%elif MR_PASS == MR_TEXT
mr_x_%1: db %2
mr_x_%1_e:
%elif MR_PASS == MR_KINDTAB
    dq mr_x_%1, mr_x_%1_e - mr_x_%1
%endif
%endif
%endmacro
%macro MR_JOIN 4
%if MR_PASS == MR_JOINS
    dd K_%1, K_%2, K_%3, JR_%4
%endif
%endmacro
%macro MR_KEY 3
%if (%3) & MR_BUILD
%if MR_PASS == MR_NUM
%assign KEY_%1 mr_keys
%assign mr_keys mr_keys + 1
%elif MR_PASS == MR_TEXT
mr_k_%1: db %2
mr_k_%1_e:
%elif MR_PASS == MR_KEYTAB
    dq mr_k_%1, mr_k_%1_e - mr_k_%1
%endif
%endif
%endmacro
; a key of ds_rules.inc: its number, its name, where its value goes (DSK_*, in u64 of g_dsk), and
; the row of gg_ds_own that says how it is read and checked
%define DST_INT         0
%define DST_LONG        1
%define DST_REAL        2
%define DST_FLAG        3
%define DST_MAP         4
%define DSO_KIND        0
%define DSO_N           4
%define DSO_LOW         8
%define DSO_HIGH        16
%define DSO_MASK        24
%define DSO_SLOT        28
%define DSO_SIZE        32
%macro MR_OWN 8
%if (%3) & MR_BUILD
%if MR_PASS == MR_NUM
%assign DSK_%1 mr_own
%ifidn %4, MAP
%assign mr_own mr_own + 2
%else
%assign mr_own mr_own + 1 + (%8)
%endif
%elif MR_PASS == MR_OWNTAB
    dd DST_%4, %8
    dq %5, %6
    dd (%7) - 1, DSK_%1
%endif
    MR_KEY DS_%1, %2, %3
%endif
%endmacro
%macro MR_WIDTH 1
%if MR_PASS == MR_NUM
%assign DSK_%1 mr_own
%assign mr_own mr_own + 1
%endif
%endmacro
%macro MR_NINE 9
%if MR_PASS == MR_NUM
%assign mr_i 0
%rep 9
%assign mr_i mr_i + 1
%xdefine mr_nine_%[mr_i] %1
%rotate 1
%endrep
%endif
%endmacro
%macro MR_KEYS9 3
%if (%3) & MR_BUILD
%if MR_PASS == MR_NUM
%assign KEY_%1 mr_keys - 1
%assign mr_keys mr_keys + 9
%else
%assign mr_i 0
%rep 9
%assign mr_i mr_i + 1
%if MR_PASS == MR_TEXT
mr_k_%1_%[mr_i]: db %2, mr_nine_%[mr_i]
mr_k_%1_%[mr_i]_e:
%elif MR_PASS == MR_KEYTAB
    dq mr_k_%1_%[mr_i], mr_k_%1_%[mr_i]_e - mr_k_%1_%[mr_i]
%endif
%endrep
%endif
%endif
%endmacro
%macro MR_SET 2+
%if MR_PASS == MR_NUM
%assign %1 %2
%endif
%endmacro
; gg_families: a name, its length, GA_* (0: not in this build of the engine), the
; variant's word and its value, 1 for a mixture of experts, the required keys
%define FAM_NAME        0
%define FAM_LEN         8
%define FAM_GA          16
%define FAM_VAR         24
%define FAM_VAL         32
%define FAM_MOE         40
%define FAM_NEED        48
%define FAM_SIZE        56
%macro MR_FAMILY 6
%if MR_PASS == MR_NUM
%assign GA_%1 %2
%elif (%6) & MR_BUILD
%if MR_PASS == MR_FAMTEXT
mr_f_%1: db %3
mr_f_%1_e:
%elif MR_PASS == MR_FAMTAB
%assign mr_ga %2
%if ARCH_GG
%if GM_ON == 0 && (mr_ga == GA_GEMMA4 || mr_ga == GA_GPTOSS || mr_ga == GA_INKLING)
%assign mr_ga 0
%elif GH_ON == 0 && mr_ga == GA_GRANITEH
%assign mr_ga 0
%endif
%endif
    dq      mr_f_%1, mr_f_%1_e - mr_f_%1, mr_ga
%ifidn %4, NEXT
    dq      gg_next, 1, 1
%elifidn %4, Q3M
    dq      gg_q3m, 1, 1
%elifidn %4, Q4X
    dq      gg_q4x, 1, 1
%elifidn %4, MOE
    dq      0, 0, 1
%elifidn %4, NEMO1
    dq      gg_nemo, 1, 0
%elifidn %4, NEMO2
    dq      gg_nemo, 2, 0
%elifidn %4, MUSE
    dq      gg_muse, 1, 0
%elifidn %4, DS
    dq      gg_ds, 1, 0
%else
    dq      0, 0, 0
%endif
    dq      %5
%endif
%endif
%endmacro
%macro MR_TPL 3
%if MR_PASS == MR_TPL_%1 && ((%3) & MR_BUILD)
    dq %2
%endif
%endmacro
; The programs: MR_PASS = MR_P_name writes the code of the rows after MR_PROG
; name, in gg_walk's frame (rbx = gg_hdr, r12d = the layer's first record, r14d =
; dim, r15d = hidden). A matrix pass (MR_GROUPS ...) reads the rows of them all.
%assign mr_on 0
%macro MR_PROG 1
%if MR_PASS == MR_NUM
%assign MR_P_%1 100 + mr_progs
%assign mr_progs mr_progs + 1
%endif
%assign mr_on (MR_PASS == MR_P_%1)
%endmacro
%macro PAD64 0
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
%endmacro
; the rax bytes that gg_wpos has just passed are written by pass 2: pass 1 counts
; the memory they take (gg_fills). Keeps every register
%macro FILLS 0
    call    gg_fills
%endmacro
; Outside gg_walk's own layer (mr_lay LAY_STD) a layer's tensors have their places in a
; table: MR_AT and MRF_layout_tensor say where, MRB_layout_group which byte has the type.
%define LAY_STD         0
%define LAY_GM          1               ; gemma4: gg_gm_lt (GM_*)
%define LAY_GO          2               ; gpt-oss: gg_go_lt (GO_*)
%define LAY_GH          3               ; Mamba-2 layers, Nemotron-H experts: gg_gh_lt (GHL_*), r13 the entry
%define LAY_Q35         4               ; Qwen3.5: the layer's slots in gg_tab, r13 the entry
%define LAY_Q4          5               ; qwen4exp's own tensors: q4_lt (Q4L_*), r13 the entry
%define LAY_IK          6               ; Inkling 2: gg_ik_lt (IK_*), r13 the entry
%define LAY_DS          7               ; DeepSeek V4.1: gg_ds_lt (DSL_*), r13 the entry; the experts LAY_GO
%assign mr_lay LAY_STD
%macro MR_AT 2                          ; %1: a tensor or a group, %2 its slot (LAY_Q35, LAY_DS)
%if mr_lay == LAY_GM
    GM_AT   MRF_GM_%1
%elif mr_lay == LAY_GO
    GO_AT   MRF_GO_%1
%elif mr_lay == LAY_GH
    GH_AT   MRF_GH_%1
%elif mr_lay == LAY_Q35
    PAD64
    WPOS_TO [r13 + 8 + (%2)*8]
%elif mr_lay == LAY_Q4
    Q4PTR   Q4L_%1
%elif mr_lay == LAY_IK
    PAD64
    WPOS_TO [r13 + MRF_IK_%1]
%elif mr_lay == LAY_DS
    PAD64
    WPOS_TO [r13 + (%2)*8]
%endif
%endmacro
%define MRF_GM_ATTN_NORM GM_AN
%define MRF_GM_Q_NORM   GM_QN
%define MRF_GM_K_NORM   GM_KN
%define MRF_GM_FFN_NORM GM_FN
%define MRF_GM_POST_NORM GM_PA
%define MRF_GM_POST_FFW GM_PF
%define MRF_GM_OSCALE   GM_OS
%define MRF_GM_PRE2     GM_P2
%define MRF_GM_POST1    GM_P1
%define MRF_GM_POST2    GM_PO2
%define MRF_GM_GRSCALE  GM_RS
%define MRF_GM_DSCALE   GM_DS
%define MRF_GM_PNORM    GM_PN
%define MRF_GM_ROUTER   GM_RT
%define MRF_GM_QKV      GM_WQ
%define MRF_GM_O        GM_WO
%define MRF_GM_GU       GM_WG
%define MRF_GM_DOWN     GM_WD
%define MRF_GM_XGU      GM_EGU
%define MRF_GM_XDOWN    GM_EDN
%define MRF_GM_PG       GM_PG
%define MRF_GM_PP       GM_PP
%define MRB_GM_QKV      0
%define MRB_GM_O        1
%define MRB_GM_GU       2
%define MRB_GM_DOWN     3
%define MRB_GM_XGU      6
%define MRB_GM_XDOWN    7
%define MRB_GM_PG       6
%define MRB_GM_PP       6
%define MRF_GO_ATTN_NORM GO_AN
%define MRF_GO_POST_NORM GO_PN
%define MRF_GO_BQ       GO_BQ
%define MRF_GO_BK       GO_BK
%define MRF_GO_BV       GO_BV
%define MRF_GO_OBIAS    GO_BO
%define MRF_GO_SINKS    GO_SK
%define MRF_GO_RBIAS    GO_RB
%define MRF_GO_GBIAS    GO_BG
%define MRF_GO_UBIAS    GO_BU
%define MRF_GO_DBIAS    GO_BD
%define MRF_GO_ROUTER   GO_RT
%define MRF_GO_QKV      GO_WQ
%define MRF_GO_O        GO_WO
%define MRF_GO_XGU      GO_WGU
%define MRF_GO_XDOWN    GO_WD
%define MRB_GO_XGU      0
%define MRB_GO_XDOWN    1
%define MRF_GH_CONV     GHL_CONV
%define MRF_GH_CONV_B   GHL_CB
%define MRF_GH_SSM_A    GHL_A
%define MRF_GH_DT       GHL_DTB
%define MRF_GH_SSM_D    GHL_D
%define MRF_GH_SSM_NORM GHL_NORM
%define MRF_GH_SIN      GHL_WIN
%define MRF_GH_SOUT     GHL_WOUT
%define MRF_GH_ROUTER   GHL_ROUT
%define MRF_GH_PROBS_B  GHL_PB
%define MRF_GH_XUP      GHL_EUP
%define MRF_GH_XDOWN    GHL_EDN
%define MRF_GH_NXEN     GHL_NXEN
%define MRF_GH_NXHN     GHL_NXHN
%define MRF_GH_NXSN     GHL_NXSN
%define MRF_GH_NXP      GHL_NXP
%define MRB_GH_NXP      GHL_NXWT
%define MRB_GH_SIN      GHL_WT
%define MRB_GH_SOUT     GHL_WT + 1
%define MRB_GH_XUP      GHL_EWT
%define MRB_GH_XDOWN    GHL_EWT + 1
%define MRF_IK_ATTN_NORM IK_AN
%define MRF_IK_QIN      IK_AN
%define MRF_IK_KIN      IK_AK
%define MRF_IK_VIN      IK_AV
%define MRF_IK_KCP      IK_TK
%define MRF_IK_VCP      IK_TV
%define MRF_IK_FFN_NORM IK_FN
%define MRF_IK_FRQ      IK_FQ
%define MRF_IK_KCONV    IK_CK
%define MRF_IK_VCONV    IK_CV
%define MRF_IK_OCONV    IK_CO
%define MRF_IK_FCONV    IK_CF
%define MRF_IK_QCLIP    IK_QC
%define MRF_IK_RCLIP    IK_RC
%define MRF_IK_RELB     IK_TAB
%define MRF_IK_SINKP    IK_SP
%define MRF_IK_ROUTER   IK_RT
%define MRF_IK_PROBS_B  IK_PB
%define MRF_IK_ARQ      IK_AQ
%define MRF_IK_LMQ      IK_MQ
%define MRF_IK_IWM      IK_WM
%define MRF_IK_IWO      IK_WO
%define MRF_IK_IXGU     IK_GU
%define MRF_IK_IXDN     IK_DN
%define MRF_IK_GSCALE_X IK_GS
%define MRF_IK_DSCALE   IK_DS
%define MRF_IK_LQD      IK_CT + 0
%define MRF_IK_LQF      IK_CT + 8
%define MRF_IK_LQG      IK_CT + 16
%define MRF_IK_LKD      IK_CT + 24
%define MRF_IK_LKF      IK_CT + 32
%define MRF_IK_LKG      IK_CT + 40
%define MRF_IK_LVD      IK_CT + 48
%define MRF_IK_LVF      IK_CT + 56
%define MRF_IK_LVG      IK_CT + 64
%define MRF_IK_LFD      IK_CT + 72
%define MRF_IK_LFF      IK_CT + 80
%define MRF_IK_LFG      IK_CT + 88
%define MRB_IK_IXGU     IK_WT
%define MRB_IK_IXDN     IK_WT + 1
%define LT_ROUTER_SLOT  12
%define LT_SHG_SLOT     13
%define MRF_Q35_O       3
%define MRF_Q35_SOUT    3
%define MRF_Q35_GU      4
%define MRF_Q35_DOWN    5
%define MRF_Q35_XGU     14
%define MRF_Q35_XDOWN   15
%define MRF_Q35_NXP     8
%define Q4L_OHCN        0               ; g_q4g
%define Q4L_OHCD        8
%define Q4L_OHCU        16
%define Q4L_WT_OHCD     24
%define Q4L_WT_OHCU     25
%macro MR_W 2                           ; register, width
%if mr_lay == LAY_GM
    MR_W_GM %1, %2
%elifidn %2, DIM
    mov     %1, r14d
%elifidn %2, HIDDEN
    mov     %1, r15d
%elifidn %2, HEAD
    mov     %1, [rbx + GH_HEAD_DIM]
%elifidn %2, QDIM
    mov     %1, [rbx + GH_HEADS]
    imul    %1, [rbx + GH_HEAD_DIM]
%elifidn %2, KVDIM
    mov     %1, [rbx + GH_KV_HEADS]
    imul    %1, [rbx + GH_HEAD_DIM]
%elifidn %2, HEADS
    mov     %1, [rbx + GH_HEADS]
%elif mr_lay == LAY_GO
    MR_W_X  %1, %2, [rel gg_go], r15d
%elif mr_lay == LAY_IK
    MR_W_IK %1, %2
%elif mr_lay == LAY_DS
    MR_W_DS %1, %2
%elif mr_lay == LAY_GH
    MR_W_GH %1, %2
%elif mr_lay == LAY_Q35
    MR_W_Q35 %1, %2
%elif mr_lay == LAY_Q4
    MR_W_Q4 %1, %2
%else
%error MR_W: no width %2
%endif
%endmacro
%macro MR_W_GM 2                        ; gg_gm_layer's
%ifidn %2, DIM
    mov     %1, r14d
%elifidn %2, HIDDEN
    mov     %1, r15d
%elifidn %2, HEAD
    mov     %1, [rel gg_gm_hd]
%elifidn %2, QDIM
    mov     %1, [rbx + GH_HEADS]
    imul    %1, [rel gg_gm_hd]
%elifidn %2, KVDIM
    mov     %1, [rel gg_gm_kvd]
%elifidn %2, PLE
    mov     %1, [rel gg_gm + 9*8]
%else
    MR_W_X  %1, %2, [rel gg_gm + 11*8], [rel gg_gm + 13*8]
%endif
%endmacro
%macro MR_W_IK 2                        ; gg_ik_layer's
%ifidn %2, REL
    mov     %1, [rel gg_ik + 6*8]
%elifidn %2, RDIM
    mov     %1, [rel gg_ik + 6*8]
    imul    %1, [rbx + GH_HEADS]
%elifidn %2, EXT
    mov     %1, [r13 + IK_EXT]
%elifidn %2, RANK
    mov     %1, [rel gg_ik + 3*8]
%elifidn %2, DIM2
    lea     %1, [r14*2]
%elifidn %2, DYN
    mov     %1, [rbx + GH_KV_HEADS]
    shl     %1, 2
%elifidn %2, THREE
    mov     %1, 3
%elifidn %2, FOUR
    mov     %1, 4
%else
    MR_W_X  %1, %2, [rel gg_ik + 9*8], r15d
%endif
%endmacro
%macro MR_W_DS 2                        ; gg_ds_layer's: a number of the file, or gg_ds_shape's
%ifidn %2, THREE
    mov     %1, 3
%elifidn %2, E
    mov     %1, [rel gg_go]
%elifidn %2, F
    mov     %1, r15d
%else
    mov     %1, [rel g_dsk + 8*DSK_%2]
%endif
%endmacro
%macro MR_W_GH 2                        ; gg_gh_layer's, gg_nme_ext's
%ifidn %2, CH
    mov     %1, [rel g_gh_c]
%elifidn %2, SSMH
    mov     %1, [rel g_gh_h]
%elifidn %2, INNER
    mov     %1, [rel g_gh_inner]
%elifidn %2, GSIZE
    mov     %1, [rel g_gh_gsize]
%elifidn %2, GROUPS
    mov     %1, [rel g_gh_g]
%elifidn %2, SINROWS
    mov     %1, [rel g_gh_inner]
    add     %1, [rel g_gh_c]
    add     %1, [rel g_gh_h]
%elifidn %2, EHK
    lea     %1, [r14*2]
%else
    MR_W_X  %1, %2, [rel gg_ghexp], [rel gg_ghx + 8]
%endif
%endmacro
%macro MR_W_Q35 2                       ; gg_walk35's; clobbers eax
%ifidn %2, QG
    mov     %1, [rbx + GH_HEADS]
    imul    %1, [rbx + GH_HEAD_DIM]
    add     %1, %1
%elifidn %2, LINH
    mov     %1, [rbx + GH_LIN_VH]
%elifidn %2, LINH2
    mov     %1, [rbx + GH_LIN_VH]
    add     %1, %1
%elifidn %2, LINHD
    mov     %1, [rbx + GH_LIN_VD]
%elifidn %2, VAL
    mov     %1, [rbx + GH_LIN_VH]
    imul    %1, [rbx + GH_LIN_VD]
%elifidn %2, CH
    mov     %1, [rbx + GH_LIN_KH]
    imul    %1, [rbx + GH_LIN_KD]
    add     %1, %1
    mov     eax, [rbx + GH_LIN_VH]
    imul    eax, [rbx + GH_LIN_VD]
    add     %1, eax
%elifidn %2, EHK
    lea     %1, [r14*2]
%elifidn %2, CHVAL
    mov     %1, [rbx + GH_LIN_KH]
    imul    %1, [rbx + GH_LIN_KD]
    mov     eax, [rbx + GH_LIN_VH]
    imul    eax, [rbx + GH_LIN_VD]
    add     %1, eax
    add     %1, %1
%else
    MR_W_X  %1, %2, [rel q35_moe_e], [rel q35_moe_f]
%endif
%endmacro
%macro MR_W_Q4 2                        ; gg_walk_q4's frame
%ifidn %2, HCDIM
    mov     %1, [rsp]
%elifidn %2, HC
    mov     %1, [rsp + 16]
%elifidn %2, LR
    mov     %1, [rsp + 8]
%elifidn %2, IKL
    mov     %1, [rsp + 12]
%elifidn %2, IQR
    mov     %1, [rsp + 20]
%else
%error MR_W: no width %2
%endif
%endmacro
%macro MR_W_X 4                         ; register, width, where E is, where F is
%ifidn %2, ONE
    mov     %1, 1
%elifidn %2, E
    mov     %1, %3
%elifidn %2, F
    mov     %1, %4
%elifidn %2, EF
    mov     %1, %4
    imul    %1, %3
%elifidn %2, E2F
    mov     %1, %4
    add     %1, %1
    imul    %1, %3
%elifidn %2, EDIM
    mov     %1, r14d
    imul    %1, %3
%else
%error MR_W: no width %2
%endif
%endmacro
%macro MR_VEC 3
%if mr_on
    MR_AT   %1, %3
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    call    gg_e_vec
%endif
%endmacro
%macro MR_MAT 6-*
%if mr_on
    MR_MATCODE %{1:-1}
%elif MR_PASS == MR_GROUPS              ; a byte per kind from K_Q on
%assign mr_i (%0 - 4) / 2
%define mr_g GQ_%1
%rotate 4
%rep mr_i
%if K_%1 != mr_next
%error gg_group_of: the matrices are not in the order of their kinds
%endif
%assign mr_next mr_next + 1
    db      mr_g
%rotate 2
%endrep
%elif MR_PASS == MR_Q6BYTES             ; ecx = this group: rax = its rows * weights per row,
    cmp     ecx, GQ_%1                  ; r9d = its number
    jne     %%no
    MR_W    r8d, %2
    mov     r9d, GN_%1
    xor     eax, eax
%assign mr_i (%0 - 4) / 2
%rotate 4
%rep mr_i
    MR_W    edx, %2
    add     eax, edx
%rotate 2
%endrep
    imul    rax, r8
    jmp     .bytes
%%no:
%elif MR_PASS == MR_Q6ROWS              ; ecx = this group: a Q6_K copy of each of its tensors
    cmp     ecx, GQ_%1
    jne     %%no
    MR_Q6CODE %{1:-1}
    jmp     .skip
%%no:
%endif
%endmacro
%macro MR_Q6CODE 6-*
%define mr_wk %2
%assign mr_i (%0 - 4) / 2
%rotate 4
%rep mr_i
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    MR_W    edx, mr_wk
    call    .one
%rotate 2
%endrep
%endmacro
; a matrix of gg_walk: its copies, then each tensor in its place, from a 64-byte
; boundary. (NM_DRY: a nemotron_h layer's places without tensors)
; GG_OWN rows: the tensors written next are these rows of one product, in order (gg_own); 0: that's over
; (not in Qwen3.5's build, where W_proj is as many products as its weight types make: its dense matrices are
; loaded whole, its experts' stacks by gg_own's other rule)
%macro GG_OWN 1
%ifndef QWEN35
%if SPLIT
    mov     dword [rel gg_own_m], %1
    mov     dword [rel gg_own_r], 0
%endif
%endif
%endmacro
%macro MR_MATCODE 6-*
%define mr_g GQ_%1
%define mr_wk %2
%assign mr_same %4
%assign mr_ffn GQ_%1 & (GQ_GU | GQ_DOWN)
%if mr_ffn
    NM_DRY  1
%endif
    mov     ecx, mr_g
    call    gg_e_q6reg
%if GQ_%1 == GQ_QKV
    call    gg_e_qkvmix
%endif
%assign mr_i (%0 - 4) / 2
%assign mr_t 0
%rotate 4
%define mr_first K_%1
%if SPLIT
    GG_OWN  0
%rep mr_i
    MR_W    esi, %2
    add     [rel gg_own_m], esi
%rotate 2
%endrep
%rotate -2 * mr_i
%endif
%rep mr_i
    PAD64
%if mr_ffn && mr_t == 1
    NM_DRY  0
%endif
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    MR_W    edx, mr_wk
    mov     ecx, mr_g
    call    gg_e_lmat
%if mr_ffn && (mr_t == 1 || mr_i > 1)
    NM_DRY_END
%endif
%if mr_t == 1 && mr_same == 2           ; one weight type in the engine
    lea     edi, [r12 + mr_first]
    lea     esi, [r12 + K_%1]
    call    gg_same
%endif
%assign mr_t mr_t + 1
%rotate 2
%endrep
    GG_OWN  0
    PLFLUSH
    PAD64
%if mr_ffn && mr_i == 1
    NM_DRY_END
%endif
%endmacro
%macro MR_CONV 3
%if mr_on
    MR_AT   %1, %3
    lea     edi, [r12 + K_%1]
%if mr_lay == LAY_GH
    call    gg_gh_conv
%elif mr_lay == LAY_IK
    MR_W    esi, %2
    mov     edx, 4
    call    gg_e_trn
%else
    call    gg_e_conv
%endif
%endif
%endmacro
%macro MR_TRN 4
%if mr_on
    MR_AT   %1, %4
    lea     edi, [r12 + K_%1]
    MR_W    edx, %2
    MR_W    esi, %3
    call    gg_e_trn
%endif
%endmacro
%macro MR_TAB 4
%if mr_on
    MR_AT   %1, %4
    lea     edi, [r12 + K_%1]
    MR_W    edx, %2
    MR_W    esi, %3
    call    gg_e_tab
%endif
%endmacro
%macro MR_F16M 4
%if mr_on
    MR_AT   %1, %4
    lea     edi, [r12 + K_%1]
    MR_W    esi, %3
    call    gg_e_pconv
%endif
%endmacro
%macro MR_FVEC 3
%if mr_on
    MR_AT   %1, %3
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    call    gg_e_fvec
%endif
%endmacro
%macro MR_FMAT 4
%if mr_on
    MR_AT   %1, %4
    lea     edi, [r12 + K_%1]
    MR_W    edx, %2
    MR_W    esi, %3
    call    gg_e_fmat
%endif
%endmacro
%macro MR_RUN 3
%if mr_on
    lea     edi, [r12 + K_%1]
    MR_W    esi, %3
    MR_W    edx, %2
    call    gg_e_run
%endif
%endmacro
%macro MR_PARTS 3                       ; its check; the function that reads it says which rows go where
%if mr_on
    cmp     byte [rel gg_dry], 0
    je      %%written
    lea     edi, [r12 + K_%1]
    mov     esi, -1
    MR_W    edx, %2
    MR_W    ecx, %3
    call    gg_tensor
%%written:
%endif
%endmacro
%macro MR_F32M 4
%if mr_on
    MR_AT   %1, %4
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    MR_W    edx, %3
    call    gg_e_f32m
%endif
%endmacro
; one matrix from a 64-byte boundary, of one engine type (gg_rt), and the boundary after it
%macro MR_ROWS 5-*
%if mr_on
    PAD64
%ifidn %3, XQ4
%assign mr_x 1
%elifidn %3, XQ8
%assign mr_x 1
%elifidn %3, XQ5
%assign mr_x 1
%elifidn %3, MX
%assign mr_x 1
%elifidn %3, XNV
%assign mr_x 1
%elifidn %3, XNV8
%assign mr_x 1
%else
%assign mr_x 0
%endif
%if mr_x
    MR_W    eax, E
    mov     [rel gg_d2], rax
%endif
    MR_ROWTYPE %3, %{4:-1}
%if mr_x && (mr_lay == LAY_GM || (mr_lay == LAY_Q35 && XG_ON))
    cmp     dword [rel g_gg_mxg], 0     ; the experts' Q8_0, Q4_K rows in groups of 16
    je      %%nog
%if mr_lay == LAY_Q35
    MR_W    eax, DIM                    ; (moe.inc's room for a row of x: MOE_BDIM)
    cmp     eax, 4096
    ja      %%nog
%else
    MR_W    eax, DIM                    ; (an activation slot's room)
    cmp     eax, Q40S_MAX_K
    ja      %%nog
    MR_W    eax, F
    cmp     eax, Q40S_MAX_K
    ja      %%nog
%endif
    test    ecx, ecx
    mov     ecx, ET_Q4G
    mov     eax, ET_Q8G
    cmovz   ecx, eax
%%nog:
%endif
    mov     [rel gg_rt], ecx
%assign mr_cr 0
%if mr_lay == LAY_Q35
%ifidn %3, QK
%assign mr_cr 1                         ; (no 6-bit rows beside others here: they are compact rows)
%endif
%ifidn %3, Q4
%assign mr_cr 1
%ifidn %4, GATE_SH
%assign mr_cr 0                         ; (moe.inc's shared expert: Q8_0 or Q4_K rows)
%elifidn %4, DOWN_SH
%assign mr_cr 0
%endif
%endif
%endif
%if mr_cr
    MR_CR   %2, %{4:-1}
%endif
%if mr_lay == LAY_GH
%ifidn %1, SIN
    cmp     dword [rel g_gg_mxg], 0     ; a Mamba-2 layer's input matrix, Q5_0 in the file: in
    je      %%nos                       ; 5 bits, in groups of 16 rows (granite.inc gh_win)
    lea     edi, [r12 + K_%4]
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_Q5_0
    mov     ecx, [rel gg_rt]
    jne     %%nos0
    MR_W    eax, %5
    test    al, 15
    jnz     %%nos0
    mov     ecx, ET_Q5G
%%nos0:
    mov     [rel gg_rt], ecx
%%nos:
    mov     ecx, [rel gg_rt]
%endif
%endif
%if mr_lay == LAY_GM
    mov     rax, [rel gg_gm_cur]
    mov     [rax + GM_WT + MRB_GM_%1], cl
%elif mr_lay == LAY_GO && mr_x
    mov     rax, [rel gg_go_cur]
    mov     [rax + GO_WT + MRB_GO_%1], cl
%elif mr_lay == LAY_IK && mr_x
    mov     [r13 + MRB_IK_%1], cl
%elif mr_lay == LAY_GH
%ifidn %3, XQ5
    mov     [r13 + MRB_GH_%1], al       ; (gg_nme_et: 1 for Q5_0)
%else
    mov     [r13 + MRB_GH_%1], cl
%endif
%elif mr_lay == LAY_Q35
%if mr_x
    lea     rax, [rel q35_moe_wt]
    mov     [rax + rbp*2 + MRF_Q35_%1 - MRF_Q35_XGU], cl
%else
    mov     rax, [rel gg_lt_cur]
%ifidn %1, NXP
    mov     [rax + LT_NXWT], cl
%else
    mov     [rax + LT_WT + MRF_Q35_%1 - 2], cl
%endif
%endif
%elif mr_lay == LAY_Q4
    mov     [r13 + Q4L_WT_%1], cl
%endif
%if mr_lay == LAY_DS
    MR_AT   %1, DSL_%1
%else
    MR_AT   %1, MRF_Q35_%1
%endif
%define mr_wk %2
%ifidn %3, MX
%define mr_em gg_e_mx
%elif mr_lay == LAY_IK
%define mr_em gg_e_nvm
%else
%define mr_em gg_e_mat
%endif
%assign mr_i (%0 - 3) / 2
%assign mr_t 0
%rotate 3
%if SPLIT && (mr_lay == LAY_GO || mr_lay == LAY_DS || mr_lay == LAY_GM) && mr_x == 0
    GG_OWN  0
%rep mr_i
    MR_W    esi, %2
    add     [rel gg_own_m], esi
%rotate 2
%endrep
%rotate -2 * mr_i
%endif
%rep mr_i
%if mr_cr && mr_t == 1
    call    gg_up_at
%endif
    lea     edi, [r12 + K_%1]
    MR_W    esi, %2
    MR_W    edx, mr_wk
%if mr_cr && mr_t == 1
    mov     ecx, [rel gg_rt2]
%else
    mov     ecx, [rel gg_rt]
%endif
    mov     r8d, 1
    call    mr_em
%assign mr_t mr_t + 1
%rotate 2
%endrep
%if SPLIT && (mr_lay == LAY_GO || mr_lay == LAY_DS || mr_lay == LAY_GM) && mr_x == 0
    GG_OWN  0
%endif
    PAD64
%if mr_x
    mov     qword [rel gg_d2], 0
%endif
%endif
%endmacro
; Qwen3.5's matrices for --fast-native: compact rows (gguf_cr.inc), one tensor's or gate's and up's -> gg_rt, gg_rt2, ecx
%macro MR_CR 3-5
    cmp     dword [rel g_gg_cr], 0
    je      %%no
    lea     edi, [r12 + K_%2]
    MR_W    esi, %3
    MR_W    edx, %1
    call    gg_etcr
    mov     [rel gg_rt], ecx
%if %0 == 5
    lea     edi, [r12 + K_%4]
    MR_W    esi, %5
    MR_W    edx, %1
    call    gg_etcr
    mov     [rel gg_rt2], ecx
%endif
    jmp     %%set
%%no:
    mov     [rel gg_rt2], ecx
%%set:
    mov     ecx, [rel gg_rt]
%endmacro
%macro MR_ROWTYPE 3-*                   ; rule, tensors and their rows -> ecx
%ifidn %1, Q8
    xor     ecx, ecx
%elifidn %1, XQ8
    xor     ecx, ecx
%elifidn %1, MX
    mov     ecx, ET_MX
    cmp     dword [rel g_gg_mxg], 0     ; in groups of 16 rows for mxg_rows
    je      %%mx
    MR_W    eax, DIM
    cmp     eax, Q40S_MAX_K
    ja      %%mx
    MR_W    eax, F
    cmp     eax, Q40S_MAX_K
    ja      %%mx
    mov     ecx, ET_MXG
%%mx:
%elifidn %1, XNV
    lea     edi, [r12 + K_%2]
    call    gg_nv_et
%elifidn %1, XNV8
    lea     edi, [r12 + K_%2]
    call    gg_nv_et
    cmp     ecx, ET_NV
    je      %%nv
    xor     ecx, ecx
%%nv:
%elifidn %1, XQ5
    lea     edi, [r12 + K_%2]
    call    gg_nme_et
%else
    mov     r8d, ET_Q4K
%rep (%0 - 1) / 2
    lea     edi, [r12 + K_%2]
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    je      %%q4%2
    xor     r8d, r8d
%%q4%2:
%rotate 2
%endrep
    mov     ecx, r8d
%endif
%endmacro
; a fused tensor (gg_phi3's frame: [rsp] is free): checked whole, then its parts stand
; in the records of the tensors it is made of
%macro MR_FUSED 5-*
%if mr_on
    lea     edi, [r12 + K_%3]
    mov     esi, -1
    MR_W    edx, %2
    MR_FUSEDROWS %{4:-1}
    call    gg_tensor
    lea     edi, [r12 + K_%3]
    call    gg_rec
    mov     r13, rax
    mov     dword [rsp], 0              ; the part's first row
%assign mr_i (%0 - 3) / 2
%rotate 3
%rep mr_i
    lea     edi, [r12 + K_%1]           ; (its own record last: gg_part reads r13's first)
    mov     esi, [rsp]
    MR_W    edx, %2
    add     [rsp], edx
    call    gg_part
%rotate 2
%endrep
%endif
%endmacro
%macro MR_FUSEDROWS 2-*                 ; ecx = the rows of all parts
    xor     ecx, ecx
%rep %0 / 2
    MR_W    eax, %2
    add     ecx, eax
%rotate 2
%endrep
%endmacro
%macro MR_READ 1                        ; one pass
%define MR_PASS %1
%include "model_rules.inc"
%include "ds_rules.inc"
%endmacro
%assign mr_own 0
%assign mr_progs 0
%assign mr_kinds 0
%assign mr_keys 0
MR_READ MR_NUM
%ifdef GA_1                             ; (-DQWEN35=1 is in the place of that family's name in the table: GA_1)
%assign GA_QWEN35 GA_1
%endif

%include "row_rs.inc"
%define ET_Q8           0               ; engine row types
%define ET_Q4K          2
%define ET_Q6K          3               ; Q6_K rows as in the file (HDR_FLAG_Q4_PL layers)
%define ET_Q5           6               ; Q5_0 rows, bits rearranged (gg_q5p_row; nemotron_h_moe experts)
%define ET_Q8G          9               ; Q8_0, Q4_K rows in groups of 16 (matmul_q40.inc q8g_rows, matmul_q4g.inc; gemma4's experts)
%define ET_Q4G          10
%define ET_Q5G          11              ; Q5_0 rows in groups of 16 (gg_q5g_row; nemotron_h_moe experts)
%define ET_MXG          8               ; MXFP4 rows in groups of 16 (gg_e_mx; matmul_q40.inc mxg_rows)
%define ET_Q40          7               ; Q4_0 rows in groups of 16 (gg_q40g_row; nemotron_h_moe experts, both stacks Q4_0)

; tensor records (gg_tens): layer * TN_PER_LAYER + kind, then the embedding, the final norm
%define TN_OFF          0               ; where it is in the file
%define TN_TYPE         8
%define TN_D0           16
%define TN_D1           24
%define TN_SEEN         32              ; 1 + number of dimensions
%define TN_AT           40              ; offset of the data in the file (set by gg_tensor)
%define TN_SRS          48              ; bytes of a row in the file (set by gg_tensor)
%ifdef QWEN35
%define TN_D2           56              ; third dimension (qwen35moe's stacked experts), 0: none
%else
%define TN_D2           56              ; third dimension (gemma4 26B-A4B's stacked experts), 0: none
%endif
%define TN_BYTES        64              ; bytes of the data (set by gg_tensor)
%define TN_DUP          72              ; image offset of a second copy of its rows, 0: none (gg_e_dup),
%define TN_DUPT         80              ; and that copy's engine type
%define TN_SIZE         88
%ifdef QWEN35
%define GG_D2           1               ; stacked matrices (TN_D2): qwen35moe, gemma4 26B-A4B
%else
%define GG_D2           ARCH_GG
%endif
%define TN_EMB          (MODEL_MAX_LAYERS * TN_PER_LAYER)
%define TN_ONORM        (TN_EMB + 1)
%define TN_OUT          (TN_EMB + 2)    ; output.weight (qwen3, llama, qwen2: an untied LM head)
%define TN_ROPEF        (TN_EMB + 3)    ; rope_freqs.weight (Llama 3 frequency divisors)
%define TN_ROPES        (TN_EMB + 4)    ; rope_factors_short.weight (phi3 LongRoPE)
%define TN_PLE          (TN_EMB + 5)    ; gemma4 E2B / E4B: per_layer_token_embd.weight,
%define TN_PLEP         (TN_EMB + 6)    ; per_layer_model_proj.weight, per_layer_proj_norm.weight
%define TN_PLEN         (TN_EMB + 7)
%ifdef QWEN35
%define TN_OHCN         (TN_EMB + 8)    ; qwen4exp: output_hc_norm, output_hc_down, output_hc_up
%define TN_OHCD         (TN_EMB + 9)    ; (the hyper-connection mixer before the LM head)
%define TN_OHCU         (TN_EMB + 10)
%define TN_ROPEL        (TN_EMB + 11)   ; rope_factors_long.weight
%define TN_COUNT        (TN_EMB + 12)
%else
%define TN_IKEN         (TN_EMB + 8)    ; inkling2_loop: token_embd_norm.weight, output_res_query.weight
%define TN_IKOQ         (TN_EMB + 9)
%define TN_ROPEL        (TN_EMB + 10)   ; rope_factors_long.weight
%define TN_COUNT        (TN_EMB + 11)
%endif
%define TN_PER_LAYER    mr_kinds        ; (model_rules.inc MR_KIND)
%ifndef QWEN35                          ; the default build's names for some of them
%define K_GROUTER       K_ROUTER        ; gemma4 26B-A4B, gpt-oss, nemotron_h_moe: the router
%define K_GEXPS         K_GATE_EXPS
%define K_UEXPS         K_UP_EXPS
%define K_DN_EXPS       K_DOWN_EXPS
%define K_DEXPS         K_DOWN_EXPS
%define K_SSM_IN        K_SSMIN
%define K_UP_SHX        K_UP_SH         ; nemotron_h_moe: the shared expert
%define K_DN_SHX        K_DOWN_SH
%define GG_NGM          14              ; gemma4's own keys (KEY_GEMMAX, gg_gm), gpt-oss's (KEY_GOX, gg_go)
%define GG_NGO          10
%define KEY_GH          (KEY_GH9 + 1)   ; keys 1..9 under the granitehybrid prefix, then its scales, its
                                        ; ssm keys (as 16..20), expert_count, rope.scaling.finetuned
%endif
%define KEY_SEEN        64              ; keys from here on have no gg_have bit (none is required)
%define ET_MX           5               ; MXFP4 rows (matmul_mx.inc)
%define ET_NV           7               ; NVFP4 rows (matmul_nv.inc)
%define GG_NIK          28              ; inkling2_loop's own keys (KEY_IKX, gg_ik)

; header fields (the build's constants.inc defines some of them for one build only)
%define GH_MAGIC        0
%define GH_VERSION      4
%define GH_DIM          8
%define GH_HIDDEN       12
%define GH_LAYERS       16
%define GH_HEADS        20
%define GH_KV_HEADS     24
%define GH_HEAD_DIM     28
%define GH_VOCAB        32
%define GH_MAX_SEQ      36
%define GH_EPS          40
%define GH_THETA        44
%define GH_EOS_1        48
%define GH_EOS_2        52
%define GH_HT_MASK      56
%define GH_FLAGS        60
%define GH_OFF_TOK      64
%define GH_OFF_EMBED    72
%define GH_OFF_LAYERS   80
%define GH_STRIDE       88
%define GH_OFF_NORM     96
%define GH_SIZE         104
%define GH_MASK_V3      112             ; u32 projection mask of a Q4 version 3 file
%define GH_OFF_LM       112             ; u64 offset of an untied LM head (version 2 or 4)
%define GH_MASK_V4      120             ; u32 projection mask of a version 4 file
%define GH_TABLE        128             ; Qwen3.5 (version 3, layer table)
%define GH_TYPE_MASK    136
%define GH_LIN_KH       144
%define GH_LIN_VH       148
%define GH_LIN_KD       152
%define GH_LIN_VD       156
%define GH_CONV_K       160
%define GH_ROT          164
%define GH_FLAGS2       168
%define GH_TOKS         176             ; nine u32 template ids
%define GH_LIMIT        212
%define GG_PAGE         4096            ; what the guessing layer moves in the image, it moves by whole pages (gg_walk35)
%define GG_DESC         136             ; layer table entry: u32 type, u32 0, 16 x u64

%define GQ_QKV          1               ; projection groups (Q4C_* of the default build)
%define GQ_O            2
%define GQ_GU           4
%define GQ_DOWN         8
%define GQ_ALL          15
%define GN_QKV          0               ; their numbers (g_gg_q6r)
%define GN_O            1
%define GN_GU           2
%define GN_DOWN         3
%define GG_FLAGS2       3               ; output gate, norms hold 1 + w
%define LIN_DIM_V       128             ; Gated DeltaNet head dimension
%define LIN_CONV_V      4               ; and convolution taps
%macro FAIL 1
    lea     rax, [rel %1]
    jmp     gg_fail
%endmacro

; TABLE_RUNS slots, bytes of a slot, a free slot's u32: rdi = the first slot's u32; the file is
; refused when a search in the table could be slow (ht_runs). Clobbers rax, rcx, rdx, rdi, r8-r10.
%macro TABLE_RUNS 3
    mov     ecx, %1
    mov     edx, %2
    mov     r8d, %3
    call    ht_runs
    test    eax, eax
    jnz     .slow
%endmacro
; PROBED: one more slot looked at to place an entry (r11d counts them)
%macro PROBED 0
    inc     r11d
    cmp     r11d, HT_MAX_RUN
    ja      .slow
%endmacro

section .text

%include "ht_runs.inc"

; ----------------------------------------------------------------------------
; gguf_load(rdi = read, alloc, free (LD_OPS_*), rsi = the file's size)
;   -> rax = the .asmbin image (alloc's memory, rdx = its size), or
;      rax = 0 and rdx = an "error: ...\n" line, or rax = 0 and rdx = 0:
;      not GGUF version 3 (the caller's "bad header").
; The image is the caller's to free; everything else is given back.
; ----------------------------------------------------------------------------
gguf_load:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rax, [rdi + LD_OPS_READ]
    mov     [rel ld_op_read], rax
    mov     rax, [rdi + LD_OPS_ALLOC]
    mov     [rel ld_op_alloc], rax
    mov     rax, [rdi + LD_OPS_FREE]
    mov     [rel ld_op_free], rax
    mov     [rel ld_size], rsi
    mov     [rel gg_sp], rsp
    xor     eax, eax
    mov     [rel gg_base], rax
    mov     [rel gg_mlen], rax
    mov     ebx, GG_META
.meta:                                  ; rbx = bytes of the file's start to hold (gg_need
    mov     qword [rel gg_what_in], 0   ; comes back here for more of them; gg_what's walk, too: with these the file is
    lea     rdi, [rel gg_zero_start]    ; refused as before, and gg_what goes on)
    mov     ecx, (gg_zero_end - gg_zero_start) / 8
    xor     eax, eax
    rep     stosq
%if GH_ON
    mov     qword [rel g_nme_e], 0      ; no experts (nemoe.inc) until the file has them
%endif
%ifdef QWEN35
    mov     dword [rel q35_moe_e], 0    ; a dense FFN and Hugging Face's head order
    mov     dword [rel q35_tiled], 0    ; until the file says otherwise
    mov     qword [rel pt_nomarks], 0   ; (and Qwen3.5's pre-tokenizer)
    mov     qword [rel g_q4_on], 0      ; no Qwen4 model until the file is one (gg_walk_q4)
    mov     qword [rel g_q4_tpl], 0
%endif
    mov     rax, [rel ld_size]
    cmp     rbx, rax
    cmova   rbx, rax
    mov     rdi, rbx
    xor     esi, esi
    call    gg_alloc
    mov     rbp, rax
    mov     r14, [rel gg_base]          ; what is there already
    mov     r15, [rel gg_mlen]
    mov     rdi, rbp
    mov     rsi, r14
    mov     rcx, r15
    rep     movsb
    mov     [rel gg_base], rbp
    mov     [rel gg_mlen], rbx
    mov     rdi, r14
    mov     rsi, r15
    call    ld_free
    mov     rdi, r15
    mov     rsi, rbx
    sub     rsi, r15
    lea     rdx, [rbp + r15]
    call    gg_read
    mov     [rel gg_pos], rbp
    lea     rax, [rbp + rbx]
    mov     [rel gg_end], rax

    lea     rdi, [rel gg_gate_need]     ; all of the header, whoever uses it, before anything of it is used
    xor     esi, esi
    mov     rdx, [rel ld_size]
    xor     ecx, ecx
    lea     r8, [rel g_gate_rec]
    mov     r9d, GATE_MAX_TENSORS
    call    model_gate
    test    eax, eax
    jz      .looked
    mov     edi, eax
    call    model_gate_line
    jmp     gg_fail
.looked:
    call    gg_parse
    test    eax, eax
    jnz     .not_v3
    call    gg_header
    test    eax, eax
    jnz     .hdr_only
%ifndef GG_TOK_ONLY
%if ARCH_GG
    call    gg_phi3
%endif
    call    gg_prescan
    call    gg_copy_layout
%endif
    call    gg_count_tok

    xor     eax, eax
    mov     [rel g_gg_fill], rax
    mov     [rel gg_fill_to], rax
    mov     [rel g_gg_fill2m], rax
    mov     [rel gg_fill2m_to], rax
    mov     byte [rel gg_dry], 1        ; pass 1: check every tensor, lay the image out
    call    gg_walk
%ifndef GG_TOK_ONLY
%endif
    mov     rdi, [rel gg_wpos]
    add     rdi, 63                     ; --fast-native's copies after the rest
    and     rdi, -64                    ; (gg_copy_layout)
    mov     [rel gg_cbase], rdi
    mov     rax, rdi
    sub     rax, [rel gg_hdr + GH_OFF_LAYERS]
    mov     [rel g_gg_cdelta], rax
%ifndef GG_TOK_ONLY
    push    rdi
    sub     rsp, 8
    call    gg_copy_fills
    call    gg_beside
    add     rsp, 8
    pop     rdi
%endif
    add     rdi, [rel gg_csize]
    mov     [rel gg_imgsz], rdi
    mov     esi, LD_ALLOC_HUGE | LD_ALLOC_ZERO
    call    gg_alloc
    mov     [rel gg_img], rax
%ifndef GG_TOK_ONLY
    cmp     qword [rel ld_view], 0      ; the window: ours, or the platform shows the file
    jne     .win
    mov     edi, GG_WIN
    xor     esi, esi
    call    gg_alloc
    mov     [rel gg_win], rax
.win:
%endif
    mov     rdi, [rel gg_hdr + GH_VOCAB]
    mov     edi, edi
    shl     rdi, 3                      ; a pointer per token
    add     rdi, 4 << GG_HASH_BITS
    mov     [rel gg_tmpsz], rdi
    mov     esi, LD_ALLOC_ZERO
    call    gg_alloc
    mov     [rel gg_tmp], rax
    mov     [rel gg_hash], rax
    add     rax, 4 << GG_HASH_BITS
    mov     [rel gg_ptrs], rax
    mov     byte [rel gg_dry], 0        ; pass 2: write it
    call    gg_walk

%if GH_ON
    mov     eax, [rel gg_nm_mtp]        ; (nemotron_h_moe's guessing layer lies in the image as one more; the model has the trunk's)
    sub     [rel gg_hdr + GH_LAYERS], eax
%endif
    mov     rdi, [rel gg_img]           ; header (128 or 256 bytes), then the Qwen3.5 layer table
    lea     rsi, [rel gg_hdr]
    mov     ecx, 128 / 8
    cmp     qword [rel gg_arch], GA_QWEN35
    jne     .hdr128
    mov     ecx, 256 / 8
.hdr128:
    rep     movsq
    cmp     qword [rel gg_arch], GA_QWEN35
    jne     .no_table
    mov     rdi, [rel gg_img]
    add     rdi, 256
    lea     rsi, [rel gg_tab]
    mov     ecx, [rel gg_hdr + GH_LAYERS]
%ifdef QWEN35
    add     ecx, [rel g_gg_mtp]
%endif
    imul    ecx, GG_DESC / 8
    rep     movsq
.no_table:
    call    gg_release
%if ARCH_GG
    call    gg_publish
%endif
    mov     rax, [rel gg_img]
    mov     rdx, [rel gg_imgsz]
    jmp     .ret

.hdr_only:                              ; the header alone: model_init refuses it with its line
    mov     edi, 4096
    mov     [rel gg_imgsz], rdi
    mov     esi, LD_ALLOC_ZERO
    call    gg_alloc
    mov     [rel gg_img], rax
    mov     rdi, rax
    lea     rsi, [rel gg_hdr]
    mov     ecx, 256 / 8
    rep     movsq
    call    gg_release
    mov     rax, [rel gg_img]
    mov     edx, 4096
    jmp     .ret
.not_v3:
    call    gg_release
    xor     eax, eax
    xor     edx, edx
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifndef GG_TOK_ONLY
; gg_beside: what a start takes beside the image, for the check before it is
; allocated: g_gg_work = the loader's working memory (given back after pass 2);
; then the KV cache comes: g_gg_kvn = its values a position (K and V of every
; layer that has one), g_gg_kv1 = 1: one cache whatever the slots, as the model
; runs one request at a time (transformer.asm one_at_a_time); g_gg_row = bytes
; that a prompt chunk's buffers have for each of its tokens (model_init, CTX_BB_X);
; g_gg_st = bytes that each request which runs at once has of its own: a running
; state and its conv history (kv_fits), and a row of scores; g_gg_sb = the first two
; alone, of which guess-ahead keeps copies (main.asm gr_batch_ok); g_gg_lay = what the
; guessing layer has beside its weights: keys and values of 256 tokens, and mtp.inc's rows
gg_beside:
    mov     eax, [rel gg_hdr + GH_VOCAB]
    lea     rax, [rax*8 + (4 << GG_HASH_BITS)]
    cmp     qword [rel ld_view], 0
    jne     .work
    add     rax, GG_WIN
.work:
    mov     [rel g_gg_work], rax
    mov     eax, [rel gg_hdr + GH_LAYERS]
    mov     edx, [rel gg_hdr + GH_KV_HEADS]
    xor     ecx, ecx
%ifdef QWEN35
    cmp     qword [rel gg_arch], GA_QWEN35
    je      .many
    cmp     qword [rel g_q4_on], 0      ; (Qwen4: one request at a time)
    setne   cl
    jmp     .one
.many:
    lea     r8, [rel gg_tab]            ; its full attention layers
    mov     r9d, eax
    xor     eax, eax
.q35:
    cmp     dword [r8], 0
    jne     .lin
    inc     eax
.lin:
    add     r8, GG_DESC
    dec     r9d
    jnz     .q35
.one:
%endif
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GEMMA4
    jne     .no_gm
    mov     rax, [rel gg_gm_s]
    mov     rdx, [rel gg_gm_kva]
.no_gm:
%endif
    imul    rax, rdx
    mov     edx, [rel gg_hdr + GH_HEAD_DIM]
    mov     [rel g_gg_hd], rdx
    imul    rax, rdx
    add     rax, rax
    mov     [rel g_gg_kvn], rax
    xor     eax, eax
    test    ecx, ecx
    setnz   al
    mov     [rel g_gg_kv1], rax
    mov     eax, [rel gg_hdr + GH_HEADS]
    add     eax, [rel gg_hdr + GH_KV_HEADS]
    imul    rax, rdx                    ; q_dim + kv_dim
    mov     ecx, [rel gg_hdr + GH_DIM]
    add     rax, rcx
    mov     ecx, [rel gg_hdr + GH_HIDDEN]
    add     rax, rcx
    lea     rax, [rax*2 + rdx]
    shl     rax, 2
    mov     [rel g_gg_row], rax
    xor     eax, eax
%ifdef QWEN35
    lea     r8, [rel gg_tab]            ; its layers that have one, H * 128 * 128 floats
    mov     r9d, [rel gg_hdr + GH_LAYERS]
.st_l:
    cmp     dword [r8], 0
    je      .st_n
    inc     eax
.st_n:
    add     r8, GG_DESC
    dec     r9d
    jnz     .st_l
    mov     ecx, [rel gg_hdr + GH_LIN_KH]
    imul    ecx, [rel gg_hdr + GH_LIN_KD]
    add     ecx, ecx
    mov     edx, [rel gg_hdr + GH_LIN_VH]
    mov     r8, rdx
    shl     r8, 16
    imul    edx, [rel gg_hdr + GH_LIN_VD]
    add     rcx, rdx                    ; and three rows of the conv history
    lea     rcx, [rcx + rcx*2]
    lea     rcx, [r8 + rcx*4]
    imul    rax, rcx
%elif GH_ON
    lea     r8, [rel gg_gh_lt]          ; its Mamba-2 layers, H * N * P floats (a file without any: zeros)
    mov     r9d, [rel gg_hdr + GH_LAYERS]
.st_l:
    cmp     byte [r8 + GHL_TYPE], LAYER_TYPE_MAMBA2
    jne     .st_n
    inc     eax
.st_n:
    add     r8, GHL_SZ
    dec     r9d
    jnz     .st_l
    mov     rcx, [rel g_gh_h]
    imul    rcx, [rel g_gh_p]
    imul    rcx, [rel g_gh_n]
    mov     rdx, [rel g_gh_c]
    lea     rdx, [rdx + rdx*2]          ; and three rows of the conv history
    add     rcx, rdx
    shl     rcx, 2
    imul    rax, rcx
%endif
%if MTP_ON
    mov     [rel g_gg_sb], rax
    xor     ecx, ecx
    cmp     dword [rel g_gg_mtp], 0
    je      .lay
    mov     ecx, [rel gg_hdr + GH_KV_HEADS]
    mov     edx, [rel gg_hdr + GH_HEAD_DIM]
    imul    rcx, rdx
    shl     rcx, 11
    mov     edx, [rel gg_hdr + GH_DIM]
    lea     rcx, [rcx + rdx*8 + MTP_FIRST * 4]
    imul    rdx, rdx, MTP_WAIT * 4
%ifdef QWEN35
    cmp     qword [rel gg_q4x], 0       ; (Qwen4: each output is so many streams)
    je      .one_out
    imul    rdx, [rel g_q4k + Q4K_HC*8]
.one_out:
%endif
    add     rcx, rdx
.lay:
    mov     [rel g_gg_lay], rcx
%endif
    mov     ecx, [rel gg_hdr + GH_VOCAB]
    lea     rax, [rax + rcx*4]
    mov     [rel g_gg_st], rax
    ret
%endif

; gg_fail(rax = message): from any depth back to gguf_load's frame, memory given back
gg_fail:
    mov     rsp, [rel gg_sp]
    cmp     qword [rel gg_what_in], 0   ; gg_what found the header's end too soon: the first line
    jne     .first
    mov     [rel gg_err], rax
    cmp     qword [rel gg_what_at], 0
    je      .say
    lea     rcx, [rel gg_e_mem]         ; (no memory, or no reading: it isn't the file)
    cmp     rax, rcx
    je      .say
    lea     rcx, [rel gg_e_read]
    cmp     rax, rcx
    je      .say
    call    gg_what                     ; what is really the matter (gguf_what.asm)
%ifdef GG_TOK_ONLY
    cmp     qword [rel gg_asked], 0
    je      .heard
    mov     [rel gg_asked], rax
.heard:
%endif
    test    rax, rax
    jz      .say
    mov     [rel gg_err], rax
    jmp     .say
.first:
    mov     qword [rel gg_what_in], 0
.say:
    call    gg_release
    mov     rdi, [rel gg_img]
    mov     rsi, [rel gg_imgsz]
    call    ld_free
    xor     eax, eax
    mov     rdx, [rel gg_err]
    jmp     gguf_load.ret

%include "gguf_what.asm"

; gg_release(): what gguf_load took besides the image
gg_release:
    mov     qword [rel gg_what_at], 0
    mov     rdi, [rel gg_tmp]
    mov     rsi, [rel gg_tmpsz]
    call    ld_free
    lea     rax, [rel ld_view]
    xor     edi, edi
    xor     esi, esi
    cmp     [rax], rdi
    je      .win
    call    ld_call                     ; the last bytes shown
    mov     qword [rel gg_win], 0
.win:
    mov     rdi, [rel gg_win]
    mov     esi, GG_WIN
    call    ld_free
    mov     rdi, [rel gg_base]
    mov     rsi, [rel gg_mlen]
    jmp     ld_free

; gg_alloc(rdi = bytes, esi = LD_ALLOC_* flags) -> rax = memory, or fails
gg_alloc:
    lea     rax, [rel ld_op_alloc]
    call    ld_call
    test    rax, rax
    jz      .mem
    ret
.mem:
    FAIL    gg_e_mem

; ld_free(rdi = block or 0, rsi = bytes)
ld_free:
    lea     rax, [rel ld_op_free]
    test    rdi, rdi
    jnz     ld_call
    ret

; ld_call(rax = address of an ld_op_*): that function, on an aligned stack
ld_call:
    push    rbp
    mov     rbp, rsp
    and     rsp, -16
    call    [rax]
    leave
    ret

; ----------------------------------------------------------------------------
; ld_read(rdi = offset, rsi = length, rdx = destination) -> rax = 0, or
; nonzero: outside the file, or the platform's read failed (aarch64/loader.s).
; gg_read: the same, or fails with a line.
; ----------------------------------------------------------------------------
ld_read:
    mov     rcx, [rel ld_size]
    cmp     rdi, rcx
    ja      .out
    sub     rcx, rdi
    cmp     rsi, rcx
    ja      .out
    lea     rax, [rel ld_op_read]
    test    rsi, rsi
    jnz     ld_call
    xor     eax, eax
    ret
.out:
    mov     rax, -1
    ret
gg_read:
    call    ld_read
    test    rax, rax
    jnz     .fail
    ret
.fail:
    FAIL    gg_e_read

; ----------------------------------------------------------------------------
; gg_src(rdi = tensor record's address, rsi = offset in its data, rdx = bytes,
; at most GG_WIN) -> rax = those bytes, until the next gg_src. What is not in
; the window is read into it, with as much of the tensor after it as fits; or
; the platform has the file at hand and shows that part of it (ld_view).
; gg_copy(rdi = tensor record's address, rsi = bytes): the first bytes of its
; data straight to the image's gg_wpos.
; Both look at what they have read (gg_look), so a file with a weight that is no finite number doesn't start:
; everything the engine takes from a tensor comes through here.
; Both keep rbx, rbp, r12-r15.
; ----------------------------------------------------------------------------
gg_src:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rdi + TN_AT]
    add     rbx, rsi                    ; offset in the file
    cmp     rdi, [rel gg_wof]           ; (another tensor's numbers there were looked at as that one's type)
    jne     .read
    mov     rax, rbx
    sub     rax, [rel gg_wat]
    jb      .read
    lea     rcx, [rax + rdx]
    cmp     rcx, [rel gg_wlen]
    ja      .read
.have:
    add     rax, [rel gg_win]
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.read:
    mov     r12, [rdi + TN_BYTES]
    sub     r12, rsi                    ; to the tensor's end
    mov     eax, GG_WIN
    cmp     r12, rax
    cmova   r12, rax
    mov     qword [rel gg_wlen], 0
    mov     [rsp], rdi
    mov     rdi, rbx
    mov     rsi, r12
    lea     rax, [rel ld_view]
    cmp     qword [rax], 0
    je      .fill
    call    ld_call
    test    rax, rax
    jz      gg_read.fail
    mov     [rel gg_win], rax
    jmp     .filled
.fill:
    mov     rdx, [rel gg_win]
    call    gg_read
.filled:
    mov     rdi, [rsp]
    mov     rsi, [rel gg_win]
    mov     rdx, r12
    call    gg_look
    mov     [rel gg_wat], rbx
    mov     [rel gg_wlen], r12
    mov     rax, [rsp]
    mov     [rel gg_wof], rax
    xor     eax, eax
    jmp     .have
gg_copy:
    push    rdi
    push    rsi
    sub     rsp, 8
    mov     rdi, [rdi + TN_AT]
    mov     rdx, [rel gg_img]
    add     rdx, [rel gg_wpos]
    call    gg_read
    mov     rsi, [rel gg_img]
    add     rsi, [rel gg_wpos]
    mov     rdx, [rsp + 8]
    mov     rdi, [rsp + 16]
    call    gg_look
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; gg_look(rdi = tensor record's address, rsi = bytes of its data from the start of a block on, rdx = how many): fails with a
; line that names the tensor where one of the numbers in them is an infinity or a NaN (finite_rules.inc), but with --any-weights, for tests. A block that isn't
; whole is left: whoever reads on does so from the start of a row. Clobbers rax, rcx, rdx, rsi, rdi, r8-r11, xmm0-xmm5.
; ----------------------------------------------------------------------------
%define AB_Q4K_HEAD 0xF0
; ab_rows(rdi = rows of an .asmbin matrix, rsi = how many, rdx = weights in one, ecx = 0 Q8_0 with fp32 scales, 1 Q8_0, 2 Q4_0,
; 3 Q4_K) -> eax = 1: a scale is an infinity or a NaN, 0. A row is its codes, then its scales (docs/MODELS.md)
ab_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    mov     r12, rdx                    ; bytes of codes, of scales
    mov     r13, rdx
    shr     r13, 4
    mov     r14d, 1                     ; what the scales are: F16
    cmp     ecx, 1
    je      .row
    ja      .q4
    shr     rdx, 3
    mov     r13, rdx
    xor     r14d, r14d                  ; F32
    jmp     .row
.q4:
    shr     r12, 1
    cmp     ecx, 3
    jne     .row
    mov     r14d, AB_Q4K_HEAD
.row:
    xor     eax, eax
    test    rbp, rbp
    jz      .r
    add     rbx, r12
    mov     eax, r14d
    mov     rsi, rbx
    mov     rdx, r13
    call    gg_numbers
    add     rbx, r13
    dec     rbp
    test    eax, eax
    jz      .row
.r: pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gg_look:
    mov     eax, [rdi + TN_TYPE]
    call    gg_numbers
    test    eax, eax
    jnz     .bad
    ret
.bad:
    ; "error: GGUF tensor NAME has a number that is not finite: the file is damaged"
    push    rdi
    call    gg_mb_start
    lea     rsi, [rel gg_m_tensor]
    call    gg_mb_cstr
    pop     rax
    lea     rcx, [rel gg_tens]
    sub     rax, rcx
    xor     edx, edx
    mov     ecx, TN_SIZE
    div     rcx
    mov     edi, eax
    call    gg_tname
    call    gg_mb_mem
    lea     rsi, [rel gg_m_finite]
    call    gg_mb_cstr
    call    gg_mb_end
    jmp     gg_fail

; gg_numbers(eax = a GGUF type, rsi = bytes of such a tensor from the start of a block on, rdx = how many) -> eax = 1: one of the
; numbers in them is an infinity or a NaN; 0: none, or --any-weights. A block that isn't whole is left. Leaf; clobbers rcx, rdx,
; rsi, r8-r11, xmm0, xmm1, xmm4, xmm5
gg_numbers:
    cmp     dword [rel g_any_weights], 0
    jne     .ret
    lea     rcx, [rel gg_fin]
.type:
    movzx   r8d, byte [rcx]
    cmp     r8d, 0xFF
    je      .plain
    cmp     r8d, eax
    je      .blocks
    add     rcx, 4
    jmp     .type
.blocks:
    movzx   r9d, byte [rcx + 1]         ; bytes of a block, where its numbers are
    movzx   r10d, byte [rcx + 2]
    movzx   r11d, byte [rcx + 3]
.b: sub     rdx, r9
    jb      .ret
    movzx   eax, word [rsi + r10]
    movzx   ecx, word [rsi + r11]
    not     eax
    not     ecx
    test    eax, 0x7C00                 ; an exponent of ones
    jz      .bad
    test    ecx, 0x7C00
    jz      .bad
    add     rsi, r9
    jmp     .b
.plain:
    mov     ecx, 0x7F800000
    cmp     eax, GT_F32
    je      .words
    mov     ecx, 0x7C007C00
    cmp     eax, GT_F16
    je      .halves
    mov     ecx, 0x7F807F80
    cmp     eax, GT_BF16
    je      .halves
    cmp     eax, GT_IQ1_M
    je      .m
    cmp     eax, GT_MXFP4
    jne     .ret
.mx:
    sub     rdx, 17
    jb      .ret
    cmp     byte [rsi], 0xFF
    je      .bad
    add     rsi, 17
    jmp     .mx
.m: sub     rdx, 56
    jb      .ret
    mov     eax, [rsi + 52]             ; (finite_rules.inc)
    not     eax
    test    eax, 0x7000C000
    jz      .bad
    add     rsi, 56
    jmp     .m
.words:
    movd    xmm5, ecx
    pshufd  xmm5, xmm5, 0
    pxor    xmm4, xmm4
.w: sub     rdx, 32
    jb      .w_end
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    pand    xmm0, xmm5
    pand    xmm1, xmm5
    pcmpeqd xmm0, xmm5
    pcmpeqd xmm1, xmm5
    por     xmm4, xmm0
    por     xmm4, xmm1
    add     rsi, 32
    jmp     .w
.w_end:
    add     rdx, 32
.w1:
    sub     rdx, 4
    jb      .any
    mov     eax, [rsi]
    and     eax, ecx
    cmp     eax, ecx
    je      .bad
    add     rsi, 4
    jmp     .w1
.halves:
    movd    xmm5, ecx
    pshufd  xmm5, xmm5, 0
    pxor    xmm4, xmm4
.h: sub     rdx, 32
    jb      .h_end
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    pand    xmm0, xmm5
    pand    xmm1, xmm5
    pcmpeqw xmm0, xmm5
    pcmpeqw xmm1, xmm5
    por     xmm4, xmm0
    por     xmm4, xmm1
    add     rsi, 32
    jmp     .h
.h_end:
    add     rdx, 32
.h1:
    sub     rdx, 2
    jb      .any
    movzx   eax, word [rsi]
    and     eax, ecx
    cmp     ax, cx
    je      .bad
    add     rsi, 2
    jmp     .h1
.any:
    pmovmskb eax, xmm4
    test    eax, eax
    jnz     .bad
.ret:
    xor     eax, eax
    ret
.bad:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; The cursor (gg_pos, an address in the metadata at gg_base). All fail with
; gg_e_meta when the file ends first.
;   gg_need(rdi = n) -> rax = address of the n bytes at the cursor. Bytes the
;   file has past those held: gguf_load starts again with more of them
;   gg_adv(rdi = n)  moves on;  gg_u32 / gg_u64 -> rax
;   gg_str -> rax = bytes, rdx = length (at most GG_MAX_STR)
; Clobber rax, rcx, rdx, rdi.
; ----------------------------------------------------------------------------
gg_need:
    mov     rax, [rel gg_pos]
    mov     rcx, [rel gg_end]
    sub     rcx, rax
    cmp     rdi, rcx
    ja      .more
    ret
.more:
    sub     rax, [rel gg_base]
    mov     rcx, [rel ld_size]
    sub     rcx, rax
    cmp     rdi, rcx
    ja      gg_fail_meta
    lea     rbx, [rax + rdi]
    mov     rax, [rel gg_mlen]
    add     rax, rax
    cmp     rbx, rax
    cmovb   rbx, rax
    mov     rsp, [rel gg_sp]
    jmp     gguf_load.meta
; the gate's need(rsi = place, edx = n) -> rax: of the bytes held; if it wants later ones gguf_load starts again with more
gg_gate_need:
    lea     rcx, [rsi + rdx]
    cmp     rcx, [rel gg_mlen]
    ja      .more
    mov     rax, [rel gg_base]
    add     rax, rsi
    ret
.more:
    mov     rbx, [rel gg_mlen]
    add     rbx, rbx
    cmp     rbx, rcx
    cmovb   rbx, rcx
    mov     rsp, [rel gg_sp]
    jmp     gguf_load.meta
gg_adv:
    call    gg_need
    add     [rel gg_pos], rdi
    ret
gg_u32:
    mov     edi, 4
    call    gg_adv
    mov     eax, [rax]
    ret
gg_u64:
    mov     edi, 8
    call    gg_adv
    mov     rax, [rax]
    ret
gg_str:
    call    gg_u64
    cmp     rax, GG_MAX_STR
    ja      gg_fail_meta
    mov     rdi, rax
    push    rdi
    call    gg_adv
    pop     rdx
    ret
gg_fail_meta:
    FAIL    gg_e_meta

; gg_skip_strings(rdi = count) -> rax = bytes of the strings
gg_skip_strings:
    push    rbx
    push    rbp
    push    r12
    mov     rbx, rdi
    xor     ebp, ebp
.lp:
    test    rbx, rbx
    jz      .done
    call    gg_str
    add     rbp, rdx
    dec     rbx
    jmp     .lp
.done:
    mov     rax, rbp
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_walk_tokens(rdi = count) -> rax = bytes of the strings; notes in gg_spec the
; first token with each text of gg_spec_texts (1 + its id)
gg_walk_tokens:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi                    ; count
    xor     ebp, ebp                    ; bytes
    xor     r12d, r12d                  ; id
.lp:
    cmp     r12, rbx
    jae     .done
    call    gg_str                      ; rax = text, rdx = length
    add     rbp, rdx
    lea     rcx, [rdx - 1]
    cmp     rcx, 12                     ; the texts are 1 to 13 bytes long
    ja      .next
    lea     r13, [rel gg_spec_texts]
    xor     r14d, r14d                  ; text index
.txt:
    movzx   ecx, byte [r13]
    cmp     rcx, rdx
    jne     .txt_next
    xor     ecx, ecx
.cmp:
    mov     r8b, [r13 + rcx + 1]
    cmp     r8b, [rax + rcx]
    jne     .txt_next
    inc     ecx
    cmp     rcx, rdx
    jb      .cmp
    lea     r15, [rel gg_spec]
    cmp     qword [r15 + r14*8], 0
    jne     .txt_next
    lea     rcx, [r12 + 1]
    mov     [r15 + r14*8], rcx
.txt_next:
    add     r13, 16
    inc     r14d
    cmp     r14d, 9
    jb      .txt
.next:
    inc     r12
    jmp     .lp
.done:
    mov     rax, rbp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_skip_value(edi = type): move the cursor over a value of that type
gg_skip_value:
    push    rbx
    cmp     edi, 8
    je      .str
    cmp     edi, 9
    je      .arr
    cmp     edi, 12
    ja      gg_fail_meta
    lea     rax, [rel gg_scalar_size]
    movzx   edi, byte [rax + rdi]
    call    gg_adv
    jmp     .done
.str:
    call    gg_str
    jmp     .done
.arr:
    call    gg_u32                      ; element type
    mov     ebx, eax
    call    gg_u64                      ; count
    cmp     ebx, 8
    je      .strings
    cmp     ebx, 9                      ; an array of arrays: not in any file we read
    je      gg_fail_meta
    cmp     ebx, 12
    ja      gg_fail_meta
    lea     rcx, [rel gg_scalar_size]
    movzx   ecx, byte [rcx + rbx]
    mul     rcx
    jc      gg_fail_meta
    mov     rdi, rax
    call    gg_adv
    jmp     .done
.strings:
    mov     rdi, rax
    call    gg_skip_strings
.done:
    pop     rbx
    ret

; gg_eq(rdi = a, rsi = length of a, rdx = b, rcx = length of b) -> eax = 1 if equal. Leaf.
gg_eq:
    cmp     rsi, rcx
    jne     .no
    xor     ecx, ecx
.lp:
    cmp     rcx, rsi
    jae     .yes
    mov     al, [rdi + rcx]
    cmp     al, [rdx + rcx]
    jne     .no
    inc     rcx
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; gg_fnv(rdi = bytes, rsi = length, rdx = hash so far) -> rax = FNV-1a (64 bit). Leaf.
gg_fnv:
    mov     rax, rdx
    mov     r8, 0x100000001b3
.lp:
    test    rsi, rsi
    jz      .done
    movzx   ecx, byte [rdi]
    xor     rax, rcx
    imul    rax, r8
    inc     rdi
    dec     rsi
    jmp     .lp
.done:
    ret

; Messages: gg_mb_cstr(rsi = NUL-terminated), gg_mb_mem(rsi, rdx = length)
; append to gg_msg (cut to the buffer); gg_mb_end -> rax = gg_msg with "\n".
gg_mb_cstr:
    mov     rdi, [rel gg_mbp]
    lea     rcx, [rel gg_msg + 250]
.lp:
    mov     al, [rsi]
    test    al, al
    jz      .done
    cmp     rdi, rcx
    jae     .done
    mov     [rdi], al
    inc     rdi
    inc     rsi
    jmp     .lp
.done:
    mov     [rel gg_mbp], rdi
    ret
gg_mb_mem:
    mov     rdi, [rel gg_mbp]
    lea     rcx, [rel gg_msg + 250]
.lp:
    test    rdx, rdx
    jz      .done
    cmp     rdi, rcx
    jae     .done
    mov     al, [rsi]
    mov     [rdi], al
    inc     rdi
    inc     rsi
    dec     rdx
    jmp     .lp
.done:
    mov     [rel gg_mbp], rdi
    ret
gg_mb_end:
    mov     rdi, [rel gg_mbp]
    mov     word [rdi], 10
    lea     rax, [rel gg_msg]
    ret
gg_mb_start:
    lea     rax, [rel gg_msg]
    mov     [rel gg_mbp], rax
    ret

; ----------------------------------------------------------------------------
; gg_parse -> eax = 0, or 1: not GGUF version 3. Fails with a line otherwise.
; ----------------------------------------------------------------------------
gg_parse:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    call    gg_u32                      ; magic (checked by the caller)
    call    gg_u32
    cmp     eax, 3
    je      .v3
    mov     eax, 1
    jmp     .ret
.v3:
    call    gg_u64
    mov     [rel gg_nt], rax
    call    gg_u64
    mov     r12, rax                    ; keys left
    mov     [rel gg_what_nk], rax
    mov     rax, [rel gg_pos]
    mov     [rel gg_what_at], rax
%ifdef GG_TOK_ONLY
    lea     rax, [rel gg_e_meta]
    cmp     qword [rel gg_asked], 0     ; gguf_why: nothing but what the file is
    jne     gg_fail
%endif

    ; ---- key / value table ----
    ; general.architecture first, wherever it stands (g_gate says where): it says whose the others are
    mov     [rel gg_kv_left], r12
    mov     rax, [rel gg_pos]
    mov     [rel gg_kv_at], rax
    mov     rax, [rel g_gate + 40]
    test    rax, rax
    jz      .kv_plain
    add     rax, [rel gg_base]
    mov     [rel gg_arch_at], rax
    mov     [rel gg_pos], rax
    mov     r12d, 1
    jmp     .kv
.kv_plain:
    mov     [rel gg_kv_left], rax
.kv:
    test    r12, r12
    jnz     .kv_one
    mov     r12, [rel gg_kv_left]       ; now all of them
    mov     qword [rel gg_kv_left], 0
    test    r12, r12
    jz      .kv_done
    mov     rax, [rel gg_kv_at]
    mov     [rel gg_pos], rax
.kv_one:
    dec     r12
    mov     rax, [rel gg_arch_at]
    cmp     rax, [rel gg_pos]
    jne     .kv_name
    cmp     qword [rel gg_kv_left], 0
    jne     .kv_name
    call    gg_str                      ; (that one was read)
    call    gg_u32
    mov     edi, eax
    call    gg_skip_value
    jmp     .kv
.kv_name:
    call    gg_str                      ; key
    mov     r13, rax
    mov     r14, rdx
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: its keys are read as the qwen35moe ones
    je      .no_alias                   ; (general.architecture is read first)
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen3next]
    lea     rcx, [rel gg_s_qwen35moe]
    call    gg_alias9
    mov     r13, rax
.no_alias:
    cmp     qword [rel gg_q3m], 0       ; qwen3moe: its keys are read as the qwen35moe ones
    je      .no_q3m_alias
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_q3m
    mov     r13, rax
    mov     r14, rdx
.no_q3m_alias:
    cmp     qword [rel gg_q4x], 0       ; qwen4exp: its keys are read as qwen35moe ones
    je      .no_q4_alias
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_q4
    mov     r13, rax
    mov     r14, rdx
.no_q4_alias:
%endif
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h(_moe): its keys are read as the
    je      .no_nm_alias                ; granitehybrid ones (gg_alias_nm)
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_nm
    mov     r13, rax
    mov     r14, rdx
.no_nm_alias:
%endif
%ifndef QWEN35
    cmp     qword [rel gg_ds], 0        ; deepseek41: as those of gpt-oss
    je      .no_ds_alias
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_ds
    mov     r13, rax
    mov     r14, rdx
.no_ds_alias:
    cmp     qword [rel gg_muse], 0      ; muse-glimmer: its keys are read as the gemma4
    je      .no_mu_alias                ; ones
    mov     rdi, r13
    mov     rsi, r14
    call    gg_alias_mu
    mov     r13, rax
    mov     r14, rdx
.no_mu_alias:
%endif
    lea     rbx, [rel gg_keys]
    xor     ebp, ebp                    ; key index
.find:
    mov     rdx, [rbx + rbp*8]
    test    rdx, rdx
    jz      .skip
    mov     rcx, [rbx + rbp*8 + 8]      ; (gg_keys: address, length pairs)
    mov     rdi, r13
    mov     rsi, r14
    call    gg_eq
    test    eax, eax
    jnz     .found
    add     ebp, 2
    jmp     .find
.skip:
    call    gg_u32                      ; not a key the engine reads
    mov     edi, eax
    call    gg_skip_value
    jmp     .kv
.found:
    shr     ebp, 1
%ifndef QWEN35
    cmp     ebp, KEY_DS_QLORA           ; a key only deepseek41 has: another family's file may
    jb      .known                      ; have anything there
    cmp     qword [rel gg_ds], 0
    je      .skip
.known:
%endif
    mov     [rel gg_kidx], rbp
    lea     rax, [rel gg_kseen]         ; once in a file: another reader could take the other one
    bts     [rax], rbp
    jc      .kv_twice
%ifndef QWEN35
    sub     ebp, KEY_DS_QLORA
    jb      .not_ds
    call    gg_ds_key
    jmp     .kv
.not_ds:
    add     ebp, KEY_DS_QLORA
    cmp     ebp, KEY_IK9                ; inkling2_loop.*: keys 1..9 under its prefix (bit 9),
    ja      .kv_ik                      ; then its own (gg_ik)
    cmp     ebp, KEY_MUX                ; muse-glimmer's logit_scale
    je      .kv_mux
%if GH_ON
    cmp     ebp, KEY_GHX
    jae     .kv_ghx
%endif
    cmp     ebp, KEY_YARN
    jae     .kv_yarn
%endif
%ifdef QWEN35
    cmp     ebp, KEY_Q35_NEXTN
    je      .kv_nextn
    cmp     ebp, KEY_Q4X                ; qwen4exp's own keys (under the qwen35moe prefix)
    jae     .kv_q4
    cmp     ebp, KEY_MOE                ; qwen35moe.*: keys 1..9 and 16..22 under its
    jb      .not_moe                    ; prefix (bit 6), then its four expert keys
    mov     ecx, 64
    cmp     ebp, KEY_MOE_X
    jae     .kv_moe
    sub     ebp, KEY_MOE - KEY_Q35_FIRST
    cmp     ebp, KEY_Q35_FIRST + 7
    jb      .pfx
    sub     ebp, KEY_Q35_FIRST + 7 - 1
    jmp     .pfx
.kv_nextn:                              ; qwen35.nextn_predict_layers: the place of qwen35moe's
    or      qword [rel gg_pfx], 2
    call    gg_u32                      ; value type
    cmp     eax, 4
    jne     .kv_type
    call    gg_u32
    mov     [rel g_q4k + Q4K_NEXTN*8], rax
    jmp     .kv
.kv_moe:                                ; expert_count, expert_used_count, expert_feed_forward_length,
    or      [rel gg_pfx], rcx           ; expert_shared_feed_forward_length (UINT32)
    call    gg_u32                      ; value type
    call    gg_u32
    sub     ebp, KEY_MOE_X
    lea     rcx, [rel gg_moev]
    mov     [rcx + rbp*8], rax
    bts     qword [rel gg_moehave], rbp
    jmp     .kv
    ; ---- qwen4exp's own keys (KEY_Q4X + i: g_q4k): UINT32 (or INT32) numbers, then
    ; the arrays ple.layers, ple.layer_multipliers, ple.head_offsets, ple.head_vocab_sizes,
    ; attention.compress_ratios (numbers) and attention.recurrent_layers (BOOL) ----
.kv_q4:
    or      qword [rel gg_pfx], 64
    sub     ebp, KEY_Q4X
    lea     rbx, [rel g_q4k]
    bts     qword [rbx + Q4K_HAVE*8], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     ebp, KEY_Q4X_11 - KEY_Q4X
    jae     .q4_arr
    call    gg_u32
    mov     [rbx + rbp*8 + Q4K_HC*8], rax ; KEY_Q4X .. KEY_Q4X_10 -> Q4K_HC .. Q4K_NEXTN
    jmp     .kv
.q4_arr:
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    mov     r13, rax
    xor     r14d, r14d                  ; entries read
    cmp     ebp, KEY_Q4X_15 - KEY_Q4X
    jae     .q4_lay
    mov     eax, 4                      ; the most entries of each, and where they go
    mov     ecx, Q4K_NPL
    mov     edx, Q4K_PLEL
    cmp     ebp, KEY_Q4X_12 - KEY_Q4X
    jb      .q4_max
    mov     eax, Q4_MAX_NG
    mov     ecx, Q4K_NMULT
    mov     edx, Q4K_MULT
    je      .q4_max
    mov     eax, Q4_MAX_PH
    mov     ecx, Q4K_NOFF
    mov     edx, Q4K_OFF
    cmp     ebp, KEY_Q4X_13 - KEY_Q4X
    je      .q4_max
    mov     ecx, Q4K_NVOC
    mov     edx, Q4K_VOC
.q4_max:
    cmp     r13, rax
    ja      .kv_type
    mov     [rbx + rcx*8], r13
    lea     rbx, [rbx + rdx*8]          ; (rbx: where they go; gg_keys again at .kv)
    cmp     ebp, KEY_Q4X_11 - KEY_Q4X          ; ple.layers: 32-bit numbers, the rest 64-bit
    jne     .q4_a64
.q4_a32:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    test    r14, r14                    ; (the first: Q4K_PLEL; more are refused later)
    jnz     .q4_a32n
    mov     [rbx], rax
.q4_a32n:
    inc     r14
    jmp     .q4_a32
.q4_a64:
.q4_a64l:
    cmp     r14, r13
    jae     .kv
    call    gg_u64
    mov     [rbx + r14*8], rax
    inc     r14
    jmp     .q4_a64l
.q4_lay:                                ; per layer: compress ratios (numbers), recurrent
    cmp     r13, MODEL_MAX_LAYERS       ; layers (BOOL), a byte each
    ja      .kv_type
    cmp     ebp, KEY_Q4X_16 - KEY_Q4X
    jne     .q4_cr
    mov     [rbx + Q4K_NREC*8], r13
.q4_rec:
    cmp     r14, r13
    jae     .kv
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel g_q4rec]
    mov     [rcx + r14], al
    inc     r14
    jmp     .q4_rec
.q4_cr:
    mov     [rbx + Q4K_NCR*8], r13
.q4_crl:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    mov     ecx, Q4_CR_OVER             ; (a byte each; gg_q4_check refuses it)
    cmp     rax, rcx
    cmova   rax, rcx
    lea     rcx, [rel g_q4cr]
    mov     [rcx + r14], al
    inc     r14
    jmp     .q4_crl
.not_moe:
%else
    cmp     ebp, KEY_GH                 ; granitehybrid.*: .kv_gh
    jae     .kv_gh
    cmp     ebp, KEY_GO                 ; gpt-oss.*: keys 1..9 under its prefix (bit 7),
    jbe     .not_go                     ; then its own (gg_go)
    mov     ecx, 128
    cmp     ebp, KEY_GOX
    jae     .kv_go
    sub     ebp, KEY_GO
    jmp     .pfx
.kv_go:                                 ; UINT32, the rope scaling factor and betas
    or      [rel gg_pfx], rcx           ; FLOAT32, its type a string
    call    gg_u32                      ; value type
    mov     r15d, eax
    sub     ebp, KEY_GOX
    bts     qword [rel gg_gohave], rbp
    cmp     ebp, 4
    je      .go_scale
    mov     eax, 4
    mov     ecx, 6
    cmp     ebp, 5
    cmove   eax, ecx
    cmp     ebp, 7
    cmove   eax, ecx
    cmp     ebp, 8
    cmove   eax, ecx
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_go]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.go_scale:                              ; rope.scaling.type: yarn (1) or none (0)
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel gg_s_yarn]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .go_none
    mov     qword [rel gg_go + 4*8], 1
    jmp     .kv
.go_none:
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_none]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .go_bad
    mov     qword [rel gg_go + 4*8], 0
    jmp     .kv
.go_bad:
    FAIL    gg_e_ropescale
.kv_ik:
    mov     ecx, 512
    cmp     ebp, KEY_IKX
    jae     .ik_own
    sub     ebp, KEY_IK9
    cmp     ebp, 5                      ; head_count, head_count_kv: one number for every
    je      .ik_heads                   ; layer, or an array of the same
    cmp     ebp, 6
    jne     .pfx
.ik_heads:
    or      [rel gg_pfx], rcx
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    call    gg_u32                      ; element type: UINT32 or INT32
    call    gg_u64                      ; count
    cmp     rax, MODEL_MAX_LAYERS
    ja      .kv_type
    mov     r13, rax
    xor     r14d, r14d
    lea     rcx, [rel gg_val]
    mov     qword [rcx + rbp*8], 0
.ik_h:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    lea     rcx, [rel gg_val]
    test    r14, r14
    jz      .ik_h1
    cmp     rax, [rcx + rbp*8]
    je      .ik_hn
    xor     eax, eax                    ; not the same: 0, refused by the header checks
.ik_h1:
    mov     [rcx + rbp*8], rax
.ik_hn:
    inc     r14
    jmp     .ik_h
.ik_own:                                ; UINT32; loop.varying BOOL; the pattern an array
    or      [rel gg_pfx], rcx           ; of BOOL; clips, scales, betas FLOAT32
    call    gg_u32                      ; value type
    mov     r15d, eax
    sub     ebp, KEY_IKX
    bts     qword [rel gg_ikhave], rbp
    cmp     ebp, 26
    jne     .ik_num
    mov     ebp, 7                      ; (gemma4's: gg_gm_swa)
    jmp     .kv_gm_arr
.ik_num:
    cmp     ebp, 4
    jne     .ik_n4
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    jmp     .ik_put
.ik_n4:
    lea     ecx, [rbp - 12]             ; 12 .. 18: FLOAT32
    mov     eax, 4
    mov     edx, 6
    cmp     ecx, 7
    cmovb   eax, edx
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
.ik_put:
    lea     rcx, [rel gg_ik]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.not_go:
    cmp     ebp, KEY_GEMMA              ; gemma4.*: keys 1..9 under its prefix (bit 6),
    jbe     .not_gm                     ; then its own (gg_gm)
    mov     ecx, 64
    cmp     ebp, KEY_GEMMAX
    jae     .kv_gm
    sub     ebp, KEY_GEMMA
    cmp     ebp, 4                      ; feed_forward_length: one per layer (an array:
    je      .kv_gm_ff                   ; E2B), or one number for every layer
    cmp     ebp, 6                      ; head_count_kv: KV heads per layer (an array),
    jne     .pfx                        ; or one number for every layer
    or      [rel gg_pfx], rcx
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    jmp     .kv_gm_arr
.kv_gm:
    or      [rel gg_pfx], rcx
    call    gg_u32                      ; value type
    mov     r15d, eax
    sub     ebp, KEY_GEMMAX
    bts     qword [rel gg_gmhave], rbp
    cmp     ebp, KEY_GEMMAX_7 - KEY_GEMMAX       ; sliding_window_pattern: a BOOL array
    je      .kv_gm_arr
    mov     eax, 4                      ; the rest UINT32; freq_base_swa and
    cmp     ebp, KEY_GEMMAX_3 - KEY_GEMMAX        ; final_logit_softcapping FLOAT32
    je      .gm_f32
    cmp     ebp, KEY_GEMMAX_8 - KEY_GEMMAX
    jne     .gm_type
.gm_f32:
    mov     eax, 6
.gm_type:
    cmp     r15d, eax
    jne     .kv_type
    call    gg_u32
    lea     rcx, [rel gg_gm]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.kv_gm_arr:                             ; ebp 6: KV heads (UINT32 / INT32), 7: pattern (BOOL)
    cmp     r15d, 9
    jne     .kv_type
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    cmp     rax, MODEL_MAX_LAYERS
    ja      .kv_type
    mov     r13, rax
    xor     r14d, r14d
    cmp     ebp, 6
    jne     .gm_swa
    mov     [rel gg_gm_nkvh], r13
.gm_kvh:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    cmp     eax, 255                    ; (a byte each; 0 is the header checks' to judge)
    ja      .kv_type
    lea     rcx, [rel gg_gm_kvh]
    mov     [rcx + r14], al
    test    r14, r14
    jnz     .gm_kvh_n
    mov     [rel gg_val + 6*8], rax     ; layer 0's, until gg_header_gm
.gm_kvh_n:
    inc     r14
    jmp     .gm_kvh
.kv_gm_ff:
    or      [rel gg_pfx], rcx
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    call    gg_u32                      ; element type: UINT32 or INT32
    call    gg_u64                      ; count
    cmp     rax, MODEL_MAX_LAYERS
    ja      .kv_type
    mov     [rel gg_gm_nff], rax
    mov     r13, rax
    xor     r14d, r14d
    mov     qword [rel gg_val + 4*8], 0 ; the largest (the header's hidden_dim)
.gm_ff_lp:
    cmp     r14, r13
    jae     .kv
    call    gg_u32
    lea     rcx, [rel gg_gm_ffa]
    mov     [rcx + r14*4], eax
    cmp     rax, [rel gg_val + 4*8]
    jbe     .gm_ff_n
    mov     [rel gg_val + 4*8], rax
.gm_ff_n:
    inc     r14
    jmp     .gm_ff_lp
.kv_gh:                                 ; granitehybrid.* (bit 8): keys 1..9, its scales
    mov     ecx, 256                    ; and ssm keys as those of granite / qwen35, then
    or      [rel gg_pfx], rcx           ; expert_count and rope.scaling.finetuned
    sub     ebp, KEY_GH
    cmp     ebp, 18
    jae     .gh_x
    cmp     ebp, 9
    jae     .gh_sc
    inc     ebp
    cmp     ebp, 4                      ; nemotron_h: feed_forward_length per layer
    jne     .gh_nff                     ; (0: a Mamba-2 or attention block)
    cmp     qword [rel gg_nemo], 0
    je      .gh_nff
    mov     ecx, 256
    jmp     .kv_gm_ff
.gh_nff:
    cmp     ebp, 6                      ; head_count_kv: KV heads per layer (an array),
    jne     .gh_std                     ; or one number for every layer
    bts     qword [rel gg_have], rbp
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     eax, 4
    je      .kv_u32
    jmp     .kv_gm_arr
.gh_sc:
    cmp     ebp, 13
    jae     .gh_ssm
    add     ebp, KEY_GSCALE - 9
    jmp     .gh_std
.gh_ssm:
    add     ebp, KEY_Q35_FIRST - 13
.gh_std:
    xor     ecx, ecx
    jmp     .pfx
.gh_x:
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     ebp, 18
    jne     .gh_rope
    call    gg_u32
    mov     [rel gg_ghexp], rax
    jmp     .kv
.gh_rope:
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    mov     [rel gg_ghrope], rax
    jmp     .kv
.kv_mux:                                ; logit_scale: FLOAT32
    call    gg_u32                      ; value type
    call    gg_u32
    mov     [rel gg_muls], rax
    jmp     .kv
.gm_swa:
    mov     [rel gg_gm_nswa], r13
.gm_swa_lp:
    cmp     r14, r13
    jae     .kv
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel gg_gm_swa]
    mov     [rcx + r14], al
    inc     r14
    jmp     .gm_swa_lp
.not_gm:
%endif
    xor     ecx, ecx                    ; which prefix the key has: bit 0 qwen3,
    lea     eax, [rbp - 1]              ; 1 qwen35, 2 llama, 3 qwen2, 4 granite, 5 phi3
    cmp     eax, 9
    jae     .pfx2
    mov     ecx, 1
    jmp     .pfx
.pfx2:
    cmp     ebp, KEY_Q35_FIRST
    jb      .pfx
    mov     ecx, 32                     ; phi3: its numbers and dimension keys
    cmp     ebp, KEY_PHI3
    ja      .pfx_phi3
    cmp     ebp, KEY_PHI3X
    jae     .pfx
    xor     ecx, ecx
    cmp     ebp, KEY_PHI3S
    je      .pfx
    mov     ecx, 16
    cmp     ebp, KEY_GRANITE
    ja      .pfx_granite
    cmp     ebp, KEY_GSCALE
    jae     .pfx
    xor     ecx, ecx
    cmp     ebp, KEY_PRE
    jae     .pfx
    mov     ecx, 8
    cmp     ebp, KEY_QWEN2
    ja      .pfx_qwen2
    mov     ecx, 4
    cmp     ebp, KEY_LLAMA
    ja      .pfx_llama
    mov     ecx, 2
    cmp     ebp, KEY_ALIAS
    jbe     .pfx
    sub     ebp, KEY_ALIAS
    jmp     .pfx
.pfx_qwen2:
    sub     ebp, KEY_QWEN2
    jmp     .pfx
.pfx_llama:
    sub     ebp, KEY_LLAMA
    jmp     .pfx
.pfx_granite:
    sub     ebp, KEY_GRANITE
    jmp     .pfx
.pfx_phi3:
    sub     ebp, KEY_PHI3
.pfx:
    or      [rel gg_pfx], rcx
    call    gg_u32                      ; value type
    mov     r15d, eax
    cmp     ebp, KEY_SEEN               ; (phi3's own keys: no bit; none is required)
    jae     .no_bit
    bts     qword [rel gg_have], rbp
.no_bit:
    cmp     ebp, KEY_PHI3X
    jae     .kv_phi3
    cmp     ebp, KEY_PHI3S
    je      .kv_ext
    cmp     ebp, KEY_GSCALE
    jae     .kv_gscale
    cmp     ebp, KEY_GROPE              ; (granite.rope.scaling.type)
    jae     .kv_ext
    cmp     ebp, KEY_SCORES
    jae     .kv_spm
    cmp     ebp, KEY_PRE
    jae     .kv_ext
    cmp     ebp, 15
    jae     .kv_u32
    cmp     ebp, 14
    je      .kv_template
    cmp     ebp, 11
    jae     .kv_array
    cmp     ebp, 10
    je      .kv_string
    test    ebp, ebp
    jz      .kv_string
    cmp     ebp, 8
    jae     .kv_f32
.kv_u32:
    cmp     r15d, 4                     ; UINT32
    jne     .kv_type
    call    gg_u32
    cmp     ebp, 15                     ; general.alignment: the gate has used it
    je      .kv
    cmp     ebp, KEY_Q35_FIRST
    jb      .u32_low
    lea     rcx, [rel gg_q35]
    mov     [rcx + rbp*8 - 8 * KEY_Q35_FIRST], rax
    jmp     .kv
.u32_low:
    lea     rcx, [rel gg_val]
    mov     [rcx + rbp*8], rax
    jmp     .kv
%if GH_ON
.kv_ghx:                                ; granitehybrid (nemotron_h_moe): expert_used_count,
    or      qword [rel gg_pfx], 256     ; expert_feed_forward_length,
    sub     ebp, KEY_GHX                ; expert_shared_feed_forward_length (UINT32),
    call    gg_u32                      ; expert_weights_norm (BOOL), expert_weights_scale
    mov     ecx, 4                      ; (FLOAT32)
    cmp     ebp, 3
    jb      .ghx_t
    mov     ecx, 7
    je      .ghx_t
    mov     ecx, 6
    cmp     ebp, 4
    je      .ghx_t
    mov     ecx, 4                      ; nextn_predict_layers (UINT32)
.ghx_t:
    cmp     eax, ecx
    jne     .kv_type
    cmp     ebp, 3
    je      .ghx_bool
    call    gg_u32
    lea     rcx, [rel gg_ghx]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.ghx_bool:
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel gg_ghx]
    mov     [rcx + rbp*8], rax
    jmp     .kv
%endif
%ifndef QWEN35
.kv_yarn:                               ; qwen3 rope.scaling: type (none or yarn),
    or      qword [rel gg_pfx], 1       ; factor (FLOAT32), original_context_length (UINT32)
    call    gg_u32
    mov     r15d, eax
    cmp     ebp, KEY_YARN
    jne     .yarn_num
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_yarn]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jz      .kv_scale
    mov     qword [rel gg_yarn], 1
    jmp     .kv
.yarn_num:
    call    gg_u32
    lea     rcx, [rel gg_yarn]
    mov     [rcx + rbp*8 - 8 * KEY_YARN], rax
    jmp     .kv
%endif
.kv_phi3:                               ; rope.dimension_count, original_context_length
    call    gg_u32
    lea     rcx, [rel gg_p3]
    mov     [rcx + rbp*8 - 8 * KEY_PHI3X], rax
    jmp     .kv
.kv_gscale:                             ; granite.embedding_scale ... logit_scale
    call    gg_u32
    lea     rcx, [rel gg_gscale]
    mov     [rcx + rbp*8 - 8 * KEY_GSCALE], rax
    jmp     .kv
.kv_f32:
    call    gg_u32
    lea     rcx, [rel gg_val]
    mov     [rcx + rbp*8], rax
    jmp     .kv
.kv_string:                             ; general.architecture, tokenizer.ggml.model
    call    gg_str
    test    ebp, ebp
    jz      .arch
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel gg_s_gpt2]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jnz     .kv
    mov     rdi, r13                    ; llama: SentencePiece (llama files only)
    mov     rsi, r14
    lea     rdx, [rel gg_s_llama]
    mov     ecx, 5
    call    gg_eq
    test    eax, eax
    jz      .tokmodel_gm
    mov     qword [rel gg_spm], 1
    jmp     .kv
.tokmodel_gm:
%ifndef QWEN35
    mov     rdi, r13                    ; gemma4: BPE merges over SentencePiece-style
    mov     rsi, r14                    ; texts (gemma4 files only)
    lea     rdx, [rel gg_s_gemma4]
    mov     ecx, 6
    call    gg_eq
    test    eax, eax
    jz      .tokmodel_bad
    mov     qword [rel gg_spm], 1
    mov     qword [rel gg_gm4], 1
    jmp     .kv
%endif
.tokmodel_bad:
    FAIL    gg_e_tokmodel
.arch:
    mov     r13, rax
    mov     r14, rdx
    lea     rbx, [rel gg_families]
.arch_lp:
    mov     rdx, [rbx + FAM_NAME]
    test    rdx, rdx
    jz      .arch_bad
    mov     rcx, [rbx + FAM_LEN]
    mov     rdi, r13
    mov     rsi, r14
    call    gg_eq
    test    eax, eax
    jnz     .arch_ok
    add     rbx, FAM_SIZE
    jmp     .arch_lp
.arch_bad:
    FAIL    gg_e_arch
%if ARCH_GG && (GM_ON == 0 || GH_ON == 0)
.arch_isa:
    FAIL    gg_e_isa
%endif
.arch_ok:
    mov     [rel gg_fam], rbx
    mov     rax, [rbx + FAM_VAR]
    test    rax, rax
    jz      .arch_plain
    mov     rcx, [rbx + FAM_VAL]
    mov     [rax], rcx
.arch_plain:
%ifdef QWEN35
    mov     rax, [rbx + FAM_MOE]
    mov     [rel gg_moe], rax
%endif
    mov     rbx, [rbx + FAM_GA]
%if ARCH_GG && (GM_ON == 0 || GH_ON == 0)
    test    ebx, ebx
    jz      .arch_isa
%endif
    mov     [rel gg_arch], rbx
    jmp     .kv
.kv_template:
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    mov     rdi, rax
    mov     rsi, rdx
    call    gg_tpl_sniff                ; what the template is (llama / qwen2 files)
    mov     [rel gg_tplk], rax          ; (nemotron_h: its BOS, .kv_done)
    mov     rax, [rel g_tpl_seen]
    test    rax, rax
    jz      .tpl_seen
    mov     rdi, r13
    mov     rsi, r14
    call    rax
.tpl_seen:
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: ChatML that opens no think block
    je      .tpl_kind                   ; (Instruct, Coder); a thinking template is
    mov     rdi, r13                    ; none the engine knows
    mov     rsi, r14
    lea     rdx, [rel gg_s_think]
    call    gg_find
    test    eax, eax
    jz      .tpl_calls
    mov     qword [rel gg_tplk], 0
.tpl_calls:
    mov     rdi, r13                    ; and Coder writes a call's arguments one by one
    mov     rsi, r14
    lea     rdx, [rel gg_s_function]
    call    gg_find
    mov     [rel g_tpl_calls], rax
.tpl_kind:
%endif
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, 0xcbf29ce484222325
    call    gg_fnv
    mov     [rel gg_tplh], rax          ; (checked when the architecture is known)
    call    gg_form
    jmp     .kv
.kv_array:                              ; tokens, token types, merges
    call    gg_u32                      ; element type
    mov     r15d, eax
    call    gg_u64                      ; count
    mov     r13, rax
    shr     rax, 24                     ; at most 2^24 entries
    jnz     .kv_type
    mov     r14, [rel gg_pos]
    cmp     ebp, 12
    je      .kv_types
    mov     rdi, r13
    cmp     ebp, 13
    je      .kv_merges
    call    gg_walk_tokens
    mov     [rel gg_tok_txt], rax
    mov     [rel gg_tok_off], r14
    mov     [rel gg_tok_n], r13
    jmp     .kv
.kv_merges:
    call    gg_skip_strings
    mov     [rel gg_mg_off], r14
    mov     [rel gg_mg_n], r13
    jmp     .kv
.kv_types:
    mov     [rel gg_tt_off], r14
    mov     [rel gg_tt_n], r13
    lea     rdi, [r13*4]
    call    gg_adv                      ; rax = the types
    xor     ecx, ecx                    ; id
    xor     edx, edx                    ; 1 + the last id that is not an UNUSED entry
.tt:
    cmp     rcx, r13
    jae     .tt_done
    inc     rcx
    cmp     dword [rax + rcx*4 - 4], GG_TOK_UNUSED
    cmovne  rdx, rcx
    jmp     .tt
.tt_done:
    mov     [rel gg_limit], rdx
    jmp     .kv
.kv_ext:                                ; tokenizer.ggml.pre, rope scaling types
    call    gg_str
    mov     r13, rax
    mov     r14, rdx
    cmp     ebp, KEY_PRE
    jne     .kv_scale
    mov     qword [rel gg_pre], 3       ; a pre-tokenizer the engine does not have
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_llamabpe]
    mov     ecx, gg_s_llamabpe_e - gg_s_llamabpe
    call    gg_eq
    mov     ebx, 1
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_qwen2]
    mov     ecx, 5
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; DeepSeek-R1-Distill-Qwen: Qwen2's expression
    mov     rsi, r14                    ; (llama.cpp: same pre type, other decoding)
    lea     rdx, [rel gg_s_r1qwen]
    mov     ecx, gg_s_r1qwen_e - gg_s_r1qwen
    call    gg_eq
    mov     ebx, 2
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; SmolLM2, Granite: digits alone, then GPT-2's
    mov     rsi, r14                    ; expression (llama.cpp's smollm and refact)
    lea     rdx, [rel gg_s_smollm]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 4
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_refact]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 4
    test    eax, eax
    jnz     .pre_ok
%ifndef QWEN35
    mov     rdi, r13                    ; dbrx (Granite 4): llama-bpe's expression
    mov     rsi, r14                    ; without its whole-token rule (llama.cpp)
    lea     rdx, [rel gg_s_dbrx]
    mov     ecx, 4
    call    gg_eq
    mov     ebx, 6
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; granite-docling (Granite 4.2): GPT-2's
    mov     rsi, r14                    ; expression
    lea     rdx, [rel gg_s_gdocl]
    mov     ecx, 15
    call    gg_eq
    mov     ebx, 7
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; tekken / pixtral (Nemotron 3): o200k's expression
    mov     rsi, r14                    ; without contractions, one digit at a time, and
    lea     rdx, [rel gg_s_tekken]      ; the whole-token rule (llama.cpp's TEKKEN)
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 8
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_pixtral]
    mov     ecx, 7
    call    gg_eq
    mov     ebx, 8
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; Inkling 2, Muse Glimmer: gpt-4o's expression
    mov     rsi, r14                    ; with the whole-token rule (no merge of Muse
                                        ; Glimmer's needs it)
    lea     rdx, [rel gg_s_inkling2]
    mov     ecx, 8
    call    gg_eq
    mov     ebx, 9
    test    eax, eax
    jnz     .pre_ok
    mov     rdi, r13                    ; DeepSeek V4.1: numbers of up to three digits first,
    mov     rsi, r14                    ; then DeepSeek-V3's expression (pretok.asm)
    lea     rdx, [rel gg_s_joyai]
    mov     ecx, gg_s_joyai_e - gg_s_joyai
    call    gg_eq
    mov     ebx, 10
    test    eax, eax
    jnz     .pre_ok
%endif
    mov     rdi, r13                    ; Phi-4-mini: o200k's expression (pretok.asm)
    mov     rsi, r14
    lea     rdx, [rel gg_s_gpt4o]
    mov     ecx, 6
    call    gg_eq
    mov     ebx, 5
    test    eax, eax
    jz      .kv
.pre_ok:
    mov     [rel gg_pre], rbx
    jmp     .kv
.kv_scale:
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gg_s_none]
    mov     ecx, 4
    call    gg_eq
    test    eax, eax
    jnz     .kv
    FAIL    gg_e_ropescale
.kv_spm:                                ; scores, bos_token_id, add_bos_token, add_space_prefix
    cmp     ebp, KEY_SCORES
    jne     .spm_bos
    call    gg_u32
    call    gg_u64
    mov     rcx, rax
    shr     rcx, 24
    jnz     .kv_type
    mov     rcx, [rel gg_pos]
    mov     [rel gg_sc_off], rcx
    mov     [rel gg_sc_n], rax
    lea     rdi, [rax*4]
    call    gg_adv
    jmp     .kv
.spm_bos:
    cmp     ebp, KEY_BOS
    jne     .spm_bool
    call    gg_u32
    mov     [rel gg_bos], rax
    jmp     .kv
.spm_bool:
    mov     edi, 1
    call    gg_adv
    movzx   eax, byte [rax]
    test    eax, eax
    setnz   al
    lea     rcx, [rel gg_addbos]
    lea     rdx, [rel gg_addsp]
    cmp     ebp, KEY_ADDBOS
    cmovne  rcx, rdx
    mov     [rcx], rax
    jmp     .kv
.kv_twice:
    FAIL    gg_e_twice
.kv_type:                               ; (a family that takes fewer types or numbers than the gate, or more entries than there is room for)
    mov     rax, [rel gg_kidx]
    jmp     gg_fail_key

.kv_done:
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h(_moe): the layers for drafts are the last ones of the lists, and not run
    je      .nm_trunk
    mov     rcx, [rel gg_ghx + 5*8]
    test    rcx, rcx
    jz      .nm_trunk
    sub     [rel gg_val + 1*8], rcx
    mov     eax, KEY_GHX_5
    jbe     gg_fail_key
    mov     rax, [rel gg_have]          ; (a list that is missing is named as that, below)
    not     rax
    test    eax, 1 << 4 | 1 << 6
    jnz     .nm_trunk
    cmp     [rel gg_gm_nkvh], rcx       ; a list with fewer entries than layers for drafts, or one number: refused before
    jb      .nm_kvh                     ; anything goes by its length
    cmp     [rel gg_gm_nff], rcx
    jb      .nm_ff
    sub     [rel gg_gm_nkvh], rcx       ; (each as long as block_count said, else refused below)
    sub     [rel gg_gm_nff], rcx
    jmp     .nm_trunk
.nm_kvh:
    FAIL    gg_e_gh
.nm_ff:
    FAIL    gg_e_nm
.nm_trunk:
%endif
%ifdef QWEN35
    cmp     qword [rel gg_q4x], 0       ; qwen4exp: its own keys, the shape qwen4.inc runs
    je      .q4_ok
    call    gg_q4_check
    jmp     .next_ok
.q4_ok:
    mov     rcx, [rel g_q4k + Q4K_NEXTN*8] ; the MTP blocks of a qwen35 or qwen35moe file: not
    test    rcx, rcx                    ; the model's: block_count becomes the trunk's (gg_mtp_is)
    jz      .next_ok
    sub     [rel gg_val + 1*8], rcx
    ja      .next_ok
    mov     eax, KEY_Q35_NEXTN
    mov     ecx, KEY_Q4X_10
    cmp     qword [rel gg_moe], 0
    cmovne  eax, ecx
    jmp     gg_fail_key
.next_ok:
    cmp     qword [rel gg_next], 0      ; qwen3next without full_attention_interval
    je      .interval_ok                ; (Unsloth's Instruct files): 4, as llama.cpp takes it
    bt      qword [rel gg_have], KEY_Q35_FIRST + 5
    jc      .interval_ok
    bts     qword [rel gg_have], KEY_Q35_FIRST + 5
    mov     qword [rel gg_q35 + 5*8], 4
.interval_ok:
    cmp     qword [rel gg_q3m], 0       ; qwen3moe: no DeltaNet and no ssm keys; every
    je      .q3m_ok                     ; layer full attention, RoPE on the whole head;
    mov     qword [rel gg_q35], LIN_CONV_V ; a DeltaNet shape the header checks accept,
    mov     qword [rel gg_q35 + 1*8], LIN_DIM_V ; which no layer uses
    mov     qword [rel gg_q35 + 2*8], 1
    mov     qword [rel gg_q35 + 3*8], 1
    mov     qword [rel gg_q35 + 4*8], LIN_DIM_V
    mov     qword [rel gg_q35 + 5*8], 1
    mov     rax, [rel gg_val + 7*8]     ; key_length
    mov     [rel gg_q35 + 6*8], rax
.q3m_ok:
%endif
%ifndef QWEN35
    cmp     qword [rel gg_yarn], 0      ; qwen3 YaRN: factor > 1 (finite) and an
    je      .no_yarn                    ; original context, or refused
    mov     eax, [rel gg_yarn + 8]
    cmp     eax, 0x3F800000
    jbe     .bad_yarn
    cmp     eax, 0x7F800000
    jae     .bad_yarn
    mov     rcx, [rel gg_yarn + 16]
    test    ecx, ecx
    jz      .bad_yarn
    mov     [rel g_arch_ys], eax
    mov     [rel g_arch_yoctx], ecx
    jmp     .no_yarn
.bad_yarn:
    FAIL    gg_e_yarn
.no_yarn:
%endif
    mov     rax, [rel gg_have]
    mov     rbx, [rel gg_arch]
    mov     rcx, [rel gg_fam]
    test    rcx, rcx                    ; (no general.architecture: no family)
    jnz     .req_named
    mov     eax, KEY_ARCH
    jmp     gg_fail_key
.req_named:
    mov     rcx, [rcx + FAM_NEED]
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: the four expert keys (qwen3moe: no
    je      .req_nmoex                  ; shared width)
    mov     rdx, [rel gg_moehave]
    not     rdx
    mov     r8d, 0xF
    mov     r9d, 0x7
    cmp     qword [rel gg_q3m], 0
    cmovne  r8d, r9d
    and     edx, r8d
    jz      .req_nmoex
    bsf     eax, edx
    add     eax, KEY_MOE_X
    jmp     gg_fail_key
.req_nmoex:
%else
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: no RoPE base
    je      .req_rope
    cmp     qword [rel gg_tplk], 16     ; its ChatML with <think></think>: after the BOS
    jne     .req_nmbos                  ; (17) unless the file says no (Nemotron 3.5's
    bt      rax, KEY_ADDBOS             ; add_bos_token), as before --raw text
    jnc     .req_nm17
    cmp     qword [rel gg_addbos], 0
    je      .req_nmbos
.req_nm17:
    mov     qword [rel gg_tplk], 17
.req_nmbos:
    bt      rax, 9
    jc      .req_rope
    mov     qword [rel gg_val + 9*8], 0x461C4000 ; (10000.0 for the tables nothing reads)
.req_rope:
%endif
    cmp     qword [rel gg_spm], 0       ; SentencePiece: scores, no merges, any
    je      .req                        ; pre-tokenizer (llama.cpp reads none)
    cmp     ebx, GA_LLAMA
    jb      .req
    btr     rcx, 13
    btr     rcx, KEY_PRE
    bts     rcx, KEY_SCORES
%ifndef QWEN35
    cmp     qword [rel gg_gm4], 0       ; gemma4: its merges too
    je      .req
    bts     rcx, 13
%endif
.req:
    mov     rdx, rcx
    not     rax
    and     rdx, rax                    ; required and not seen
    jz      .req_ok
    bsf     rax, rdx                    ; the first one missing
    jmp     gg_fail_key
.req_ok:
    mov     rax, [rel gg_pfx]           ; no key under another architecture's prefix
    lea     ecx, [rbx - 1]
    mov     edx, 1
    shl     edx, cl
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: its own prefix (bit 6)
    je      .pfx_nmoe
    mov     edx, 64
.pfx_nmoe:
%endif
    not     rdx
    test    rax, rdx
    jnz     gg_fail_meta
%ifndef QWEN35
    cmp     ebx, GA_GPTOSS              ; gpt-oss: its expert keys and window; with
    jne     .go_keys                    ; YaRN its factor and original context
    mov     rax, [rel gg_gohave]
    mov     ecx, 0xF
    bt      rax, 4
    jnc     .go_need
    cmp     qword [rel gg_go + 4*8], 0
    je      .go_need
    or      ecx, 0x60
.go_need:
    mov     edx, 0x7F                   ; deepseek41: YaRN too
    cmp     qword [rel gg_ds], 0
    cmovne  ecx, edx
    not     rax
    and     rax, rcx
    jz      .go_own
    bsf     rax, rax
    add     eax, KEY_GOX
    jmp     gg_fail_key
.go_own:
    cmp     qword [rel gg_ds], 0        ; and every key of its own
    je      .go_keys
    bts     qword [rel gg_dshave], KEY_DS_CVOC - KEY_DS_QLORA
    jc      .go_cvoc                    ; (the one that may be missing)
    mov     qword [rel g_dsk + 8*DSK_CVOC], 0x7FFFFFFF
.go_cvoc:
    mov     rax, [rel gg_dshave]
    not     rax
    bsf     rax, rax
    cmp     eax, KEY_DS_TMAP - KEY_DS_QLORA
    ja      .go_keys
    add     eax, KEY_DS_QLORA
    jmp     gg_fail_key
.go_keys:
    cmp     ebx, GA_INKLING             ; inkling2_loop: its own keys but loop.varying,
    jne     .ik_keys                    ; rope.dimension_count and the other widths
    mov     rax, [rel gg_ikhave]
    not     rax
    and     eax, 0xC6FFFEF & ~(1 << 20)
    jz      .ik_keys
    bsf     eax, eax
    add     eax, KEY_IKX
    jmp     gg_fail_key
.ik_keys:
%endif
    cmp     qword [rel gg_spm], 0       ; SentencePiece: llama files only
    je      .not_spm
%ifndef QWEN35
    cmp     qword [rel gg_muse], 0      ; (muse-glimmer: byte-level BPE)
    jne     .spm_arch
    xor     eax, eax                    ; (gemma4's vocabulary: gemma4 files, and they
    cmp     ebx, GA_GEMMA4              ; have no other)
    sete    al
    cmp     rax, [rel gg_gm4]
    jne     .spm_arch
    test    eax, eax
    jnz     .pre_known
%endif
    cmp     ebx, GA_LLAMA
    je      .pre_known
.spm_arch:
    FAIL    gg_e_spmarch
.not_spm:
%ifndef QWEN35
    cmp     ebx, GA_GEMMA4
    jne     .not_gm_bpe
    cmp     qword [rel gg_muse], 0
    je      .spm_arch
.not_gm_bpe:
%endif
    cmp     ebx, GA_LLAMA
    jb      .tpl_hash
    cmp     qword [rel gg_pre], 3       ; llama, qwen2, granite, phi3: a pre-tokenizer it has,
    jne     .pre_known                  ; a chat template it knows by its tokens
    FAIL    gg_e_pre
.pre_known:
    cmp     qword [rel gg_tplk], 0
    jne     .tensors
    FAIL    gg_e_template2
.tpl_hash:
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: ChatML without a system message (kind 6,
    je      .tpl_builtin                ; compiled by gg_tpl_compile)
    cmp     qword [rel gg_tplk], 6
    je      .tensors
    jmp     .tpl_bad
.tpl_builtin:
%endif
    lea     rcx, [rel gg_templates]     ; the built-in template stands for the file's
    lea     rdx, [rel gg_templates35]
    cmp     ebx, GA_QWEN35
    cmove   rcx, rdx
%ifdef QWEN35
    cmp     qword [rel gg_q3m], 0       ; (qwen3moe: Qwen3's)
    je      .tpl_nq3m
    lea     rcx, [rel gg_templates]
.tpl_nq3m:
    cmp     qword [rel gg_q4x], 0       ; (qwen4exp: Qwen4's, or Qwen3.8's as Qwen3.8-Flash-Next has it)
    je      .tpl_list
    lea     rcx, [rel gg_templates_q4]
    mov     rax, [rel gg_tplh]
.tpl_q4:
    mov     rdx, [rcx]
    test    rdx, rdx
    jz      .tpl_no_n
    add     rcx, 8
    cmp     rdx, rax
    jne     .tpl_q4
    mov     qword [rel g_q4_tpl], 1
    jmp     .tensors
.tpl_list:
%endif
    mov     rax, [rel gg_tplh]
.tpl:
    mov     rdx, [rcx]
    test    rdx, rdx
    jz      .tpl_bad
    add     rcx, 8
    cmp     rdx, rax
    jne     .tpl
    jmp     .tensors
.tpl_bad:                               ; Qwen3's without thoughts (2507)
%ifdef QWEN35
    cmp     qword [rel gg_q3m], 0
    je      .tpl_no_n
%else
    cmp     ebx, GA_QWEN3
    jne     .tpl_no_n
%endif
    lea     rcx, [rel gg_templates_n]
.tpl_n:
    mov     rdx, [rcx]
    test    rdx, rdx
%ifdef QWEN35
    jz      .tpl_c0
%else
    jz      .tpl_refuse
%endif
    add     rcx, 8
    cmp     rdx, rax
    jne     .tpl_n
%ifdef QWEN35
    jmp     .tpl_nothink
.tpl_c0:                                ; and Qwen3-Coder-30B's, with calls of its own
    lea     rcx, [rel gg_templates_c]
.tpl_c:
    mov     rdx, [rcx]
    test    rdx, rdx
    jz      .tpl_refuse
    add     rcx, 8
    cmp     rdx, rax
    jne     .tpl_c
    mov     qword [rel g_tpl_calls], 2
.tpl_nothink:
    mov     dword [rel gg_tplf2], HDR_FLAG2_NO_THINK
%else
    mov     qword [rel gg_tplk], TPL_Q3N
%endif
    jmp     .tensors
.tpl_no_n:
%ifdef QWEN35
    cmp     ebx, GA_QWEN35                      ; Qwen3.5's again, for templates that write more:
    jne     .tpl_none                   ; {hash, HDR_FLAG2_*}
    mov     rcx, [rel gg_next]
    or      rcx, [rel gg_q3m]
    jnz     .tpl_none
    lea     rcx, [rel gg_templates35k]
    mov     edx, HDR_FLAG2_KEEP_THINK
.tpl_k:
    mov     r8, [rcx]
    add     rcx, 8
    test    r8, r8
    jz      .tpl_k_end
    cmp     r8, [rel gg_tplh]
    jne     .tpl_k
    mov     [rel gg_tplf2], edx
    jmp     .tensors
.tpl_k_end:
    test    edx, HDR_FLAG2_EFFORT
    jnz     .tpl_none
    or      edx, HDR_FLAG2_EFFORT       ; (the second list is right after the first)
    jmp     .tpl_k
.tpl_none:
%endif
.tpl_refuse:
    FAIL    gg_e_template

    ; ---- the tensors: the gate's records (model_gate.asm) ----
.tensors:
    mov     r12, [rel gg_nt]
    lea     rax, [rel g_gate_rec]
    mov     [rel gg_recp], rax
.tn:
    test    r12, r12
    jz      .tn_done
    dec     r12
    mov     r15, [rel gg_recp]
    add     qword [rel gg_recp], GR_SIZE
    mov     rax, [rel gg_base]          ; its name (all of the header is held: the gate has been through it)
    add     rax, [r15 + GR_NAME]
    mov     [rel gg_pos], rax
    mov     edi, [r15 + GR_NLEN]
    call    gg_need
    mov     rdi, rax
    mov     esi, [r15 + GR_NLEN]
    xor     r14d, r14d                  ; NAME.scale: what the numbers of NAME.weight are multiplied by (NVFP4). Left
    cmp     rsi, 6                      ; out, the answers would be wrong without a word
    jb      .tn_cls
    cmp     dword [rdi + rsi - 6], '.sca'
    jne     .tn_cls
    cmp     word [rdi + rsi - 2], 'le'
    sete    r14b
.tn_cls:
    call    gg_classify                 ; -> rax = record, or -1: not ours
    mov     r13, rax
    test    r14d, r14d
    jz      .tn_known
    cmp     qword [rel gg_arch], GA_GEMMA4 ; (these two have some, and read those that they know)
    je      .tn_scale
    cmp     qword [rel gg_arch], GA_INKLING
    jne     .tn_unscaled
.tn_scale:
    test    rax, rax
    jns     .tn_known
.tn_unscaled:
    FAIL    gg_e_scale
.tn_known:
    test    r13, r13
    js      .tn
    mov     ecx, 1                      ; the dimensions up to the last that isn't 1: [K, 1] is a vector of K
    mov     r14d, 1
.dims:
    cmp     qword [r15 + GR_NE + rcx*8], 1
    lea     ecx, [rcx + 1]
    cmovne  r14d, ecx
    cmp     ecx, 4
    jb      .dims
    xor     ebp, ebp                    ; the second, 0 where there is none
    cmp     dword [r15 + GR_DIMS], 2
    cmovae  rbp, [r15 + GR_NE + 8]
    mov     rbx, [r15 + GR_NE]
%if GG_D2
    xor     edx, edx                    ; the third
    cmp     dword [r15 + GR_DIMS], 3
    cmovae  rdx, [r15 + GR_NE + 16]
    mov     [rel gg_d2], rdx
%endif
    mov     rax, [r15 + GR_AT]
    mov     r15d, [r15 + GR_TYPE]
    imul    rcx, r13, TN_SIZE
    lea     rdx, [rel gg_tens]
    add     rcx, rdx
    mov     [rcx + TN_OFF], rax
    mov     [rcx + TN_TYPE], r15
    mov     [rcx + TN_D0], rbx
    mov     [rcx + TN_D1], rbp
    lea     eax, [r14 + 1]
    mov     [rcx + TN_SEEN], rax
%if GG_D2
    mov     rax, [rel gg_d2]
    mov     [rcx + TN_D2], rax
%endif
    jmp     .tn
.tn_done:
%if GG_D2
    mov     qword [rel gg_d2], 0
%endif
%ifdef QWEN35
    cmp     qword [rel gg_arch], GA_QWEN35 ; qwen35, qwen35moe
    jne     .apart
    cmp     qword [rel gg_next], 0
    jne     .apart
    call    gg_unfuse
.apart:
%endif
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: the experts' shape (gptoss.inc
    jne     .go_moe_ok                  ; limits); hidden_dim is their width
    mov     rax, [rel gg_go]            ; experts
    mov     rcx, [rel gg_go + 8]        ; used
    mov     rdx, [rel gg_go + 16]       ; width
    mov     r9d, GO_MAX_E
    mov     r10d, DS_MAX_E
    cmp     qword [rel gg_ds], 0        ; (deepseek.inc's: more experts, the rest the same)
    cmovne  r9d, r10d
%if DS_MAX_K != GO_MAX_K || DS_MAX_F != GO_MAX_F
%error the limits of gpt-oss and deepseek41
%endif
    lea     r8, [rax - 1]
    cmp     r8, r9
    jae     .go_moe_bad
    lea     r8, [rcx - 1]
    cmp     r8, GO_MAX_K
    jae     .go_moe_bad
    cmp     rcx, rax
    ja      .go_moe_bad
    test    rdx, rdx
    jz      .go_moe_bad
    test    edx, 31
    jnz     .go_moe_bad
    cmp     rdx, GO_MAX_F
    ja      .go_moe_bad
    mov     [rel gg_val + 4*8], rdx
    jmp     .go_moe_ok
.go_moe_bad:
    cmp     qword [rel gg_ds], 0
    je      .go_moe_bad1
    FAIL    gg_e_dsmoe
.go_moe_bad1:
    FAIL    gg_e_gomoe
.go_moe_ok:
    cmp     qword [rel gg_arch], GA_INKLING ; inkling2_loop: hidden_dim is the experts' width
    jne     .ik_f
    mov     rax, [rel gg_ik + 21*8]
    mov     [rel gg_val + 4*8], rax
.ik_f:
%endif
%ifdef QWEN35
    cmp     qword [rel gg_moe], 0       ; qwen35moe: the experts' shape (moe.inc limits); the
    je      .moe_ok                     ; shared expert is the layer's dense FFN
    mov     rax, [rel gg_moev]          ; experts
    mov     rcx, [rel gg_moev + 8]      ; used
    mov     rdx, [rel gg_moev + 16]     ; width
    lea     r8, [rax - 1]
    cmp     r8, MOE_MAX_E
    jae     .moe_bad
    lea     r8, [rcx - 1]
    cmp     r8, MOE_MAX_K
    jae     .moe_bad
    cmp     rcx, rax
    ja      .moe_bad
    test    rdx, rdx
    jz      .moe_bad
    test    edx, 31
    jnz     .moe_bad
    cmp     rdx, MOE_MAX_F
    ja      .moe_bad
    cmp     qword [rel gg_val + 3*8], MOE_MAX_DIM   ; (embedding_length)
    ja      .moe_wide
    mov     rax, [rel gg_moev + 24]     ; the shared expert's width: the header's hidden_dim
    cmp     qword [rel gg_q3m], 0       ; (qwen3moe: no shared expert; the experts' width)
    cmovne  rax, rdx
    mov     [rel gg_val + 4*8], rax
    jmp     .moe_ok
.moe_bad:
    FAIL    gg_e_moe
.moe_wide:
    FAIL    gg_e_moew
.moe_ok:
%else
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: KV heads per layer, 0 for a
    jne     .gh_ok                      ; Mamba-2 layer and one number for the others;
    mov     rax, [rel gg_ghexp]         ; no experts, no RoPE (Granite 4.0-H dense)
    cmp     qword [rel gg_nemo], 2      ; (nemotron_h_moe: experts, refused below)
    jne     .gh_exp
    xor     eax, eax
.gh_exp:
    or      rax, [rel gg_ghrope]
    jnz     .gh_bad
    mov     rcx, [rel gg_gm_nkvh]
    test    rcx, rcx
    jz      .gh_bad
    cmp     rcx, [rel gg_val + 1*8]
    jne     .gh_bad
    lea     r8, [rel gg_gm_kvh]
    xor     edx, edx                    ; the attention layers' KV heads
.gh_kv:
    test    rcx, rcx
    jz      .gh_kv_done
    dec     rcx
    movzx   eax, byte [r8 + rcx]
    test    eax, eax
    jz      .gh_kv
    test    edx, edx
    jz      .gh_kv_set
    cmp     eax, edx
    jne     .gh_bad
.gh_kv_set:
    mov     edx, eax
    jmp     .gh_kv
.gh_kv_done:
    test    edx, edx
    jz      .gh_bad
    mov     [rel gg_val + 6*8], rdx
    cmp     qword [rel gg_nemo], 0
    je      .gh_ok
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: the experts' shape (nemoe.inc
    jne     .gh_nm                      ; limits); widths a multiple of 32 (Q8_0 rows)
    mov     rax, [rel gg_ghexp]
    mov     rcx, [rel gg_ghx]           ; experts, used
    lea     rdx, [rax - 1]
    cmp     rdx, NME_MAX_E
    jae     .nme_bad
    lea     rdx, [rcx - 1]
    cmp     rdx, NME_MAX_K
    jae     .nme_bad
    cmp     rcx, rax
    ja      .nme_bad
    mov     rax, [rel gg_ghx + 8]       ; width
    test    rax, rax
    jz      .nme_bad
    test    eax, 31
    jnz     .nme_bad
    cmp     rax, NME_MAX_F
    ja      .nme_bad
    mov     rax, [rel gg_ghx + 16]      ; shared width
    test    rax, rax
    jz      .nme_bad
    test    eax, 31
    jnz     .nme_bad
    cmp     qword [rel gg_val + 3*8], NME_MAX_DIM
    ja      .nme_bad
.gh_nm:
%if GH_ON
    call    gg_nm_remap
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: hidden_dim is the shared
    jne     .gh_ok                      ; expert's width
    mov     rax, [rel gg_ghx + 16]
    mov     [rel gg_val + 4*8], rax
%endif
    jmp     .gh_ok
.nme_bad:
    FAIL    gg_e_nmmoe
.gh_bad:
    FAIL    gg_e_gh
.gh_ok:
%endif
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef QWEN35
; gg_alias9(rdi = name, rsi = length, rdx = prefix, rcx = other prefix: 9 bytes each)
; -> rax = the name, or, when it is the prefix, a dot and more, a copy in gg_name
; with the other prefix in front (names up to 63 bytes). Leaf; clobbers r8-r10.
gg_alias9:
    mov     rax, rdi
    cmp     rsi, 10
    jb      .ret
    cmp     rsi, 63
    ja      .ret
    cmp     byte [rdi + 9], '.'
    jne     .ret
    xor     r8d, r8d
.cmp:
    mov     r9b, [rdi + r8]
    cmp     r9b, [rdx + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, 9
    jb      .cmp
    lea     r10, [rel gg_name]
    xor     r8d, r8d
.cp:
    mov     r9b, [rdi + r8]
    cmp     r8d, 9
    jae     .put
    mov     r9b, [rcx + r8]
.put:
    mov     [r10 + r8], r9b
    inc     r8
    cmp     r8, rsi
    jb      .cp
    mov     byte [r10 + r8], 0
    mov     rax, r10
.ret:
    ret

; gg_alias_q3m(rdi = name, rsi = length) -> rax, rdx: a qwen3moe.* name as the same
; key under qwen35moe. (a copy in gg_name, names up to 63 bytes), else the name as it
; is.
; Leaf; clobbers rcx, r8-r11.
gg_alias_q3m:
    lea     r10, [rel gg_s_qwen3moe]
    lea     r11, [rel gg_s_qwen35moe]
    mov     ecx, 8                      ; the prefix's length, then the other's
    mov     r9d, 9
    jmp     gg_alias_pf
gg_alias_q4:                            ; (qwen4exp.* as qwen35moe.*: the same way)
    lea     r10, [rel gg_s_qwen4exp]
    lea     r11, [rel gg_s_qwen35moe]
    mov     ecx, 8
    mov     r9d, 9
    jmp     gg_alias_pf
gg_alias_pf:
    push    rbx
    mov     rax, rdi
    mov     rdx, rsi
    lea     r8, [rcx + 1]
    cmp     rsi, r8
    jb      .ret
    cmp     byte [rdi + rcx], '.'
    jne     .ret
    xor     r8d, r8d
.cmp:
    mov     bl, [rdi + r8]
    cmp     bl, [r10 + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, ecx
    jb      .cmp
    mov     r8, rsi
    sub     r8, rcx
    add     r8, r9
    cmp     r8, 63
    ja      .ret
    lea     r10, [rel gg_name]
    xor     r8d, r8d
.pf:
    mov     bl, [r11 + r8]
    mov     [r10 + r8], bl
    inc     r8d
    cmp     r8d, r9d
    jb      .pf
    lea     r11, [rdi + rcx]            ; the rest, from the dot
.rest:
    mov     bl, [r11]
    mov     [r10 + r8], bl
    inc     r11
    inc     r8
    inc     rcx
    cmp     rcx, rsi
    jb      .rest
    mov     byte [r10 + r8], 0
    mov     rax, r10
    mov     rdx, r8
.ret:
    pop     rbx
    ret

; gg_q4_check (gg_parse, after the keys): qwen4exp's own keys present and the
; shape qwen4.inc runs (aarch64/gguf.s gg_q4_check): 2..8 streams, a low rank of
; 32..4096 in blocks of 32, 1..16 indexer heads of 32..256 in blocks of 32, one
; compress ratio of 2 to 254 for the indexer's layers that divides top_k, n-grams
; of 2..8 with (ngram - 1) * heads_per_ngram <= 32 heads, a PLE conv kernel of 4, one
; PLE layer, a recurrent one; the layer types as full_attention_interval gives
; them, which attention.recurrent_layers has to agree with where a file has it
; (Qwen3.8-Flash-Next's have none), and attention.compress_ratios always. The MTP blocks (nextn_predict_layers) are not run: block_count becomes
; the trunk's. Clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
gg_q4_check:
    lea     r10, [rel g_q4k]
    mov     rax, [r10 + Q4K_HAVE*8]
    mov     edx, 0x0FBFF                ; every key but nextn_predict_layers (bit 10) and recurrent_layers (16)
    not     rax
    and     rdx, rax
    jnz     .keys
    mov     rax, [r10 + Q4K_HC*8]
    lea     rcx, [rax - 2]
    cmp     rcx, Q4_MAX_HC - 2
    ja      .shape
    mov     rax, [r10 + Q4K_LR*8]
    test    eax, 31
    jnz     .shape
    lea     rcx, [rax - 32]
    cmp     rcx, 4096 - 32
    ja      .shape
    mov     rax, [r10 + Q4K_IH*8]
    lea     rcx, [rax - 1]
    cmp     rcx, 15
    ja      .shape
    mov     rax, [r10 + Q4K_IKL*8]
    test    eax, 31
    jnz     .shape
    lea     rcx, [rax - 32]
    cmp     rcx, 256 - 32
    ja      .shape
    mov     r8, [r10 + Q4K_NG*8]
    lea     rcx, [r8 - 2]
    cmp     rcx, Q4_MAX_NG - 2
    ja      .shape
    lea     r9, [r8 - 1]
    imul    r9, [r10 + Q4K_PER*8]       ; PLE heads
    test    r9, r9
    jz      .shape
    cmp     r9, Q4_MAX_PH
    ja      .shape
    cmp     [r10 + Q4K_NOFF*8], r9
    jb      .shape
    cmp     [r10 + Q4K_NVOC*8], r9
    jb      .shape
    cmp     [r10 + Q4K_NMULT*8], r8
    jb      .shape
    xor     ecx, ecx                    ; each head: 0 < vocab, offset + vocab < 2^31
.head:
    mov     rax, [r10 + rcx*8 + Q4K_VOC*8]
    test    rax, rax
    jz      .shape
    add     rax, [r10 + rcx*8 + Q4K_OFF*8]
    jc      .shape
    shr     rax, 31
    jnz     .shape
    inc     ecx
    cmp     rcx, r9
    jb      .head
    cmp     qword [r10 + Q4K_PCK*8], 4
    jne     .shape
    cmp     qword [r10 + Q4K_NPL*8], 1
    jne     .shape
    ; the trunk: block_count less the MTP blocks; the layer types and compress ratios
    mov     r11, [rel gg_val + 1*8]
    sub     r11, [r10 + Q4K_NEXTN*8]
    jbe     .shape
    mov     [rel gg_val + 1*8], r11
    cmp     [r10 + Q4K_PLEL*8], r11
    jae     .shape
    mov     r8, [rel gg_q35 + 5*8]      ; full_attention_interval (0: 4)
    test    r8, r8
    jnz     .ival
    mov     r8d, 4
.ival:
    mov     r9, [r10 + Q4K_HAVE*8]
    shr     r9, KEY_Q4X_16 - KEY_Q4X
    and     r9d, 1                      ; 1: the file has the list
    jz      .no_list
    cmp     [r10 + Q4K_NREC*8], r11
    jb      .shape
.no_list:
    cmp     [r10 + Q4K_NCR*8], r11
    jb      .shape
    lea     rsi, [rel g_q4rec]
    lea     rdi, [rel g_q4cr]
    push    r9
    xor     r9d, r9d                    ; the indexer's compress ratio
    xor     ecx, ecx                    ; layer
.lay:
    lea     rax, [rcx + 1]
    xor     edx, edx
    div     r8                          ; (l + 1) % interval
    xor     eax, eax
    test    rdx, rdx
    setnz   al                          ; recurrent
    cmp     dword [rsp], 0
    jne     .listed
    mov     [rsi + rcx], al
.listed:
    cmp     [rsi + rcx], al
    jne     .layers
    movzx   edx, byte [rdi + rcx]
    test    eax, eax
    jz      .attn
    test    edx, edx                    ; a recurrent layer has no indexer
    jnz     .layers
    jmp     .lnext
.attn:
    test    edx, edx                    ; every attention layer has one, all with one ratio
    jz      .layers
    test    r9, r9
    jz      .cr_set
    cmp     rdx, r9
    jne     .shape
.cr_set:
    mov     r9, rdx
.lnext:
    inc     rcx
    cmp     rcx, r11
    jb      .lay
    pop     rax
    cmp     r9, 1
    jbe     .shape
    cmp     r9, Q4_CR_OVER              ; (255, and all that are larger)
    je      .shape
    mov     [r10 + Q4K_CR*8], r9
    mov     rax, [r10 + Q4K_TOPK*8]
    test    rax, rax
    jz      .shape
    xor     edx, edx
    div     r9
    test    rdx, rdx
    jnz     .shape
    mov     rax, [r10 + Q4K_PLEL*8]     ; the PLE layer: a recurrent one
    cmp     byte [rsi + rax], 0
    je      .shape
    ret
.keys:                                  ; rdx = those that aren't there: the first one is named
    bsf     rax, rdx
    add     rax, KEY_Q4X
    jmp     gg_fail_key
.layers:                                ; (gg_fail has its own stack)
    FAIL    gg_e_q4layers
.shape:
    FAIL    gg_e_q4shape
%endif

%if GH_ON
; gg_nm_file(edi = record of an engine layer, after gg_nm_remap) -> edi = the record
; the file's tensor had: its layer from gg_nm_map, in an FFN block attn_norm for
; ffn_norm, ffn_up for ffn_gate, and the shared expert's in a nemotron_h_moe file.
; The experts' records are the file's own. Clobbers rax, rcx, rdx.
gg_nm_file:
    cmp     edi, TN_EMB
    jae     .ret
    mov     eax, edi
    xor     edx, edx
    mov     ecx, TN_PER_LAYER
    div     ecx                         ; layer, kind
    xor     ecx, ecx                    ; the mixer's file layer, or the FFN block's
    cmp     edx, K_ROUTER
    je      .ffn
    cmp     edx, K_UP_EXPS
    je      .ffn
    cmp     edx, K_DOWN_EXPS
    je      .ffn
    cmp     edx, K_PROBS_B
    je      .ffn
    cmp     edx, K_FFN_NORM
    jne     .gate
    mov     edx, K_ATTN_NORM
    lea     rcx, [rel gg_nm_map]        ; (one block that is both, the guessing layer: its second norm)
    mov     ch, [rcx + rax*2 + 1]
    push    rdx
    lea     rdx, [rel gg_nm_map]
    cmp     ch, [rdx + rax*2]
    pop     rdx
    mov     ecx, K_POST_NORM
    cmove   edx, ecx
    mov     ecx, 0
    jmp     .ffn
.gate:
    cmp     edx, K_GATE
    jne     .up
    mov     edx, K_UP
.up:
    cmp     edx, K_UP
    jne     .down
    cmp     qword [rel gg_nemo], 2
    jne     .ffn
    mov     edx, K_UP_SHX
    jmp     .ffn
.down:
    cmp     edx, K_DOWN
    jne     .map
    cmp     qword [rel gg_nemo], 2
    jne     .ffn
    mov     edx, K_DN_SHX
.ffn:
    inc     ecx
.map:
    lea     rax, [rcx + rax*2]
    lea     rcx, [rel gg_nm_map]
    movzx   eax, byte [rcx + rax]
    imul    eax, eax, TN_PER_LAYER
    lea     edi, [rax + rdx]
.ret:
    ret

; gg_nm_remap: a nemotron_h file. A layer is attention (KV heads), FFN (a width)
; or Mamba-2 (neither); an FFN block joins the mixer before it as one engine
; layer (aarch64/gguf.s: gg_nm_map, mixer then FFN or 0xFF), every FFN block one
; width (gg_val + 4*8), a multiple of 32, with no gate. The tensor records and
; KV heads are rewritten in engine-layer order: the mixer's records, then the
; FFN block's attn_norm as ffn_norm, ffn_up as both gate and up (the engine
; reads one hidden-rows matrix, gg_walk writes it once) and ffn_down; a layer
; with no FFN block gets the first FFN block's records (gg_walk lays out their
; places and writes nothing there). gg_val + 1*8 becomes the engine's layers.
gg_nm_remap:
    push    rbx
    push    rbp
    push    r12
    mov     r8, [rel gg_gm_nff]         ; a width for every layer, before the list is walked
    cmp     r8, [rel gg_val + 1*8]
    jne     .bad
    call    gg_nm_guess
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: the shared expert's records
    jne     .shx_done                   ; in up's and down's places of its FFN block
    xor     edx, edx                    ; (the dense FFN's matrices below)
    lea     r11, [rel gg_gm_ffa]
.shx:
    mov     eax, [rel gg_nm_mtp]
    add     rax, r8
    cmp     rdx, rax
    jae     .shx_done
    cmp     dword [r11 + rdx*4], 0
    je      .shx_n
    imul    eax, edx, TN_PER_LAYER * TN_SIZE
    lea     rsi, [rel gg_tens]
    add     rsi, rax
    lea     rdi, [rsi + K_UP * TN_SIZE]
    add     rsi, K_UP_SHX * TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8        ; up_shexp, down_shexp -> up, down
    rep     movsq
.shx_n:
    inc     edx
    jmp     .shx
.shx_done:
    mov     r9, [rel gg_val + 4*8]      ; the width
    test    r9, r9
    jz      .bad
    test    r9d, 31
    jnz     .bad
    lea     r10, [rel gg_gm_kvh]
    lea     r11, [rel gg_gm_ffa]
    lea     rbx, [rel gg_nm_map]
    xor     ecx, ecx                    ; file layer
    xor     edx, edx                    ; engine layers
    mov     rsi, -1                     ; the engine layer that may take an FFN block
    mov     rdi, -1                     ; the first FFN block's file layer
.lp:
    cmp     rcx, r8
    jae     .walked
    mov     eax, [r11 + rcx*4]
    test    eax, eax
    jz      .mixer
    cmp     byte [r10 + rcx], 0         ; attention and an FFN width: not one block
    jne     .bad
    cmp     rax, r9
    jne     .bad
    test    rsi, rsi                    ; an FFN block with no mixer before it
    js      .bad
    imul    eax, ecx, TN_PER_LAYER * TN_SIZE ; a gate: not this FFN
    lea     r12, [rel gg_tens]
    cmp     qword [r12 + rax + K_GATE * TN_SIZE + TN_SEEN], 0
    jne     .bad
    mov     [rbx + rsi*2 + 1], cl
    mov     rsi, -1
    test    rdi, rdi
    jns     .next
    mov     rdi, rcx
    jmp     .next
.mixer:
    mov     [rbx + rdx*2], cl
    mov     byte [rbx + rdx*2 + 1], 0xFF
    mov     rsi, rdx
    inc     edx
.next:
    inc     ecx
    jmp     .lp
.walked:
    test    rdi, rdi
    js      .bad
    cmp     dword [rel gg_nm_mtp], 0    ; the guessing layer: one block with both, behind the trunk
    je      .trunk
    mov     [rbx + rdx*2], cl
    mov     [rbx + rdx*2 + 1], cl
    inc     edx
.trunk:
    mov     [rel gg_nmlayers], rdx
    mov     [rel gg_val + 1*8], rdx
    ; the first FFN block's records (a no-FFN layer's stand-ins), before any is moved
    imul    eax, edi, TN_PER_LAYER * TN_SIZE
    lea     rsi, [rel gg_tens]
    add     rsi, rax
    lea     rdi, [rel gg_nm_dummy]
    mov     ecx, TN_SIZE / 8
    push    rsi
    rep     movsq                       ; attn_norm (kind 0)
    mov     rsi, [rsp]
    add     rsi, K_UP * TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8        ; up, down (kinds 9, 10)
    rep     movsq
    pop     rsi
    xor     ebp, ebp                    ; engine layer
.mv:
    cmp     rbp, [rel gg_nmlayers]
    jae     .done
    movzx   eax, byte [rbx + rbp*2]     ; the mixer's file layer (>= rbp: in place)
    movzx   ecx, byte [r10 + rax]
    mov     [r10 + rbp], cl
    lea     r12, [rel gg_tens]
    imul    esi, eax, TN_PER_LAYER * TN_SIZE
    add     rsi, r12
    imul    edi, ebp, TN_PER_LAYER * TN_SIZE
    add     rdi, r12
    cmp     rsi, rdi
    je      .ffn
    mov     ecx, TN_PER_LAYER * TN_SIZE / 8
    rep     movsq
.ffn:
    imul    edi, ebp, TN_PER_LAYER * TN_SIZE
    add     rdi, r12                    ; the engine layer's records
    movzx   eax, byte [rbx + rbp*2 + 1]
    lea     rsi, [rel gg_nm_dummy]
    cmp     eax, 0xFF
    je      .stand
    imul    eax, eax, TN_PER_LAYER * TN_SIZE
    lea     rsi, [r12 + rax]            ; the FFN block's (a later file layer)
    push    rdi
    lea     rdi, [rel gg_nm_dummy + 3 * TN_SIZE] ; (a copy: attn_norm, up, down)
    mov     ecx, TN_SIZE / 8
    push    rsi
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, K_UP * TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8
    rep     movsq
    pop     rsi
    pop     rdi
    mov     al, [rbx + rbp*2 + 1]
    cmp     al, [rbx + rbp*2]
    jne     .two
    push    rdi
    add     rsi, K_POST_NORM * TN_SIZE  ; (both in one block: the norm before its experts has a name of its own)
    lea     rdi, [rel gg_nm_dummy + 3 * TN_SIZE]
    mov     ecx, TN_SIZE / 8
    rep     movsq
    pop     rdi
.two:
    lea     rsi, [rel gg_nm_dummy + 3 * TN_SIZE]
.stand:
    push    rdi
    push    rsi
    add     rdi, K_FFN_NORM * TN_SIZE
    mov     ecx, TN_SIZE / 8
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, TN_SIZE                ; up -> gate and up
    mov     rdi, [rsp + 8]
    add     rdi, K_GATE * TN_SIZE
    mov     ecx, TN_SIZE / 8
    rep     movsq
    mov     rsi, [rsp]
    add     rsi, TN_SIZE
    mov     ecx, 2 * TN_SIZE / 8        ; up, down
    rep     movsq
    pop     rsi
    pop     rdi
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: the router, exp_probs_b and
    jne     .mv_n                       ; the experts of the FFN block
    movzx   eax, byte [rbx + rbp*2 + 1]
    cmp     eax, 0xFF
    je      .mv_n
    imul    eax, eax, TN_PER_LAYER * TN_SIZE
    lea     rsi, [r12 + rax]
%macro NM_MV 1
    push    rdi
    push    rsi
    add     rdi, (%1) * TN_SIZE
    add     rsi, (%1) * TN_SIZE
    mov     ecx, TN_SIZE / 8
    rep     movsq
    pop     rsi
    pop     rdi
%endmacro
    NM_MV   K_GROUTER
    NM_MV   K_PROBS_B
    NM_MV   K_UEXPS
    NM_MV   K_DN_EXPS
.mv_n:
    inc     ebp
    jmp     .mv
.done:
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad:
    FAIL    gg_e_nm

; gg_nm_guess(r8 = the trunk's blocks): gg_nm_mtp = g_gg_mtp = 1 where a nemotron_h_moe file's guessing layer is wanted (g_gg_mtpw), is
; one block that attends as the trunk does, with its experts, and there is a place for it.  Its matrix alone says that the file
; has it; what else it lacks gg_tensor says.  Clobbers rax, rcx, rdx
gg_nm_guess:
    xor     ecx, ecx
    cmp     dword [rel g_gg_mtpw], 0
    je      .set
    cmp     qword [rel gg_nemo], 2
    jne     .set
    cmp     qword [rel gg_ghx + 5*8], 1
    jne     .set
    cmp     r8, MODEL_MAX_LAYERS - 1
    ja      .set
    imul    eax, r8d, TN_PER_LAYER * TN_SIZE
    lea     rdx, [rel gg_tens]
    cmp     qword [rdx + rax + K_NXEH * TN_SIZE + TN_SEEN], 0
    je      .set
    lea     rdx, [rel gg_gm_kvh]
    movzx   eax, byte [rdx + r8]
    cmp     rax, [rel gg_val + 6*8]
    jne     .set
    lea     rdx, [rel gg_gm_ffa]
    mov     eax, [rdx + r8*4]
    cmp     rax, [rel gg_val + 4*8]
    jne     .set
    inc     ecx
.set:
    mov     [rel gg_nm_mtp], ecx
    mov     [rel g_gg_mtp], ecx
    ret

; gg_alias_nm(rdi = name, rsi = length) -> rax, rdx: a nemotron_h.* or nemotron_h_moe.*
; name as the same key under granitehybrid. (a copy in gg_name, names up to 63
; bytes), else the name as it is (aarch64/gguf.s gg_alias_nm). Leaf; clobbers r8-r11.
gg_alias_nm:
    mov     rax, rdi
    mov     rdx, rsi
    lea     r10, [rel gg_s_nemoh]
    mov     r11d, 15                    ; "nemotron_h_moe."
    cmp     rsi, r11
    jbe     .short
    xor     r8d, r8d
.c15:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .short
    inc     r8d
    cmp     r8d, r11d
    jb      .c15
    dec     r11d                        ; (its dot)
    jmp     .to
.short:
    mov     r11d, 10                    ; "nemotron_h", then a dot
    cmp     rsi, 11
    jbe     .ret
    xor     r8d, r8d
.c10:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, r11d
    jb      .c10
    cmp     byte [rdi + r11], '.'
    jne     .ret
.to:
    lea     r10, [rel gg_s_graniteh]
    mov     r8d, 13
    jmp     gg_alias_to
.ret:
    ret
%endif

%ifndef QWEN35
; gg_alias_mu(rdi = name, rsi = length) -> rax, rdx: a muse-glimmer.* name as the
; same key under gemma4., as gg_alias_nm. Leaf; clobbers r8-r11.
gg_alias_mu:
    mov     rax, rdi
    mov     rdx, rsi
    cmp     rsi, 13
    jbe     .ret
    lea     r10, [rel gg_s_muse]        ; "muse-glimmer."
    xor     r8d, r8d
.c:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, 13
    jb      .c
    mov     r11d, 12
    lea     r10, [rel gg_s_gemma4]
    mov     r8d, 6
    jmp     gg_alias_to
.ret:
    ret

; gg_alias_ds(rdi = name, rsi = length) -> rax, rdx: a deepseek41.* name as the same
; key under gpt-oss. Leaf; clobbers r8-r11.
gg_alias_ds:
    mov     rax, rdi
    mov     rdx, rsi
    cmp     rsi, 11
    jbe     .ret
    lea     r10, [rel gg_s_deepseek41]  ; "deepseek41."
    xor     r8d, r8d
.c:
    mov     r9b, [rdi + r8]
    cmp     r9b, [r10 + r8]
    jne     .ret
    inc     r8d
    cmp     r8d, 11
    jb      .c
    mov     r11d, 10
    lea     r10, [rel gg_s_gptoss]
    mov     r8d, 7
    jmp     gg_alias_to
.ret:
    ret

; gg_alias_to(rdi = name, rsi = length, r11 = where its first dot is, r10, r8 = another
; prefix and its length) -> rax, rdx: that prefix and the name from its dot on, in
; gg_name; the name as it is where that is longer than 63 bytes (rax, rdx hold
; it already). Leaf; clobbers r8-r11.
gg_alias_to:
    mov     r9, rsi
    sub     r9, r11                     ; the rest from the dot on
    add     r9, r8
    cmp     r9, 63
    ja      .ret
    push    rsi
    push    rdi
    push    rcx
    mov     rdx, r9
    mov     rcx, r8
    mov     rsi, r10
    lea     r10, [rel gg_name]
    mov     rdi, r10
    rep     movsb
    mov     rcx, rdx
    sub     rcx, r8
    mov     rsi, [rsp + 8]
    add     rsi, r11
    rep     movsb
    mov     byte [rdi], 0
    pop     rcx
    pop     rdi
    pop     rsi
    mov     rax, r10
.ret:
    ret
%endif

; gg_fail_key(rax = key index): "error: GGUF metadata key NAME is missing or has an unexpected type"
gg_fail_key:
    lea     rcx, [rel gg_keys]
    shl     rax, 4
    add     rcx, rax
    push    qword [rcx + 8]
    push    qword [rcx]
    call    gg_mb_start
    lea     rsi, [rel gg_m_key1]
    call    gg_mb_cstr
    pop     rsi
    pop     rdx
    mov     rcx, [rel gg_fam]           ; a key of the family: under the file's own prefix
    test    rcx, rcx
    jz      .name
    mov     eax, [rsi]
    cmp     eax, "gene"                 ; (general.*, tokenizer.*: as they are)
    je      .name
    cmp     eax, "toke"
    je      .name
.dot:
    cmp     byte [rsi], '.'
    je      .prefix
    inc     rsi
    dec     rdx
    jmp     .dot
.prefix:
    push    rsi
    push    rdx
    mov     rsi, [rcx + FAM_NAME]
    mov     rdx, [rcx + FAM_LEN]
    call    gg_mb_mem
    pop     rdx
    pop     rsi
.name:
    call    gg_mb_mem
    lea     rsi, [rel gg_m_key2]
    lea     rax, [rel gg_m_key3]        ; (its type is right: gg_ds_key)
    cmp     dword [rel gg_badval], 0
    cmovne  rsi, rax
    call    gg_mb_cstr
    call    gg_mb_end
    jmp     gg_fail

; ----------------------------------------------------------------------------
; gg_classify(rdi = name, rsi = length) -> rax = index of the tensor's record,
; or -1 for a tensor the engine does not read.
; ----------------------------------------------------------------------------
gg_classify:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, rdi
    mov     rbp, rsi
    lea     rdx, [rel gg_n_emb]
    mov     ecx, gg_n_emb_e - gg_n_emb
    call    gg_eq
    mov     r12d, TN_EMB
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_onorm]
    mov     ecx, gg_n_onorm_e - gg_n_onorm
    call    gg_eq
    mov     r12d, TN_ONORM
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_output]
    mov     ecx, gg_n_output_e - gg_n_output
    call    gg_eq
    test    eax, eax
    jz      .ropef
    mov     r12d, TN_OUT                ; an untied LM head
    jmp     .ret
.ropef:
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ropef]
    mov     ecx, gg_n_ropef_e - gg_n_ropef
    call    gg_eq
    mov     r12d, TN_ROPEF
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ropes]
    mov     ecx, gg_n_ropes_e - gg_n_ropes
    call    gg_eq
    mov     r12d, TN_ROPES
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ropel]
    mov     ecx, gg_n_ropel_e - gg_n_ropel
    call    gg_eq
    mov     r12d, TN_ROPEL
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ple]
    mov     ecx, gg_n_ple_e - gg_n_ple
    call    gg_eq
    mov     r12d, TN_PLE
    test    eax, eax
    jnz     .ret
%if ARCH_GG
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_plep]
    mov     ecx, gg_n_plep_e - gg_n_plep
    call    gg_eq
    mov     r12d, TN_PLEP
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_plen]
    mov     ecx, gg_n_plen_e - gg_n_plen
    call    gg_eq
    mov     r12d, TN_PLEN
    test    eax, eax
    jnz     .ret
%ifndef QWEN35
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_iken]
    mov     ecx, gg_n_iken_e - gg_n_iken
    call    gg_eq
    mov     r12d, TN_IKEN
    test    eax, eax
    jnz     .ret
    mov     rdi, rbx
    mov     rsi, rbp
    lea     rdx, [rel gg_n_ikoq]
    mov     ecx, gg_n_ikoq_e - gg_n_ikoq
    call    gg_eq
    mov     r12d, TN_IKOQ
    test    eax, eax
    jnz     .ret
%endif
%endif
%ifdef QWEN35
    lea     r13, [rel gg_q4names]       ; qwen4exp's global tensors
.q4n:
    mov     rdx, [r13]
    test    rdx, rdx
    jz      .blk
    mov     rcx, [r13 + 8]
    mov     rdi, rbx
    mov     rsi, rbp
    call    gg_eq
    mov     r12d, [r13 + 16]
    test    eax, eax
    jnz     .ret
    add     r13, 24
    jmp     .q4n
%endif
.blk:
    mov     r12, -1
    cmp     rbp, 6                      ; "blk.N.x"
    jb      .ret
    cmp     dword [rbx], 0x2e6b6c62     ; "blk."
    jne     .ret
    lea     rsi, [rbx + 4]              ; digits
    lea     rdi, [rbx + rbp]            ; end
    xor     r13d, r13d                  ; layer
    xor     ecx, ecx                    ; digits seen
.dig:
    cmp     rsi, rdi
    jae     .ret
    movzx   eax, byte [rsi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .dig_done
    test    ecx, ecx                    ; "00", "01": no layer (the GPU engines look for "0", "1")
    jz      .dig_first
    test    r13d, r13d
    jz      .ret
.dig_first:
    imul    r13d, r13d, 10
    add     r13d, eax
    inc     ecx
    inc     rsi
    cmp     r13d, MODEL_MAX_LAYERS
    jae     .ret
    jmp     .dig
.dig_done:
    test    ecx, ecx
    jz      .ret
    cmp     byte [rsi], '.'
    jne     .ret
    inc     rsi                         ; suffix
    mov     rbx, rsi
    sub     rdi, rsi
    mov     rbp, rdi
    xor     r14d, r14d                  ; kind
.sfx:
    lea     rax, [rel gg_suffixes]
    mov     rdx, [rax + r14*8]
    test    rdx, rdx
    jz      .ret
    mov     rcx, [rax + r14*8 + 8]
    mov     rdi, rbx
    mov     rsi, rbp
    call    gg_eq
    test    eax, eax
    jnz     .sfx_ok
    add     r14d, 2
    jmp     .sfx
.sfx_ok:
    shr     r14d, 1
    imul    r12d, r13d, TN_PER_LAYER
    add     r12d, r14d
.ret:
    mov     rax, r12
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_tname(edi = record) -> rsi = the tensor's name, rdx = its length (gg_name)
gg_tname:
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: the file's layer and tensor
    je      .file
    call    gg_nm_file
.file:
%endif
    lea     rsi, [rel gg_n_emb]
    mov     edx, gg_n_emb_e - gg_n_emb
    cmp     edi, TN_EMB
    je      .ret
    lea     rsi, [rel gg_n_onorm]
    mov     edx, gg_n_onorm_e - gg_n_onorm
    cmp     edi, TN_ONORM
    je      .ret
    lea     rsi, [rel gg_n_output]
    mov     edx, gg_n_output_e - gg_n_output
    cmp     edi, TN_OUT
    je      .ret
    lea     rsi, [rel gg_n_ropef]
    mov     edx, gg_n_ropef_e - gg_n_ropef
    cmp     edi, TN_ROPEF
    je      .ret
    lea     rsi, [rel gg_n_ropes]
    mov     edx, gg_n_ropes_e - gg_n_ropes
    cmp     edi, TN_ROPES
    je      .ret
    lea     rsi, [rel gg_n_ropel]
    mov     edx, gg_n_ropel_e - gg_n_ropel
    cmp     edi, TN_ROPEL
    je      .ret
    lea     rsi, [rel gg_n_ple]
    mov     edx, gg_n_ple_e - gg_n_ple
    cmp     edi, TN_PLE
    je      .ret
    lea     rsi, [rel gg_n_plep]
    mov     edx, gg_n_plep_e - gg_n_plep
    cmp     edi, TN_PLEP
    je      .ret
    lea     rsi, [rel gg_n_plen]
    mov     edx, gg_n_plen_e - gg_n_plen
    cmp     edi, TN_PLEN
    je      .ret
%ifndef QWEN35
    lea     rsi, [rel gg_n_iken]
    mov     edx, gg_n_iken_e - gg_n_iken
    cmp     edi, TN_IKEN
    je      .ret
    lea     rsi, [rel gg_n_ikoq]
    mov     edx, gg_n_ikoq_e - gg_n_ikoq
    cmp     edi, TN_IKOQ
    je      .ret
%endif
%ifdef QWEN35
    lea     rax, [rel gg_q4names]       ; qwen4exp's global tensors
.q4n:
    mov     rsi, [rax]
    test    rsi, rsi
    jz      .q4n_done
    mov     rdx, [rax + 8]
    cmp     edi, [rax + 16]
    je      .ret
    add     rax, 24
    jmp     .q4n
.q4n_done:
%endif
    mov     eax, edi
    xor     edx, edx
    mov     ecx, TN_PER_LAYER
    div     ecx                         ; eax = layer, edx = kind
%ifdef QWEN35
    lea     r8, [rel gg_joins]          ; half of a tensor that the file has in one piece: that one's name
.join:
    mov     r9d, [r8]
    test    r9d, r9d
    js      .own
    cmp     edx, [r8 + 4]
    je      .half
    cmp     edx, [r8 + 8]
    je      .half
    add     r8, 16
    jmp     .join
.half:
    imul    r10d, eax, TN_PER_LAYER
    add     r10d, r9d
    imul    r10, r10, TN_SIZE
    lea     r11, [rel gg_tens]
    cmp     qword [r11 + r10 + TN_D0], 0
    cmovne  edx, r9d
.own:
%else
    cmp     qword [rel gg_arch], GA_PHI3 ; phi3's files have attn_qkv, and ffn_gate's rows in ffn_up (gg_phi3)
    jne     .own
    mov     ecx, K_QKV
    cmp     edx, K_Q
    cmove   edx, ecx
    cmp     edx, K_K
    cmove   edx, ecx
    cmp     edx, K_V
    cmove   edx, ecx
    mov     ecx, K_UP
    cmp     edx, K_GATE
    cmove   edx, ecx
.own:
%endif
    push    rdx
    lea     rdi, [rel gg_name]
    mov     dword [rdi], 0x2e6b6c62     ; "blk."
    add     rdi, 4
    mov     ecx, 10
    xor     edx, edx
    div     ecx                         ; eax = layer / 10, edx = last digit
    mov     r8d, edx
    xor     edx, edx
    div     ecx                         ; eax = hundreds, edx = tens
    test    eax, eax
    jz      .no100
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    jmp     .tens
.no100:
    test    edx, edx
    jz      .ones
.tens:
    add     dl, '0'
    mov     [rdi], dl
    inc     rdi
.ones:
    add     r8b, '0'
    mov     [rdi], r8b
    mov     byte [rdi + 1], '.'
    add     rdi, 2
    pop     rdx
    lea     rax, [rel gg_suffixes]
    shl     edx, 4
    mov     rsi, [rax + rdx]
    mov     rcx, [rax + rdx + 8]
    rep     movsb
    lea     rsi, [rel gg_name]
    mov     rdx, rdi
    sub     rdx, rsi
.ret:
    ret

; ----------------------------------------------------------------------------
; gg_tensor(edi = record, esi = type wanted (-1: a matrix of any type the
; loader converts), rdx = first dimension (weights per row), rcx = second
; (rows; 0: a vector)) -> rax = address of the tensor's data; the record's
; TN_AT, TN_BYTES and TN_SRS (bytes of a row in the file) are set. Fails with a line
; naming the tensor if it is missing, of another type or shape, or not inside
; the file. The order and lines of aarch64/gguf.s gg_tensor.
; ----------------------------------------------------------------------------
gg_tensor:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    imul    r12, rbx, TN_SIZE
    lea     rax, [rel gg_tens]
    add     r12, rax                    ; the record
    mov     r13, rdx                    ; K
    mov     r14, rcx                    ; M
    lea     rbp, [rel gg_m_missing]
    cmp     qword [r12 + TN_SEEN], 0
    je      .named
    mov     rax, [r12 + TN_TYPE]
    cmp     esi, -1
    je      .matrix
    cmp     rax, rsi
    jne     .type
    cmp     esi, GT_F16                 ; F16 (qwen4exp's ple_conv1d): 2 bytes a weight
    jne     .mx
    lea     r9, [r13*2]
    mov     r8, r9
    imul    r8, r14
    jmp     .shape
.mx:
    cmp     esi, GT_BF16                ; BF16 (Inkling 2's small matrices)
    jne     .nv
    lea     r9, [r13*2]
    mov     r8, r9
    imul    r8, r14
    jmp     .shape
.nv:
    cmp     esi, GT_NVFP4               ; NVFP4 (its experts): 36 bytes per 64
    jne     .mxf
    test    r13d, 63
    jnz     .type
    mov     r9, r13
    shr     r9, 6
    imul    r9, r9, 36
    mov     r8, r9
    imul    r8, r14
    jmp     .shape
.mxf:
    cmp     esi, GT_MXFP4               ; MXFP4 (gpt-oss's experts): 17 bytes per 32
    jne     .f32
    test    r13d, 31
    jnz     .type
    mov     r9, r13
    shr     r9, 5
    imul    r9, r9, 17
    mov     r8, r9
    imul    r8, r14
    jmp     .shape
.f32:
    lea     r8, [r13*4]                 ; F32 vector / matrix: 4 bytes a weight
    mov     r9, r8                      ; bytes of a row
    test    r14, r14
    jz      .shape
    imul    r8, r14
    jmp     .shape
.matrix:
    lea     rbp, [rel gg_m_wide]        ; its rows go through buffers: none is longer than what each of those takes, also
    cmp     r13, MODEL_MAX_K            ; where the length is a product of two of the file's numbers (Gemma's per-layer
    ja      .named                      ; embeddings, Qwen4's streams)
    lea     rcx, [rel gg_fmt]
.fmt:
    movzx   edx, byte [rcx]
    cmp     edx, 0xFF
    je      .type
    cmp     rdx, rax
    je      .fmt_ok
    add     rcx, 4
    jmp     .fmt
.fmt_ok:
    movzx   r8d, byte [rcx + 1]         ; bytes of a block
    movzx   r9d, word [rcx + 2]         ; weights in a block
    mov     rax, r13
    xor     edx, edx
    div     r9
    test    rdx, rdx
    jnz     .type
    imul    rax, r8
    mov     r9, rax                     ; bytes of a row
    imul    rax, r14
    mov     r8, rax                     ; bytes
.shape:
    lea     rbp, [rel gg_m_shape]
    cmp     [r12 + TN_D0], r13
    jne     .named
%if GG_D2
    mov     rax, [rel gg_d2]            ; a stack of gg_d2 matrices: [K, M / gg_d2, gg_d2]
    cmp     rax, 1                      ; (a stack of one is a matrix: .dims leaves out the last 1)
    jbe     .shape2
    cmp     qword [r12 + TN_SEEN], 4
    jne     .named
    cmp     [r12 + TN_D2], rax
    jne     .named
    mov     rax, [r12 + TN_D1]
    mul     qword [rel gg_d2]
    jc      .named
    cmp     rax, r14
    jne     .named
    jmp     .place
.shape2:
%endif
    mov     eax, 2                      ; (a matrix of one row has one dimension, too)
    cmp     r14, 1
    jbe     .nd
    inc     eax
.nd:
    cmp     [r12 + TN_SEEN], rax
    jne     .named
    cmp     r14, 1
    jbe     .place
    cmp     [r12 + TN_D1], r14
    jne     .named
.place:
    mov     rax, [r12 + TN_OFF]         ; (inside the file with all its bytes: the gate)
    mov     [r12 + TN_AT], rax
    mov     [r12 + TN_BYTES], r8
    mov     [r12 + TN_SRS], r9
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.range:
    FAIL    gg_e_range
.type:
    ; "error: GGUF tensor NAME has type T, which is not supported"
    call    gg_mb_start
    lea     rsi, [rel gg_m_tensor]
    call    gg_mb_cstr
    mov     edi, ebx
    call    gg_tname
    call    gg_mb_mem
    lea     rsi, [rel gg_m_type]
    call    gg_mb_cstr
    mov     rax, [r12 + TN_TYPE]
    lea     rsi, [rel gg_type_names]
.tn_lp:
    movzx   ecx, byte [rsi]
    cmp     ecx, 0xFF
    je      .tn_num
    inc     rsi
    cmp     rcx, rax
    je      .tn_found
.tn_skip:
    cmp     byte [rsi], 0
    lea     rsi, [rsi + 1]
    jne     .tn_skip
    jmp     .tn_lp
.tn_found:
    call    gg_mb_cstr
    jmp     .tn_end
.tn_num:                                ; a type without a name here: its number
    lea     rsi, [rel gg_name + 63]
    mov     byte [rsi], 0
    mov     ecx, 10
.num:
    xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .num
    call    gg_mb_cstr
.tn_end:
    lea     rsi, [rel gg_m_type2]
    call    gg_mb_cstr
    mov     rax, [rel gg_mbp]           ; (gg_m_type2 holds the newline)
    mov     byte [rax], 0
    lea     rax, [rel gg_msg]
    jmp     gg_fail
.named:
    call    gg_mb_start
    lea     rsi, [rel gg_m_tensor]
    call    gg_mb_cstr
    mov     edi, ebx
    call    gg_tname
    call    gg_mb_mem
    mov     rsi, rbp
    call    gg_mb_cstr
    call    gg_mb_end
    jmp     gg_fail

%ifndef GG_TOK_ONLY
; gg_table() -> rax = where the model's own file has the table of n-gram rows (Qwen4, DeepSeek V4.1), 0: it isn't in
; it; rdx = its tensor record. After a load. Leaf.
global gg_table
gg_table:
%ifdef QWEN35
    mov     rcx, [rel gg_q4x]
%else
    mov     rcx, [rel gg_ds]
%endif
    xor     eax, eax
    test    rcx, rcx
    jz      .ret
    lea     rdx, [rel gg_tens + TN_PLE * TN_SIZE]
    cmp     qword [rdx + TN_SEEN], 3
    jne     .ret
    mov     rax, [rdx + TN_OFF]
.ret:
    ret
%endif

; gg_rec(edi = record) -> rax = its address. Leaf.
gg_rec:
    imul    eax, edi, TN_SIZE
    lea     rcx, [rel gg_tens]
    add     rax, rcx
    ret

; ----------------------------------------------------------------------------
; gg_header -> eax = 0, or 1: the image is the header alone (dimensions the
; engine refuses, or a file for the other build: model_init says which).
; The .asmbin header of the model in gg_hdr (offsets come with the layout).
; ----------------------------------------------------------------------------
gg_header:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     dword [rbx + GH_MAGIC], ASMBIN_MAGIC
    mov     dword [rbx + GH_VERSION], 2
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2 without key_length: dim / heads
    jb      .hd_ok
    bt      qword [rel gg_have], 7
    jc      .hd_ok
    mov     rcx, [rel gg_val + 5*8]
    test    rcx, rcx
    jz      .hd_ok                      ; (the zero check below says so)
    mov     rax, [rel gg_val + 3*8]
    xor     edx, edx
    div     rcx
    mov     [rel gg_val + 7*8], rax
.hd_ok:
    lea     rsi, [rel gg_hdr_fields]    ; dim, hidden, layers, heads, kv heads, head dim
    lea     rdi, [rbx + GH_DIM]
    mov     ecx, 6
.fields:
    movzx   eax, byte [rsi]
    lea     rdx, [rel gg_val]
    mov     rax, [rdx + rax*8]
    mov     rdx, rax
    shr     rdx, 31
    jnz     gg_fail_meta
    mov     [rdi], eax
    inc     rsi
    add     rdi, 4
    dec     ecx
    jnz     .fields
    mov     rax, [rel gg_tok_n]
    mov     [rbx + GH_VOCAB], eax
    mov     rax, [rel gg_val + 2*8]     ; the file's context, at most 2^20
    mov     ecx, 1 << 20
    cmp     rax, rcx
    cmova   rax, rcx
%if LR_ON
    cmp     qword [rel gg_tens + TN_ROPEL * TN_SIZE + TN_SEEN], 0
    jne     .octx                       ; phi3: with LongRoPE's long factors all of the file's context (longrope.inc), without
%endif                                  ; them never past the original one
    mov     rcx, [rel gg_p3 + 16]
    test    rcx, rcx
    jz      .octx
    cmp     rax, rcx
    cmova   rax, rcx
.octx:
    mov     [rbx + GH_MAX_SEQ], eax
    mov     rax, [rel gg_val + 8*8]
%if ARCH_GG
    mov     [rel gg_gh_eps], rax        ; (the file's: a Mamba-2 layer's gated norm)
    cmp     qword [rel gg_arch], GA_GRANITE
    je      .eps_g
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .eps_ok
    cmp     qword [rel gg_nemo], 0      ; (nemotron_h: no scales)
    jne     .eps_ok
.eps_g:
    call    gg_granite                  ; eps / residual_scale^2
.eps_ok:
%endif
    mov     [rbx + GH_EPS], eax
    mov     rax, [rel gg_val + 9*8]
    mov     [rbx + GH_THETA], eax
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: the sliding-window layers' shape
    jne     .not_gm                     ; in the header, the global layers' apart
    call    gg_header_gm
.not_gm:
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: the shape gptoss.inc runs
    jne     .not_go
    lea     rax, [rel gg_header_go]
    lea     rcx, [rel gg_ds_shape]
    cmp     qword [rel gg_ds], 0
    cmovne  rax, rcx
    call    rax
.not_go:
    cmp     qword [rel gg_arch], GA_INKLING ; inkling2_loop: the shape inkling.inc runs
    jne     .not_ik
    call    gg_header_ik
.not_ik:
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: the Mamba-2 shape
    jne     .not_gh
    call    gg_header_gh
.not_gh:
%endif
    mov     dword [rbx + GH_EOS_1], TOK_IM_END
    mov     dword [rbx + GH_EOS_2], TOK_ENDOFTEXT
    mov     dword [rbx + GH_HT_MASK], MODEL_HT_MASK
    mov     dword [rbx + GH_FLAGS], HDR_FLAG_TIED_EMB | HDR_FLAG_QK_NORM | HDR_FLAG_FP16_SCALES
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2: the end-of-turn ids come from
    jb      .not_fam                    ; the template (gg_tpl_compile)
    mov     dword [rbx + GH_EOS_1], 0
    mov     dword [rbx + GH_EOS_2], 0
.not_fam:
    cmp     qword [rel gg_arch], GA_QWEN35
    jne     .sane

    ; ---- Qwen3.5: version 3 with a layer table (scripts/ASMBIN_V3.md) ----
    mov     dword [rbx + GH_VERSION], 3
    mov     qword [rbx + GH_TABLE], 256
    lea     rsi, [rel gg_spec]          ; template ids: where the file has the texts
    xor     ecx, ecx
.spec:
    mov     rax, [rsi + rcx*8]
    test    rax, rax
    jz      .spec_bad
    dec     eax
    mov     [rbx + GH_TOKS + rcx*4], eax
    inc     ecx
    cmp     ecx, 9
    jb      .spec
    mov     rax, [rel gg_limit]         ; ids from the first trailing UNUSED entry on are never picked
    mov     [rbx + GH_LIMIT], eax
    mov     eax, [rbx + GH_TOKS + 2*4]
    mov     [rbx + GH_EOS_1], eax
    mov     eax, [rbx + GH_TOKS]
    mov     [rbx + GH_EOS_2], eax
%ifdef QWEN35
    ; Gated DeltaNet: key heads (ssm.group_count), value heads (ssm.time_step_rank).
    ; With fewer key heads than value heads the file has llama.cpp's tiled value-head
    ; order (value head h reads key head h % Hk: q35_tiled, as aarch64/gguf.s sets
    ; CTX_LIN_TILED); model_check wants a whole number of value heads per key head.
    mov     rax, [rel gg_q35 + 2*8]     ; group_count: key heads
    mov     rcx, [rel gg_q35 + 3*8]     ; time_step_rank: value heads
    xor     edx, edx
    cmp     rax, rcx
    setb    dl
    mov     r8, [rel gg_next]           ; (qwen3next files keep the Hugging Face order,
    or      r8, [rel gg_q3m]            ; and their pre-tokenizer is Qwen3's; qwen3moe's too)
    jz      .hdr_tiled
    xor     edx, edx
    mov     qword [rel pt_nomarks], 1
.hdr_tiled:
    mov     [rel q35_tiled], edx
    cmp     qword [rel gg_moe], 0       ; qwen35moe: the experts' shape (gg_parse checked it)
    je      .hdr_nmoe
    mov     rdx, [rel gg_moev]
    mov     [rel q35_moe_e], edx
    mov     rdx, [rel gg_moev + 8]
    mov     [rel q35_moe_k], edx
    mov     rdx, [rel gg_moev + 16]
    mov     [rel q35_moe_f], edx
    mov     rdx, [rel gg_q3m]           ; qwen3moe: no shared expert
    mov     [rel q35_moe_nosh], edx
.hdr_nmoe:
%else
    mov     rax, [rel gg_q35 + 3*8]     ; time_step_rank: key heads
    mov     rcx, [rel gg_q35 + 2*8]     ; group_count: value heads
    cmp     rax, rcx                    ; grouped key heads: GGUF tensor order not verified yet
    jne     .lingroup
%endif
    mov     [rbx + GH_LIN_KH], eax
    mov     [rbx + GH_LIN_VH], ecx
    test    eax, eax                    ; a whole number of value heads per key head
    jz      .lin
    push    rax
    push    rcx
    mov     eax, ecx
    xor     edx, edx
    div     dword [rsp + 8]
    pop     rcx
    pop     rax
    test    edx, edx
    jnz     .lin
    mov     rax, [rel gg_q35 + 1*8]     ; state_size
    mov     [rbx + GH_LIN_KD], eax
    test    rcx, rcx
    jz      .lin
    mov     rax, [rel gg_q35 + 4*8]     ; inner_size / value heads
    xor     edx, edx
    div     rcx
    test    rdx, rdx
    jnz     .lin
    mov     [rbx + GH_LIN_VD], eax
    mov     rax, [rel gg_q35]
    mov     [rbx + GH_CONV_K], eax
    mov     rax, [rel gg_q35 + 6*8]
    mov     [rbx + GH_ROT], eax
    mov     dword [rbx + GH_FLAGS2], GG_FLAGS2
%ifdef QWEN35
    cmp     qword [rel gg_next], 0      ; qwen3next: its template opens no think block
    je      .flags2
    or      dword [rbx + GH_FLAGS2], HDR_FLAG2_NO_THINK
.flags2:
    mov     eax, [rel gg_tplf2]         ; a template that writes more
    or      [rbx + GH_FLAGS2], eax
    cmp     qword [rel gg_q3m], 0       ; qwen3moe: no output gate; Qwen3's template
    je      .flags2_q3m                 ; (--think appends nothing)
    or      eax, HDR_FLAG2_NORMS_1PW_BAKED | HDR_FLAG2_THINK_Q3
    mov     [rbx + GH_FLAGS2], eax
.flags2_q3m:
%endif
    mov     rcx, [rel gg_q35 + 5*8]     ; full_attention_interval
    test    rcx, rcx
    jz      .lin
    ; shapes the image's sizes rest on: what model_check would refuse with this line
    mov     eax, [rbx + GH_LIN_VH]
    dec     eax
    cmp     eax, 64 - 1
    ja      .lin
    cmp     dword [rbx + GH_LIN_KD], LIN_DIM_V
    jne     .lin
    cmp     dword [rbx + GH_LIN_VD], LIN_DIM_V
    jne     .lin
    cmp     dword [rbx + GH_CONV_K], LIN_CONV_V
    jne     .lin
    mov     r8d, [rbx + GH_LAYERS]
    cmp     r8d, MODEL_MAX_LAYERS       ; (too many: model_check says so)
    ja      .sane
    xor     r9d, r9d                    ; layer
    xor     r10d, r10d                  ; layer type mask
    lea     r11, [rel gg_tab]
.ltype:
    cmp     r9d, r8d
    jae     .ltype_done
    lea     eax, [r9 + 1]               ; full attention when l + 1 is a multiple of the interval
    xor     edx, edx
    div     rcx
    xor     eax, eax
    test    rdx, rdx
    setnz   al
    mov     [r11], eax
    jz      .ltype_full
    bts     r10, r9
.ltype_full:
    add     r11, GG_DESC
    inc     r9d
    jmp     .ltype
.ltype_done:
    mov     [rbx + GH_TYPE_MASK], r10
%ifdef QWEN35                           ; (every layer of the other build's families attends: the interval is 1)
    test    r8d, r8d                    ; (no layers: model_check says so)
    jz      .sane
    cmp     r8, rcx                     ; layer interval - 1 is the first that attends
    jae     .sane
    FAIL    gg_e_alllin
%endif

.sane:
    ; dimensions model_check refuses before it looks at any table: the image is
    ; the header alone, and model_init prints model_check's line
    xor     ecx, ecx
.zero:
    cmp     dword [rbx + GH_DIM + rcx*4], 0
    je      .hdr_only
    inc     ecx
    cmp     ecx, 8
    jb      .zero
    cmp     dword [rbx + GH_LAYERS], MODEL_MAX_LAYERS
    ja      .hdr_only
    mov     eax, [rbx + GH_DIM]
    or      eax, [rbx + GH_HIDDEN]
    or      eax, [rbx + GH_HEAD_DIM]
    test    eax, 31
    jnz     .hdr_only
    mov     eax, [rbx + GH_HEADS]
    xor     edx, edx
    div     dword [rbx + GH_KV_HEADS]
    test    edx, edx
    jnz     .hdr_only
    cmp     dword [rbx + GH_DIM], MODEL_MAX_K
    ja      .hdr_only
    cmp     dword [rbx + GH_HIDDEN], MODEL_MAX_K
    ja      .hdr_only
    mov     ecx, [rbx + GH_HEADS]
    mov     edx, [rbx + GH_HEAD_DIM]
    imul    rcx, rdx
    cmp     rcx, MODEL_MAX_K
    ja      .hdr_only
    cmp     qword [rel gg_arch], GA_QWEN3 ; (the Qwen3 ids: Qwen3 files only)
    jne     .build
    cmp     dword [rbx + GH_VOCAB], TOK_THINK_END
    jbe     .hdr_only
.build:
    ; a file for the other build: model_init refuses it as it refuses the .asmbin
%ifdef QWEN35
    cmp     qword [rel gg_arch], GA_LLAMA
    jae     .fam_build
    cmp     qword [rel gg_arch], GA_QWEN35
    jne     .hdr_only
%else
    cmp     qword [rel gg_arch], GA_QWEN35 ; qwen3, llama, qwen2: the Qwen3 layout
    je      .hdr_only
%endif
    mov     eax, [rel gg_tok_n]
    cmp     eax, GG_MAX_VOCAB
    jae     .vocab
    xor     eax, eax
    jmp     .ret
.hdr_only:
    mov     eax, 1
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%ifdef QWEN35
.fam_build:
    FAIL    gg_e_fambuild
%endif
.spec_bad:
    FAIL    gg_e_specials35
.lin:
    FAIL    gg_e_lin
.lingroup:
    FAIL    gg_e_lingroup
.vocab:
    FAIL    gg_e_vocab

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_header_gh: a granitehybrid file (Granite 4.0-H dense): the Mamba-2 shape
; of its ssm keys, checked as aarch64/gguf.s .Lgp_gh checks it (and the conv
; channels a multiple of 32), for granite.inc (g_gh_*), and the bytes of a
; Mamba-2 layer's own tensors in the image, each from a 64-byte boundary,
; ssm_in and ssm_out as Q8_0 rows (the larger type): gg_gh_ext. Leaf except
; gg_fail.
; ----------------------------------------------------------------------------
gg_header_gh:
    cmp     qword [rel gg_q35], 4       ; conv_kernel
    jne     .bad
    mov     r8, [rel gg_q35 + 3*8]      ; H: time_step_rank
    mov     r9, [rel gg_q35 + 4*8]      ; inner
    mov     r10, [rel gg_q35 + 1*8]     ; N: state_size
    mov     r11, [rel gg_q35 + 2*8]     ; G: group_count
    test    r8, r8
    jz      .bad
    test    r10, r10
    jz      .bad
    test    r11, r11
    jz      .bad
    cmp     r10, 4096                   ; (sizes the engine's buffers take)
    ja      .bad
    test    r10, 3
    jnz     .bad
    cmp     r9, MODEL_MAX_K
    ja      .bad
    mov     rax, r9
    xor     edx, edx
    div     r8                          ; P
    test    rdx, rdx
    jnz     .bad
    test    rax, rax
    jz      .bad
    test    eax, 15
    jnz     .bad
    mov     [rel g_gh_p], rax
    mov     rax, r8
    xor     edx, edx
    div     r11                         ; heads per group
    test    rdx, rdx
    jnz     .bad
    mov     rax, r9
    xor     edx, edx
    div     r11                         ; norm group: inner / G, a multiple of 32
    test    eax, 31
    jnz     .bad
    mov     [rel g_gh_gsize], rax
    mov     rax, r11
    imul    rax, r10
    lea     rax, [r9 + rax*2]           ; C = inner + 2 G N (x | B | C)
    test    eax, 31
    jnz     .bad
    cmp     rax, MODEL_MAX_K
    ja      .bad
    mov     [rel g_gh_c], rax
    mov     [rel g_gh_h], r8
    mov     [rel g_gh_inner], r9
    mov     [rel g_gh_n], r10
    mov     [rel g_gh_g], r11
    mov     ecx, [rel gg_gh_eps]
    mov     [rel g_gh_eps], ecx
    ; bytes of a Mamba-2 layer's own tensors (gg_gh_layer)
%macro GHX 1                            ; rcx += %1 bytes, up to a multiple of 64
    add     rcx, %1
    add     rcx, 63
    and     rcx, -64
%endmacro
    xor     ecx, ecx
    lea     rdx, [rax*4]
    GHX     rdx                         ; ssm_conv1d bias [C]
    shl     rdx, 2
    GHX     rdx                         ; ssm_conv1d [4][C]
    lea     rdx, [r8*4]
    GHX     rdx                         ; ssm_a
    GHX     rdx                         ; ssm_dt.bias
    GHX     rdx                         ; ssm_d
    lea     rdx, [r9*4]
    GHX     rdx                         ; ssm_norm
    add     rax, r9
    add     rax, r8                     ; ssm_in rows: inner + C + H
    mov     edx, [rbx + GH_DIM]
    mov     r10d, edx
    shr     r10d, 4
    add     edx, r10d                   ; a Q8_0 row of dim
    imul    rdx, rax
    GHX     rdx
    mov     rdx, r9
    shr     rdx, 4
    add     rdx, r9                     ; a Q8_0 row of inner
    mov     eax, [rbx + GH_DIM]
    imul    rdx, rax
    GHX     rdx                         ; ssm_out
    mov     [rel gg_gh_ext], rcx
    ret
.bad:
    FAIL    gg_e_ssm

; gg_gh_ssm(ebp = layer) -> eax = 1: a granitehybrid file's Mamba-2 layer
; (head_count_kv 0), else 0. Leaf.
gg_gh_ssm:
    xor     eax, eax
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .ret
    lea     rcx, [rel gg_gm_kvh]
    cmp     byte [rcx + rbp], 0
    sete    al
.ret:
    ret

; gg_gh_rows(esi = rows, edx = K, ecx = GQ_* group): gg_wpos past the rows
; gg_e_lmat would lay out there, nothing written. Keeps r8. Leaf.
gg_gh_rows:
    mov     eax, edx
    test    [rel gg_q4], ecx
    jz      .q8
    shr     eax, 1
.q8:
    shr     edx, 4
    add     eax, edx
    imul    rax, rsi
    add     [rel gg_wpos], rax
    ret

; gg_gh_conv(edi = record): ssm_conv1d, F32 [channel][tap] in the file
; ([4, C] in GGUF order), [tap][channel] in the image
gg_gh_conv:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     rbp, [rel g_gh_c]
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, 4
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rdi, rax
    xor     esi, esi
    mov     rdx, [rax + TN_BYTES]
    call    gg_src
    mov     rsi, rax
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    xor     ecx, ecx                    ; channel
.ch:
    cmp     ecx, ebp
    jae     .adv
    xor     edx, edx                    ; tap
.tap:
    mov     eax, [rsi]
    add     rsi, 4
    mov     r8d, edx
    imul    r8d, ebp
    add     r8d, ecx
    mov     [rdi + r8*4], eax
    inc     edx
    cmp     edx, 4
    jb      .tap
    inc     ecx
    jmp     .ch
.adv:
    lea     eax, [rbp*4]
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; gg_gh_layer: a granitehybrid layer's tail (gg_walk's frame: rbx = gg_hdr,
; ebp = layer, r12 = its records, r14 = dim): from a 64-byte boundary, a
; Mamba-2 layer's own tensors, their offsets in gg_gh_lt: conv weights
; (tap-major), conv bias, A, dt bias, D, norm weights, ssm_in, ssm_out; then
; gg_wpos is that boundary + gg_gh_ext in every layer (an attention layer
; has nothing there), so every layer has the same stride. Both passes.
%macro GH_AT 1                          ; gg_gh_lt field %1 = gg_wpos
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     rcx, [rel gg_wpos]
    mov     [r13 + %1], rcx
%endmacro
%assign mr_lay LAY_GH
gg_gh_layer:
    push    r13
    push    r15
    sub     rsp, 8
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     r15, [rel gg_wpos]          ; the boundary
    call    gg_gh_ssm
    test    eax, eax
    jz      .place
    imul    r13d, ebp, GHL_SZ
    lea     rax, [rel gg_gh_lt]
    add     r13, rax                    ; the layer's entry
    lea     rcx, [rel gg_gm_kvh]        ; state index: Mamba-2 layers before this one
    xor     edx, edx
    xor     eax, eax
.ord:
    cmp     eax, ebp
    jae     .ord_done
    cmp     byte [rcx + rax], 0
    jne     .ord_n
    inc     edx
.ord_n:
    inc     eax
    jmp     .ord
.ord_done:
    mov     [r13 + GHL_ORD], edx
    mov     byte [r13 + GHL_TYPE], LAYER_TYPE_MAMBA2
    MR_READ MR_P_ssm_vecs
    cmp     qword [rel g_gh_g], 1
    jne     .groups
    MR_READ MR_P_ssm_norm1
    jmp     .rows
.groups:
    MR_READ MR_P_ssm_norm
.rows:
    MR_READ MR_P_ssm_rows
    add     qword [rel gg_wpos], 63
    and     qword [rel gg_wpos], -64
    mov     rax, [rel gg_wpos]
    sub     rax, r15
    cmp     rax, [rel gg_gh_ext]
    ja      .over
.place:
    mov     rax, [rel gg_gh_ext]
    add     rax, r15
    mov     [rel gg_wpos], rax
    add     rsp, 8
    pop     r15
    pop     r13
    ret
.over:
    FAIL    gg_e_ssm
%assign mr_lay LAY_STD

; ----------------------------------------------------------------------------
; gg_header_gm: a gemma4 file (Gemma 4 12B, 31B: dense text). Two kinds of
; layer (attention.sliding_window_pattern): sliding-window layers with
; key_length_swa-wide heads and RoPE base freq_base_swa over the whole head,
; global layers with key_length-wide heads, fewer KV heads, RoPE base
; freq_base over the whole head and rope_freqs.weight as frequency divisors.
; The header gets the sliding-window shape (KV heads, head_dim, RoPE base):
; the KV cache and its tables, the RoPE table and the buffers model_init
; makes are theirs, and the global layers' KV rows fit in a layer of that
; cache (gemma.inc). Refused: per-layer embeddings (E2B, E4B), shared KV
; layers, experts (26B-A4B), a partial RoPE on the sliding-window layers,
; v heads unlike k heads. rbx = gg_hdr. Leaf except gg_fail.
; A muse-glimmer file: the same two kinds of layer, one head width and base for
; both (its global layers have no RoPE: gemma.inc).
; ----------------------------------------------------------------------------
gg_header_gm:
    cmp     qword [rel gg_muse], 0
    je      .not_mu
    mov     rax, [rel gg_val + 7*8]     ; muse-glimmer: one head width, one RoPE base
    mov     [rel gg_gm], rax            ; unless the file names the sliding layers'
    bts     qword [rel gg_gmhave], 0
    bts     qword [rel gg_gmhave], 3
    jc      .mu_base
    mov     rax, [rel gg_val + 9*8]
    mov     [rel gg_gm + 3*8], rax
.mu_base:
    mov     eax, KEY_MUX
    mov     rcx, [rel gg_muls]          ; logit_scale: a positive number
    test    rcx, rcx
    jz      gg_fail_key
    cmp     rcx, 0x7F800000
    jae     .shape
    mov     rcx, [rel gg_gm + 9*8]      ; no per-layer embeddings, shared KV layers or
    or      rcx, [rel gg_gm + 10*8]     ; experts
    or      rcx, [rel gg_gm + 11*8]
    jnz     .shape
.not_mu:
    mov     rax, [rel gg_gmhave]        ; key_length_swa, freq_base_swa,
    and     eax, 0xC9                   ; sliding_window, sliding_window_pattern
    cmp     eax, 0xC9
    jne     .missing
    cmp     qword [rel gg_gm + 6*8], 0  ; (a window of no tokens)
    je      .shape
    mov     rcx, [rel gg_gm + 9*8]      ; per-layer embeddings (E2B / E4B): a width
    test    ecx, 31                     ; of whole Q8_0 blocks
    jnz     .ple
    cmp     rcx, MODEL_MAX_K
    ja      .ple
    mov     rcx, [rel gg_gm + 11*8]     ; experts (26B-A4B): their count, how many a
    test    rcx, rcx                    ; token takes, their width
    jz      .no_moe
    mov     rax, [rel gg_gmhave]
    not     eax
    and     eax, 0x3000
    jz      .moe_keys
    bsf     eax, eax
    add     eax, KEY_GEMMAX
    jmp     gg_fail_key
.moe_keys:
    cmp     qword [rel gg_gm + 9*8], 0  ; no model has both, and a layer's types have one place for the two
    jne     .both
    cmp     rcx, GM_MAX_E
    ja      .moe
    mov     rax, [rel gg_gm + 12*8]
    test    rax, rax
    jz      .moe
    cmp     rax, GM_MAX_K
    ja      .moe
    cmp     rax, rcx
    ja      .moe
    mov     rax, [rel gg_gm + 13*8]
    test    rax, rax
    jz      .moe
    test    eax, 31
    jnz     .moe
    cmp     rax, MODEL_MAX_K / 2
    ja      .moe
.no_moe:
    mov     r8d, [rbx + GH_LAYERS]      ; feed_forward_length per layer: one for each,
    mov     rcx, [rel gg_gm_nff]        ; whole Q8_0 blocks (the header: the largest)
    test    rcx, rcx
    jz      .ff_ok
    cmp     rcx, r8
    jne     .shape
    xor     r9d, r9d
.ff_lp:
    cmp     r9, r8
    jae     .ff_ok
    lea     rax, [rel gg_gm_ffa]
    mov     eax, [rax + r9*4]
    test    eax, eax
    jz      .shape
    test    eax, 31
    jnz     .shape
    inc     r9
    jmp     .ff_lp
.ff_ok:
    mov     rcx, [rel gg_val + 7*8]     ; key_length: the global head
    mov     rdx, [rel gg_gm]            ; key_length_swa
    bt      qword [rel gg_gmhave], 2    ; value_length = key_length
    jnc     .v2
    cmp     [rel gg_gm + 2*8], rcx
    jne     .shape
.v2:
    bt      qword [rel gg_gmhave], 1    ; value_length_swa = key_length_swa
    jnc     .v3
    cmp     [rel gg_gm + 1*8], rdx
    jne     .shape
.v3:
    bt      qword [rel gg_gmhave], 4    ; rope.dimension_count: the whole global head
    jnc     .v4
    cmp     [rel gg_gm + 4*8], rcx
    jne     .shape
.v4:
    bt      qword [rel gg_gmhave], 5    ; rope.dimension_count_swa: the whole head
    jnc     .v5
    cmp     [rel gg_gm + 5*8], rdx
    jne     .shape
.v5:
    test    ecx, 31                     ; head widths: multiples of 32, at most 512
    jnz     .shape
    test    edx, 31
    jnz     .shape
    test    rdx, rdx
    jz      .shape
    cmp     rcx, 512
    ja      .shape
    cmp     rdx, rcx
    ja      .shape
    mov     r8d, [rbx + GH_LAYERS]
    cmp     [rel gg_gm_nswa], r8
    jne     .shape
    mov     r9, [rel gg_gm_nkvh]        ; per-layer KV heads, or one count for all
    test    r9, r9
    jz      .kv_one
    cmp     r9, r8
    jne     .shape
    jmp     .kv_scan
.kv_one:
    mov     rax, [rel gg_val + 6*8]
    cmp     rax, 255                    ; (a byte each)
    ja      .shape
    lea     r10, [rel gg_gm_kvh]
    xor     r9d, r9d
.kv_fill:
    cmp     r9, r8
    jae     .kv_scan
    mov     [r10 + r9], al
    inc     r9
    jmp     .kv_fill
.kv_scan:                               ; r10 = KV heads of the sliding layers, r11 of the global ones
    xor     r10d, r10d
    xor     r11d, r11d
    xor     r9d, r9d
.kv_lp:
    cmp     r9, r8
    jae     .kv_done
    lea     rax, [rel gg_gm_kvh]
    movzx   eax, byte [rax + r9]
    test    eax, eax
    jz      .shape
    lea     rsi, [rel gg_gm_swa]
    cmp     byte [rsi + r9], 0
    je      .kv_g
    test    r10, r10
    jz      .kv_s_set
    cmp     r10, rax
    jne     .shape
.kv_s_set:
    mov     r10, rax
    jmp     .kv_next
.kv_g:
    test    r11, r11
    jz      .kv_g_set
    cmp     r11, rax
    jne     .shape
.kv_g_set:
    mov     r11, rax
.kv_next:
    inc     r9
    jmp     .kv_lp
.kv_done:
    test    r10, r10                    ; both kinds of layer
    jz      .shape
    test    r11, r11
    jz      .shape
    mov     eax, [rbx + GH_HEADS]
    xor     edx, edx
    div     r11d
    test    edx, edx
    jnz     .shape
    mov     eax, [rbx + GH_HEADS]       ; the global q rows: at most MODEL_MAX_K
    imul    rax, rcx
    cmp     rax, MODEL_MAX_K
    ja      .shape
    mov     rax, r11                    ; a layer's KV place: the sliding layers' KV heads,
    imul    rax, rcx                    ; or as many of their rows as a global layer's
    xor     edx, edx                    ; KV rows take (wider: E2B, E4B)
    div     qword [rel gg_gm]
    test    rdx, rdx
    jnz     .shape
    cmp     rax, r10
    cmovb   rax, r10
    mov     [rel gg_gm_kva], rax
    mov     rax, r8                     ; layers with their own KV cache: S = layers -
    sub     rax, [rel gg_gm + 10*8]     ; shared_kv_layers, at least 2; the others read
    jb      .shape                      ; layer S - 2 (sliding) or S - 1 (global):
    cmp     rax, 2                      ; those must be of that kind
    jb      .shape
    mov     [rel gg_gm_s], rax
    cmp     rax, r8
    je      .sh_ok
    lea     rsi, [rel gg_gm_swa]
    cmp     byte [rsi + rax - 2], 0
    je      .shape
    cmp     byte [rsi + rax - 1], 0
    jne     .shape
.sh_ok:
    mov     rcx, [rel gg_val + 7*8]
    mov     [rbx + GH_KV_HEADS], r10d
    mov     rax, [rel gg_gm]
    mov     [rbx + GH_HEAD_DIM], eax
    mov     eax, [rel gg_gm + 3*8]      ; freq_base_swa
    mov     [rbx + GH_THETA], eax
    mov     [rel gg_gm_kvh + MODEL_MAX_LAYERS], r11b ; (the global KV heads, for gg_publish)
    ret
.missing:
    not     eax                         ; the first of the four missing
    and     eax, 0xC9
    bsf     eax, eax
    add     eax, KEY_GEMMAX
    jmp     gg_fail_key
.ple:
    FAIL    gg_e_gmple
.moe:
    FAIL    gg_e_gmmoe
.both:
    FAIL    gg_e_gmboth
.shape:
    FAIL    gg_e_gmshape

; ----------------------------------------------------------------------------
; gg_header_go: a gpt-oss file (gpt-oss-20b, gpt-oss-120b): the shape
; gptoss.inc runs: value_length = key_length, heads a multiple of 32 wide up
; to 256, a sliding window, YaRN with a factor of at least 1 and an original
; context (betas 32 and 1 where the file has none, as llama.cpp's defaults).
; The checks and line of aarch64/gguf.s gg_header_go. rbx = gg_hdr. Leaf
; except gg_fail.
; ----------------------------------------------------------------------------
gg_header_go:
    mov     r8, [rel gg_gohave]
    mov     rcx, [rel gg_val + 7*8]     ; key_length
    bt      r8, 9                       ; value_length = key_length
    jnc     .v
    cmp     [rel gg_go + 9*8], rcx
    jne     .shape
.v:
    test    rcx, rcx
    jz      .shape
    test    ecx, 31
    jnz     .shape
    cmp     rcx, 256
    ja      .shape
    cmp     qword [rel gg_go + 3*8], 0  ; sliding_window
    je      .shape
.yarn:                                  ; (gg_ds_shape's too; r8 = gg_gohave)
    bt      r8, 7                       ; yarn_beta_fast (default 32)
    jc      .bf
    mov     qword [rel gg_go + 7*8], 0x42000000
.bf:
    bt      r8, 8                       ; yarn_beta_slow (default 1)
    jc      .bs
    mov     qword [rel gg_go + 8*8], 0x3F800000
.bs:
    cmp     qword [rel gg_go + 4*8], 0  ; no scaling
    je      .ok
    mov     eax, [rel gg_go + 5*8]      ; factor: >= 1, finite
    cmp     eax, 0x3F800000
    jb      .shape
    cmp     eax, 0x7F800000
    jae     .shape
    cmp     qword [rel gg_go + 6*8], 0  ; original context
    je      .shape
    mov     eax, [rel gg_go + 7*8]      ; betas: positive, finite, fast > slow
    mov     edx, [rel gg_go + 8*8]
    test    edx, edx
    jz      .shape
    cmp     eax, 0x7F800000
    jae     .shape
    cmp     edx, eax
    jae     .shape
.ok:
    ret
.shape:
    cmp     qword [rel gg_ds], 0
    jne     gg_ds_shape.rope
    FAIL    gg_e_goshape

%define DS_PART 1
%include "gguf_ds.inc"

; ----------------------------------------------------------------------------
; gg_header_ik: an inkling2_loop file (Inkling 2 Mini): the shape inkling.inc
; runs. dim and the experts' width a multiple of 64 (a block of NVFP4), heads a
; multiple of 32 wide up to 256; the loop begins with a block of attention
; residuals; no varying loop, no RoPE; four taps. GH_LAYERS stays the file's
; layers until gg_walk_ik is done. The checks and line of aarch64/gguf.s
; gg_header_ik. rbx = gg_hdr. Leaf except gg_fail.
; ----------------------------------------------------------------------------
gg_header_ik:
    lea     r9, [rel gg_ik]
    mov     r8, [rel gg_ikhave]
    mov     rcx, [rel gg_val + 7*8]     ; key_length, and the other widths, where they are
    test    rcx, rcx
    jz      .shape
    test    ecx, 31
    jnz     .shape
    cmp     rcx, 256
    ja      .shape
    mov     eax, 23                     ; value_length, key_length_swa, value_length_swa
.w:
    bt      r8, rax
    jnc     .wn
    cmp     [r9 + rax*8], rcx
    jne     .shape
.wn:
    inc     eax
    cmp     eax, 26
    jb      .w
    cmp     qword [r9 + 4*8], 0         ; loop.varying
    jne     .shape
    cmp     qword [r9 + 20*8], 0        ; rope.dimension_count
    jne     .shape
    cmp     qword [r9 + 19*8], 4        ; shortconv.l_cache
    jne     .shape
    mov     rax, [rel gg_val + 3*8]     ; dim
    test    rax, rax
    jz      .shape
    test    eax, 63
    jnz     .shape
    mov     rax, [rel gg_val + 6*8]     ; KV heads
    dec     rax
    cmp     rax, IK_MAX_KV
    jae     .shape
    mov     rax, [r9 + 6*8]             ; relative_length
    test    eax, 7
    jnz     .shape
    dec     rax
    cmp     rax, IK_MAX_REL
    jae     .shape
    mov     rax, [r9 + 3*8]             ; gate_rank
    dec     rax
    cmp     rax, IK_MAX_RANK
    jae     .shape
    mov     rax, [r9 + 7*8]             ; relative_extent, sliding_window: 1 .. 2^20
    dec     rax
    shr     rax, 20
    jnz     .shape
    mov     rax, [r9 + 8*8]
    dec     rax
    shr     rax, 20
    jnz     .shape
    mov     rax, [r9 + 7*8]             ; a table of them is converted in one piece on ARM64: both take as much
    mov     rcx, [r9 + 8*8]
    cmp     rax, rcx
    cmovb   rax, rcx
    imul    rax, [r9 + 6*8]
    cmp     rax, IK_MAX_TAB
    ja      .shape
    cmp     qword [r9 + 11*8], 0        ; log_scale_floor
    je      .shape
    mov     eax, 12                     ; the numbers: positive, finite
.f:
    mov     rdx, [r9 + rax*8]
    dec     rdx
    cmp     rdx, 0x7F7FFFFF
    jae     .shape
    inc     eax
    cmp     eax, 19
    jb      .f
    mov     rax, [r9 + 22*8]            ; vocab_size_unpadded: the tokens; vocab_size: the
    cmp     rax, [rel gg_tok_n]         ; rows of the embedding and the output matrix
    jne     .shape
    cmp     [r9 + 27*8], rax
    jb      .shape
    mov     r10, [rel gg_val + 1*8]     ; layers
    cmp     r10, MODEL_MAX_LAYERS
    ja      .shape
    cmp     [rel gg_gm_nswa], r10       ; the pattern: one per layer
    jne     .shape
    mov     rcx, [r9]                   ; the loop: start < end <= layers
    mov     r11, [r9 + 8]
    cmp     r11, r10
    ja      .shape
    cmp     rcx, r11
    jae     .shape
    mov     r8, [r9 + 5*8]              ; block_size: the loop begins one
    test    r8, r8
    jz      .shape
    mov     rax, rcx
    xor     edx, edx
    div     r8
    test    rdx, rdx
    jnz     .shape
    sub     r11, rcx                    ; its layers
    mov     rax, [r9 + 2*8]             ; count
    dec     rax
    cmp     rax, IK_MAX_V
    jae     .shape
    imul    rax, r11
    add     rax, r10                    ; visits
    cmp     rax, IK_MAX_V
    ja      .shape
    mov     [rel gg_ik_nv], rax
    lea     rax, [r10 + r11]            ; states: at most one per block of the layers and of the
    xor     edx, edx                    ; loop's once more, and what ik_ready adds
    div     r8
    add     rax, 5
    cmp     rax, IK_MAX_ST
    ja      .shape
    mov     rax, [r9 + 9*8]             ; the experts
    lea     r8, [rax - 1]
    cmp     r8, IK_MAX_E
    jae     .moe
    mov     rcx, [r9 + 10*8]
    lea     r8, [rcx - 1]
    cmp     r8, IK_MAX_K
    jae     .moe
    cmp     rcx, rax
    ja      .moe
    mov     rdx, [r9 + 21*8]
    test    rdx, rdx
    jz      .moe
    test    edx, 63
    jnz     .moe
    cmp     rdx, IK_MAX_F
    ja      .moe
    ret
.shape:
    FAIL    gg_e_ikshape
.moe:
    FAIL    gg_e_ikmoe

; ----------------------------------------------------------------------------
; gg_phi3: a phi3 file (Phi-4-mini). attn_qkv is q | k | v and ffn_up is
; gate | up: each is checked whole, then its parts stand in the records of
; attn_q, attn_k, attn_v, ffn_gate, ffn_up as rows of the file's tensor, so
; gg_walk lays them out as a llama file's. rope.dimension_count (0: the
; whole head) at most the head and a multiple of 16 (the RoPE kernels).
; ----------------------------------------------------------------------------
gg_phi3:
    cmp     qword [rel gg_arch], GA_PHI3
    jne     .ret
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     rax, [rel gg_p3]
    test    rax, rax
    jz      .rot_ok
    mov     ecx, [rbx + GH_HEAD_DIM]
    cmp     rax, rcx
    ja      .rot_bad
    test    eax, 15
    jnz     .rot_bad
.rot_ok:
    mov     r14d, [rbx + GH_DIM]
    mov     r15d, [rbx + GH_HIDDEN]
    xor     ebp, ebp                    ; layer
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .done
    imul    r12d, ebp, TN_PER_LAYER
    MR_READ MR_P_phi3_qkv
    MR_READ MR_P_phi3_gu
    inc     ebp
    jmp     .layer
.done:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
.ret:
    ret
.rot_bad:
    FAIL    gg_e_phi3rot

; gg_part(edi = record, esi = first row, edx = rows; r13 = the whole tensor's
; record, checked by gg_tensor): the record names those rows of it. A file
; that also has the part as a tensor of its own is malformed.
gg_part:
    mov     r8, [r13 + TN_SRS]
    imul    r8, rsi
    add     r8, [r13 + TN_OFF]
    mov     r9, [r13 + TN_TYPE]
    mov     r10, [r13 + TN_D0]
    call    gg_rec
    cmp     rax, r13
    je      .set
    cmp     qword [rax + TN_SEEN], 0
    jne     gg_fail_meta
.set:
    mov     [rax + TN_OFF], r8
    mov     [rax + TN_TYPE], r9
    mov     [rax + TN_D0], r10
    mov     [rax + TN_D1], rdx
    mov     qword [rax + TN_SEEN], 3
    ret
%endif

; ----------------------------------------------------------------------------
; gg_prescan: the engine's weight type of each projection group (Qwen3): Q4_K
; where every tensor of the group is Q4_K in every layer (gg_q4); a group
; that is Q4_K in some layers only (gg_q4pl, a Q4_K_M file's attn_v and
; ffn_down) keeps the Q8_0 slot in every layer and Q4_K rows in those layers
; (HDR_FLAG_Q4_PL). Types only; gg_walk checks the tensors.
; ----------------------------------------------------------------------------
gg_prescan:
    xor     eax, eax
    xor     r11d, r11d                  ; groups Q4_K in some layer
    cmp     qword [rel gg_arch], GA_QWEN35 ; qwen3, llama, qwen2
    je      .done
%ifndef QWEN35
    cmp     qword [rel gg_arch], GA_GPTOSS ; gpt-oss: its own weight types (gg_walk_go)
    je      .done
    cmp     qword [rel gg_arch], GA_INKLING ; Inkling 2's (gg_walk_ik)
    je      .done
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: its own weight types (gg_walk_gm);
    je      .gm                         ; here --fast-native's copies only
%endif
    mov     eax, GQ_ALL                 ; groups Q4_K in every layer
    mov     r8d, [rel gg_hdr + GH_LAYERS]
    xor     r9d, r9d                    ; layer
.layer:
    cmp     r9d, r8d
    jae     .done
    mov     edi, r9d
    call    gg_layer_q4
    and     eax, edx
    or      r11d, edx
    or      [rel g_gg_q4any], edx       ; (Q4_K groups in some layer: no batched decode)
    mov     edi, r9d
    call    gg_layer_q6
    or      r11d, edx                   ; Q6_K in some layer: per layer too
    or      [rel g_gg_q6grp], edx       ; ... and a Q6_K copy after the group
    mov     edi, r9d
    call    gg_layer_mix
    or      r11d, edx                   ; q|k Q4_K with v Q6_K: per layer, and
    or      [rel g_gg_q4any], edx       ; Q4_K rows for generating (no batched
    or      [rel g_gg_qkvmix], edx      ; decode), a q|k Q4_K + v Q6_K copy
    inc     r9d
    jmp     .layer
%ifndef QWEN35
    jmp     .done
.gm:
    ; gemma4, --fast-native: ffn_down Q6_K in a layer gets a Q6_K copy
    ; (gg_e_q6reg), q|k Q4_K with v Q6_K the q|k Q4_K + v Q6_K copy
    ; (gg_e_qkvmix); generating reads them (gemma.inc gm_setwt)
    mov     r8d, [rel gg_hdr + GH_LAYERS]
    xor     r9d, r9d
.gm_lp:
    cmp     r9d, r8d
    jae     .done
    mov     edi, r9d
    call    gg_layer_q6
    and     edx, GQ_DOWN
    or      [rel g_gg_q6grp], edx
    mov     edi, r9d
    call    gg_layer_mix
    or      [rel g_gg_qkvmix], edx
    inc     r9d
    jmp     .gm_lp
%endif
.done:
    mov     [rel gg_q4], eax
    not     eax
    and     r11d, eax
    mov     [rel gg_q4pl], r11d
    ret

; gg_layer_q6(edi = layer) -> edx = GQ_* groups whose tensors are all Q6_K in
; that layer, when Q6_K matrices keep the file's rows (g_gg_q6: exact mode and
; --fast-native; none with --fast / --fast-prompt). Keeps eax, r8, r9, r11.
gg_layer_q6:
    xor     edx, edx
    cmp     dword [rel g_gg_q6], 0      ; --fast, --fast-prompt: Q6_K widens to Q8_0
    je      .ret
    cmp     qword [rel gg_arch], GA_PHI3 ; (its fused tensors stay as they are)
    je      .ret
    push    rax
    mov     eax, GT_Q6_K
    call    gg_layer_t
    pop     rax
.ret:
    ret

; gg_layer_mix(edi = layer) -> edx = GQ_QKV where that layer's attn_q and
; attn_k are Q4_K and attn_v is Q6_K, with g_gg_q6 (exact mode, --fast-native); else 0.
; Keeps eax, edi, r8, r9, r11.
gg_layer_mix:
    xor     edx, edx
    cmp     dword [rel g_gg_q6], 0
    je      .ret
    cmp     qword [rel gg_arch], GA_PHI3 ; (GA_PHI3: fused tensors)
    je      .ret
    push    rax
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GEMMA4 ; gemma4: sliding-window layers with a KV
    jne     .mix_t                      ; cache of their own only (the copy has
    cmp     qword [rel gg_muse], 0      ; (muse-glimmer: its gate rows have no place there)
    jne     .no
    cmp     rdi, [rel gg_gm_s]          ; their shape)
    jae     .no
    lea     r10, [rel gg_gm_swa]
    cmp     byte [r10 + rdi], 0
    je      .no
.mix_t:
%endif
    imul    eax, edi, TN_PER_LAYER * TN_SIZE
    lea     r10, [rel gg_tens]
    add     r10, rax
    cmp     qword [r10 + K_Q * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_Q * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .no
    cmp     qword [r10 + K_K * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_K * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .no
    cmp     qword [r10 + K_V * TN_SIZE + TN_SEEN], 0
    je      .no
    cmp     qword [r10 + K_V * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .no
    mov     edx, GQ_QKV
.no:
    pop     rax
.ret:
    ret

; gg_layer_q4(edi = layer) -> edx = GQ_* groups whose tensors are all Q4_K in
; that layer. Keeps eax, r8, r9, r11.
gg_layer_q4:
    push    rax
    mov     eax, GT_Q4_K
    call    gg_layer_t
    pop     rax
    ret

; gg_layer_t(edi = layer, eax = GGUF type) -> edx = GQ_* groups whose tensors
; are all of that type in that layer. Keeps r8, r9, r11.
gg_layer_t:
    mov     edx, GQ_ALL
    lea     r10, [rel gg_group_of]      ; group bit of kinds 4..10
    mov     ecx, K_Q
.kind:
    imul    esi, edi, TN_PER_LAYER
    add     esi, ecx
    imul    esi, esi, TN_SIZE
    push    rdi
    lea     rdi, [rel gg_tens]
    add     rdi, rsi
    movzx   esi, byte [r10 + rcx - K_Q]
    cmp     qword [rdi + TN_SEEN], 0
    je      .not_q4
    cmp     [rdi + TN_TYPE], rax
    je      .next
.not_q4:
    not     esi
    and     edx, esi
.next:
    pop     rdi
    inc     ecx
    cmp     ecx, K_DOWN
    jbe     .kind
    ret

; ----------------------------------------------------------------------------
; gg_count_tok: bytes of the token texts in the tokenizer section
; (gg_tokbytes): a NORMAL token's characters, a control or user-defined
; token's bytes, nothing for UNUSED entries.
; ----------------------------------------------------------------------------
gg_count_tok:
    mov     rax, [rel gg_tt_n]
    cmp     rax, [rel gg_tok_n]
    jne     .types
    mov     rsi, [rel gg_tok_off]
    mov     r8, [rel gg_tt_off]
    xor     ecx, ecx                    ; id
    xor     r9d, r9d                    ; bytes
.lp:
    cmp     rcx, [rel gg_tok_n]
    jae     .done
    mov     rdx, [rsi]                  ; length (checked when the array was walked)
    lea     rdi, [rsi + 8]
    lea     rsi, [rdi + rdx]
    mov     eax, [r8 + rcx*4]
    inc     rcx
    cmp     eax, GG_TOK_UNUSED
    je      .lp
    cmp     eax, GG_TOK_NORMAL
    jne     .text
    cmp     qword [rel gg_spm], 0       ; SentencePiece: at most the text's bytes
    je      .chars
.text:
    add     r9, rdx
    jmp     .lp
.chars:
    cmp     rdi, rsi
    jae     .lp
    mov     al, [rdi]
    inc     rdi
    and     al, 0xC0
    cmp     al, 0x80
    je      .chars
    inc     r9
    jmp     .chars
.done:
    mov     rax, r9
    shr     rax, 32
    jnz     gg_fail_meta
    mov     [rel gg_tokbytes], r9
    ret
.types:
    FAIL    gg_e_toktypes

; ----------------------------------------------------------------------------
; gg_walk: the image in the order of scripts/gguf_to_asmbin.py. gg_dry = 1:
; check each tensor and only advance gg_wpos; 0: write. Offsets go to gg_hdr
; and gg_tab in both passes.
; ----------------------------------------------------------------------------
%macro WPOS_TO 1                        ; %1 (memory, 8 bytes) = gg_wpos
    mov     rax, [rel gg_wpos]
    mov     %1, rax
%endmacro
; the rest of a gg_q4pl group's Q8_0 slots after its Q4_K rows (gg_e_lmat)
%macro PLFLUSH 0
    mov     rax, [rel gg_pldef]
    add     [rel gg_wpos], rax
    mov     qword [rel gg_pldef], 0
%endmacro
; nemotron_h: gg_dry set (the layout without the bytes) for a no-FFN layer's
; FFN places (%1 = 1) or for every nemotron_h layer (%1 = 0: the up place,
; gate's tensor again), the caller's gg_dry kept in gg_nm_dry; NM_DRY_END puts it back
%macro NM_DRY 1
%if GH_ON
    mov     al, [rel gg_dry]
    mov     [rel gg_nm_dry], al
    cmp     qword [rel gg_nemo], 0
    je      %%n
%if %1
    lea     rax, [rel gg_nm_map]
    cmp     byte [rax + rbp*2 + 1], 0xFF
    jne     %%n
%endif
    mov     byte [rel gg_dry], 1
    mov     byte [rel gg_nm_in], 1
%%n:
%endif
%endmacro
%macro NM_DRY_END 0
%if GH_ON
    mov     al, [rel gg_nm_dry]
    mov     [rel gg_dry], al
    mov     byte [rel gg_nm_in], 0
%endif
%endmacro
; layer record + kind -> edi
%macro REC 1
    lea     edi, [r12 + %1]
%endmacro

; gg_fills (FILLS), and gg_fill_at(rdx = end in the image, rax = bytes before it):
; the pages that these bytes touch, those that are counted already left out, into
; g_gg_fill (4 KiB each) and g_gg_fill2m (2 MiB each: Linux fills a huge page
; whole, with the places in it that nothing is written to). Called with
; ascending places. Keeps every register.
%macro FILL_PG 3                        ; count, end of what is counted, page
    lea     rcx, [rdx + %3 - 1]
    and     rcx, -(%3)                  ; its last page's end
    mov     r8, rdx
    sub     r8, rax
    and     r8, -(%3)                   ; its first page
    cmp     r8, [rel %2]
    cmovb   r8, [rel %2]
    cmp     rcx, r8
    jbe     %%no
    mov     [rel %2], rcx
    sub     rcx, r8
    add     [rel %1], rcx
%%no:
%endmacro
gg_fills:
    cmp     byte [rel gg_dry], 0
    je      gg_fill_at.ret
%if GH_ON
    cmp     byte [rel gg_nm_in], 0      ; (a place that stays empty)
    jne     gg_fill_at.ret
%endif
    cmp     byte [rel gg_sizing], 0     ; (gg_walk_gm: laid out once to see the size)
    jne     gg_fill_at.ret
    push    rdx
    mov     rdx, [rel gg_wpos]
    call    gg_fill_at
    pop     rdx
    ret
gg_fill_at:
    test    rax, rax
    jz      .ret
    push    rcx
    push    r8
    FILL_PG g_gg_fill, gg_fill_to, 0x1000
    FILL_PG g_gg_fill2m, gg_fill2m_to, 0x200000
    pop     r8
    pop     rcx
.ret:
    ret

; gg_e_q6m(edi = record, esi = rows, edx = K, r8d as gg_e_mat): a Q6_K
; matrix as the file has it (fast mode), in the place of its Q8_0 rows: the
; offsets after it are those of exact mode, the rest of the place untouched.
gg_e_q6m:
    push    rsi
    push    rdx
    mov     ecx, ET_Q6K
    call    gg_e_mat
    pop     rdx
    pop     rsi
    mov     eax, edx                    ; rows * (K + K/16 - K/256 * 210)
    shr     eax, 4
    add     eax, edx
    shr     edx, 8
    imul    edx, edx, 210
    sub     eax, edx
    imul    rax, rsi
    add     [rel gg_wpos], rax
    ret

gg_walk:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    mov     r14d, [rbx + GH_DIM]
    mov     r15d, [rbx + GH_HIDDEN]
%ifdef QWEN35
    cmp     qword [rel gg_arch], GA_QWEN35
    je      gg_walk35
%endif
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GEMMA4
    je      gg_walk_gm
    cmp     qword [rel gg_arch], GA_GPTOSS
    je      gg_walk_go
    cmp     qword [rel gg_arch], GA_INKLING
    je      gg_walk_ik
%endif
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
%ifdef GG_TOK_ONLY
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_LLAMA
    jb      .tok_only
    call    gg_walk_ext
.tok_only:
    call    gg_form_ids
%endif
    WPOS_TO [rbx + GH_SIZE]
    jmp     gg_walk_ret
%endif
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; (checked after the layers, as aarch64/gguf.s does)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    mov     ecx, ET_Q8
    xor     r8d, r8d
    lea     rax, [rel gg_tens]          ; fast mode, tied Q6_K: the file's rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .emb_q8
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .emb_q8
    cmp     dword [rel g_gg_q6], 0
    je      .emb_q8
    mov     dword [rel g_gg_embq6], 1
    call    gg_e_q6m
    jmp     .emb_done
.emb_q8:
    call    gg_e_mat
.emb_done:
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    xor     ebp, ebp                    ; layer
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    imul    r12d, ebp, TN_PER_LAYER
    PAD64
    mov     r13, [rel gg_wpos]          ; layer start
    MR_READ MR_P_std_norm1
    cmp     qword [rel gg_arch], GA_LLAMA
    jae     .no_qknorm
    MR_READ MR_P_std_qknorm
    jmp     .qknorm_done
.no_qknorm:                             ; llama, qwen2: no QK-norm, zeros in its place
    mov     eax, [rbx + GH_HEAD_DIM]
    shl     eax, 3
    add     [rel gg_wpos], rax
.qknorm_done:
    NM_DRY  1
    MR_READ MR_P_std_norm2
    NM_DRY_END
%if ARCH_GG
    call    gg_gh_ssm                   ; a Mamba-2 layer: no attention tensors
    test    eax, eax
    jnz     .gh_skip
%endif
    MR_READ MR_P_std_qkv
    MR_READ MR_P_std_o
.gh_attn_done:
    MR_READ MR_P_std_gu
    MR_READ MR_P_std_down
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_GRANITEH ; granitehybrid: a Mamba-2 layer's own
    jne     .no_gh                      ; tensors, every layer the same place for them
    call    gg_gh_layer
.no_gh:
%endif
    cmp     dword [rel gg_q4pl], 0      ; HDR_FLAG_Q4_PL: the layer's tail word,
    je      .no_tail                    ; its groups of gg_q4pl that are Q4_K
    cmp     byte [rel gg_dry], 0
    jne     .tail_adv
    mov     edi, ebp
    call    gg_layer_mix
    shl     edx, 8
    push    rdx
    mov     edi, ebp
    call    gg_layer_q6
    and     edx, [rel gg_q4pl]
    shl     edx, 4
    or      [rsp], edx
    mov     edi, ebp
    call    gg_layer_q4
    and     edx, [rel gg_q4pl]
    pop     rax
    or      edx, eax                    ; Q4_K groups | Q6_K groups << 4 | mixed q|k|v << 8
    mov     rax, [rel gg_img]
    add     rax, [rel gg_wpos]
    mov     [rax], edx
.tail_adv:
    mov     eax, Q4_PL_TAIL
    add     [rel gg_wpos], rax
    FILLS
.no_tail:
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    mov     [rbx + GH_STRIDE], rax
    inc     ebp
    jmp     .layer
%if ARCH_GG
.gh_skip:                               ; the attention tensors' places, as gg_e_lmat
    mov     eax, [rbx + GH_HEADS]       ; lays them out (Q4_K where the group is Q4_K
    imul    eax, [rbx + GH_HEAD_DIM]    ; in every layer, else Q8_0), left unwritten
    mov     [rsp], eax                  ; q_dim
    mov     r8d, [rbx + GH_KV_HEADS]
    imul    r8d, [rbx + GH_HEAD_DIM]    ; kv_dim
    PAD64
    mov     esi, [rsp]
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r8d
    mov     edx, r14d
    mov     ecx, GQ_QKV
    call    gg_gh_rows
    PAD64
    mov     esi, r14d
    mov     edx, [rsp]
    mov     ecx, GQ_O
    call    gg_gh_rows
    PAD64
    jmp     .gh_attn_done
%endif
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_LLAMA
    jb      .no_ext
    call    gg_walk_ext                 ; past the Qwen3 image: what it has no place for
    jmp     .ext_done
.no_ext:
    call    gg_form_ids
    call    gg_walk_lm                  ; qwen3: an untied LM head is the .asmbin's own
    mov     rax, [rel gg_x_lm]          ; (off_lm_head, tied flag clear; the file ends
    test    rax, rax                    ; after it)
    jz      .ext_done
    mov     [rbx + GH_OFF_LM], rax
    and     dword [rbx + GH_FLAGS], ~HDR_FLAG_TIED_EMB
    PAD64
    WPOS_TO [rbx + GH_SIZE]
.ext_done:
%endif
    ; Q4_K groups: version 3 with the projection mask at 112 (the script's
    ; choice); with an untied LM head at 112, version 4 with the mask at 120
    mov     eax, [rel gg_q4]
    xor     ecx, ecx
    test    eax, GQ_QKV
    jz      .m1
    or      ecx, 0x07
.m1:
    test    eax, GQ_O
    jz      .m2
    or      ecx, 0x08
.m2:
    test    eax, GQ_GU
    jz      .m3
    or      ecx, 0x30
.m3:
    test    eax, GQ_DOWN
    jz      .m4
    or      ecx, 0x40
.m4:
    mov     edx, ecx
    or      edx, [rel gg_q4pl]
    test    dword [rbx + GH_FLAGS], HDR_FLAG_TIED_EMB
    jz      .m_v4
    mov     [rbx + GH_MASK_V3], ecx
    test    edx, edx
    jz      gg_walk_ret
    mov     dword [rbx + GH_VERSION], 3
    jmp     .m_q4
.m_v4:
    mov     [rbx + GH_MASK_V4], ecx
    test    edx, edx
    jz      gg_walk_ret
    mov     dword [rbx + GH_VERSION], 4
.m_q4:
    or      dword [rbx + GH_FLAGS], HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4K
    cmp     dword [rel gg_q4pl], 0
    je      gg_walk_ret
    or      dword [rbx + GH_FLAGS], HDR_FLAG_Q4_PL
gg_walk_ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_walk_gm: a gemma4 image (gg_walk's frame: rbx = gg_hdr, r14 = dim,
; r15 = hidden_dim). The tokenizer section and the embedding as for any
; file; then every layer in a place of the largest layer's size (GH_STRIDE):
; attn_norm, attn_q_norm, attn_k_norm, ffn_norm, post_attention_norm,
; post_ffw_norm, layer_output_scale, then the q | k | v rows (v only where
; the file has attn_v), attn_output, ffn_gate | ffn_up, ffn_down, all Q8_0
; rows, each layer with its own head width and KV heads; gg_gm_lt keeps
; where each tensor is. After the final norm: rope_freqs.weight (the global
; layers' frequency divisors) and the SentencePiece-style tables with the
; merges by pair (gg_spm_post). Both passes.
; ----------------------------------------------------------------------------
gg_walk_gm:
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
%ifdef GG_TOK_ONLY
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    cmp     qword [rel gg_muse], 0      ; (muse-glimmer: byte-level BPE, no tables)
    jne     .mu_tok
    jmp     .no_ple
%endif
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; the embedding / LM head: Q4_K stays Q4_K
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; (ET_Q8)
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .emb_t
    mov     ecx, ET_Q4K
.emb_t:
    mov     [rel g_gm_embq4], ecx
    xor     r8d, r8d
    test    ecx, ecx                    ; fast mode, tied, Q6_K: the file's rows
    jnz     .emb_m                      ; (aarch64/gguf.s, as gg_walk)
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .emb_m
    cmp     qword [rax + TN_EMB * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .emb_m
    cmp     dword [rel g_gg_q6], 0
    je      .emb_m
    mov     dword [rel g_gg_embq6], 1
    call    gg_e_q6m
    jmp     .emb_d
.emb_m:
    call    gg_e_mat
.emb_d:
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    ; the largest layer: each laid out once with the pass's checks, the
    ; position put back
    mov     qword [rel gg_gm_stride], 0
    xor     ebp, ebp
.size:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .sized
    mov     r13, [rel gg_wpos]
    mov     al, [rel gg_dry]
    push    rax
    sub     rsp, 8
    mov     byte [rel gg_dry], 1        ; (lays out, writes nothing)
    mov     byte [rel gg_sizing], 1
    call    gg_gm_layer
    mov     byte [rel gg_sizing], 0
    add     rsp, 8
    pop     rax
    mov     [rel gg_dry], al
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    cmp     rax, [rel gg_gm_stride]
    jbe     .size_next
    mov     [rel gg_gm_stride], rax
.size_next:
    mov     [rel gg_wpos], r13
    inc     ebp
    jmp     .size
.sized:
    mov     rax, [rel gg_gm_stride]
    mov     [rbx + GH_STRIDE], rax
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    mov     r13, [rel gg_wpos]
    call    gg_gm_layer
    mov     rax, [rel gg_gm_stride]
    add     rax, r13
    mov     [rel gg_wpos], rax
    inc     ebp
    jmp     .layer
.layers_done:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    cmp     qword [rel gg_muse], 0      ; muse-glimmer: past the image its LM head,
    lea     rax, [rel gg_tens]          ; Q4_K rows where the file has them; no
    jne     .mu_head                    ; divisors, byte-level BPE
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    je      .not_mu                     ; (Gemma 4: the embedding is the head, and a file with another is refused)
    FAIL    gg_e_gmhead
.mu_head:
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .mu_lm
    mov     edi, TN_OUT                 ; (it has to have one: names it as missing)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
.mu_lm:
    call    gg_walk_lm
    PAD64
.mu_tok:
    cmp     qword [rel gg_pre], 9       ; inkling2: ignore_merges
    jne     .mu_nowhole
    call    gg_walk_whole
.mu_nowhole:
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_tpl_compile
    jmp     gg_walk_ret
.not_mu:
    PAD64                               ; past the image: the global layers' divisors
    WPOS_TO [rel gg_x_gmff]
    mov     edi, TN_ROPEF
    mov     esi, [rel gg_val + 7*8]
    shr     esi, 1
    call    gg_e_vec
    PAD64
    cmp     qword [rel gg_gm + 9*8], 0  ; E2B / E4B: the per-layer embeddings (Q8_0
    je      .no_ple                     ; rows of layers * ple), their projection
    WPOS_TO [rel gg_x_ple]              ; (layers * ple rows of dim), its norm
    mov     edi, TN_PLE
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, [rel gg_gm + 9*8]
    imul    edx, [rbx + GH_LAYERS]
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [rel gg_x_plep]
    mov     edi, TN_PLEP
    mov     esi, [rel gg_gm + 9*8]
    imul    esi, [rbx + GH_LAYERS]
    mov     edx, r14d
    xor     ecx, ecx
    mov     r8d, 1
    call    gg_e_mat
    PAD64
    WPOS_TO [rel gg_x_plen]
    mov     edi, TN_PLEN
    mov     esi, [rel gg_gm + 9*8]
    call    gg_e_vec
    PAD64
.no_ple:
    WPOS_TO [rel gg_x_spm]
    xor     eax, eax
    call    gg_spm_addrs                ; -> rax = their size
    add     [rel gg_wpos], rax
    FILLS
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_spm_post
    call    gg_tpl_compile
    jmp     gg_walk_ret

; gg_gm_layer(ebp = layer, r13 = its place = gg_wpos): one gemma4 layer
; (gg_walk_gm), gg_gm_lt filled; rbx = gg_hdr, r14 = dim, r15 = hidden_dim.
; Keeps rbx, rbp, r13, r14, r15.
%macro GM_AT 1                          ; gg_gm_lt field %1 = gg_wpos
    mov     rax, [rel gg_gm_cur]
    mov     rcx, [rel gg_wpos]
    mov     [rax + %1], rcx
%endmacro
%assign mr_lay LAY_GM
gg_gm_layer:
    push    r12
    push    r15
    imul    r12d, ebp, TN_PER_LAYER
    mov     eax, ebp
    imul    eax, eax, GM_LT_SZ
    lea     rcx, [rel gg_gm_lt]
    add     rax, rcx
    mov     [rel gg_gm_cur], rax        ; the layer's entry
    cmp     qword [rel gg_gm_nff], 0    ; its feed-forward width
    je      .hid
    lea     rcx, [rel gg_gm_ffa]
    mov     r15d, [rcx + rbp*4]
.hid:
    mov     [rax + GM_HID], r15
    mov     [rax + GM_KVL], rbp         ; the KV cache it reads: its own, or layer
    lea     rcx, [rel gg_gm_swa]        ; S - 2 (sliding) / S - 1 (global)
    movzx   edx, byte [rcx + rbp]       ; GMF_SWA
    cmp     rbp, [rel gg_gm_s]
    jb      .own
    mov     rcx, [rel gg_gm_s]
    dec     rcx
    sub     rcx, rdx
    mov     [rax + GM_KVL], rcx
    or      edx, GMF_SH
.own:
    cmp     qword [rel gg_gm + 11*8], 0
    je      .dense
    or      edx, GMF_MOE
.dense:
    mov     rcx, [rel gg_val + 7*8]     ; head width: key_length, or key_length_swa
    test    edx, GMF_SWA
    jz      .hd
    mov     rcx, [rel gg_gm]
.hd:
    mov     [rel gg_gm_hd], rcx
    lea     rsi, [rel gg_gm_kvh]
    movzx   esi, byte [rsi + rbp]
    imul    rsi, rcx
    mov     [rel gg_gm_kvd], rsi        ; KV rows
    lea     rsi, [rel gg_tens]
    imul    edi, r12d, TN_SIZE
    test    edx, GMF_SH
    jnz     .flags
    cmp     qword [rsi + rdi + K_V * TN_SIZE + TN_SEEN], 0
    je      .flags
    or      edx, GMF_V
.flags:
    cmp     qword [rel gg_muse], 0      ; muse-glimmer: q, k, v and gate rows
    je      .flags_set
    or      edx, GMF_V | GMF_GATE
.flags_set:
    mov     [rax + GM_FL], rdx
    MR_READ MR_P_gm_norm1
    GM_AT   GM_KN
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_SH
    jnz     .no_kn
    MR_READ MR_P_gm_knorm
.no_kn:
    MR_READ MR_P_gm_norm2
    cmp     qword [rel gg_muse], 0
    jne     .no_os
    MR_READ MR_P_gm_oscale
.no_os:
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_MOE
    jz      .v_moe
    MR_READ MR_P_gm_xnorm
.v_moe:
    cmp     qword [rel gg_gm + 9*8], 0
    je      .v_ple
    MR_READ MR_P_gm_pnorm
.v_ple:
    ; --fast-native's copies (gg_prescan): GM_WT bytes 4 (q|k Q4_K + v Q6_K)
    ; and 5 (ffn_down Q6_K) say where the layer has them
    mov     edi, ebp
    call    gg_layer_mix
    mov     rax, [rel gg_gm_cur]
    test    edx, edx
    setnz   byte [rax + GM_WT + 4]
    mov     edi, ebp
    call    gg_layer_q6
    and     edx, GQ_DOWN
    mov     rax, [rel gg_gm_cur]
    setnz   byte [rax + GM_WT + 5]
    call    gg_e_qkvmix
    mov     ecx, GQ_DOWN
    call    gg_e_q6reg
    mov     rax, [rel gg_gm_cur]
    mov     rdx, [rax + GM_FL]
    test    edx, GMF_SH
    jnz     .q
    test    edx, GMF_GATE
    jnz     .qkvg
    test    edx, GMF_V
    jz      .qk
    MR_READ MR_P_gm_qkv
    jmp     .ffn
.qk:
    MR_READ MR_P_gm_qk
    jmp     .ffn
.qkvg:
    MR_READ MR_P_gm_qkvg
    jmp     .ffn
.q:
    MR_READ MR_P_gm_q
.ffn:
    MR_READ MR_P_gm_ffn
    mov     rax, [rel gg_gm_cur]
    test    qword [rax + GM_FL], GMF_MOE
    jz      .m_moe
    MR_READ MR_P_gm_exps
.m_moe:
    cmp     qword [rel gg_gm + 9*8], 0
    je      .m_ple
    MR_READ MR_P_gm_ple
.m_ple:
    pop     r15
    pop     r12
    ret
%assign mr_lay LAY_STD

; ----------------------------------------------------------------------------
; gg_walk_go: a gpt-oss image (gg_walk's frame: rbx = gg_hdr, r14 = dim, r15
; = the experts' width F). The tokenizer section and the embedding (Q8_0
; rows) as for any file; then every layer (all one size: GH_STRIDE):
; attn_norm, post_attention_norm, the q / k / v and attn_output biases, the
; sinks, the router's bias, the experts' gate / up biases [E][F] and down
; biases [E][dim], the router F32 [E][dim]; q | k | v rows and attn_output
; rows (Q8_0); the experts' gate rows (E x F) with their up rows after them,
; then their down rows (E x dim, F wide): MXFP4 rows as the file has them
; when ffn_gate_exps is MXFP4 (aarch64/gguf.s .Lgp_go: then ffn_up_exps and
; ffn_down_exps must be MXFP4 too), else Q8_0 rows. gg_go_lt keeps where
; each tensor is. After the final norm: output.weight as Q8_0 rows (an
; untied LM head; gg_x_golm). Both passes.
; ----------------------------------------------------------------------------
gg_walk_go:
    mov     qword [rel gg_wpos], 128
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
%ifdef GG_TOK_ONLY
    WPOS_TO [rbx + GH_SIZE]
    jmp     .no_lm
%endif
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; (checked after the layers: gg_check_emb)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; ET_Q8
    xor     r8d, r8d
    call    gg_e_mat
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    mov     r13, [rel gg_wpos]
    call    gg_go_layer
    PAD64
    mov     rax, [rel gg_wpos]
    sub     rax, r13
    mov     [rbx + GH_STRIDE], rax
    inc     ebp
    jmp     .layer
.layers_done:
    cmp     qword [rel gg_ds], 0
    je      .emb
    call    gg_ds_after
.emb:
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    lea     rax, [rel gg_tens]          ; past the image: the untied LM head
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    je      .no_lm
    PAD64
    WPOS_TO [rel gg_x_golm]
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; ET_Q8
    mov     r8d, 1
    GG_OWN  esi
    call    gg_e_mat
    GG_OWN  0
.no_lm:
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_tpl_compile
    jmp     gg_walk_ret

; gg_go_layer(ebp = layer): one gpt-oss layer (gg_walk_go), gg_go_lt filled;
; rbx = gg_hdr, r14 = dim, r15 = F. Keeps rbx, rbp, r13, r14, r15.
%macro GO_AT 1                          ; gg_go_lt field %1 = gg_wpos
    mov     rax, [rel gg_go_cur]
    mov     rcx, [rel gg_wpos]
    mov     [rax + %1], rcx
%endmacro
%assign mr_lay LAY_GO
gg_go_layer:
    push    r12
    imul    r12d, ebp, TN_PER_LAYER
    mov     eax, ebp
    imul    eax, eax, GO_LT_SZ
    lea     rcx, [rel gg_go_lt]
    add     rax, rcx
    mov     [rel gg_go_cur], rax
    mov     edx, ebp                    ; even layers: a sliding window (llama.cpp's pattern 2)
    not     edx
    and     edx, GOF_SWA
    mov     [rax + GO_FL], rdx
    cmp     qword [rel gg_ds], 0        ; deepseek41: other tensors, the same experts
    je      .go
    call    gg_ds_layer
    jmp     .exps
.go:
    MR_READ MR_P_go_norm
    PAD64
    MR_READ MR_P_go_router
    MR_READ MR_P_go_attn
.exps:
    REC     K_GEXPS
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_MXFP4
    jne     .q8
    MR_READ MR_P_go_mx
    jmp     .exps_done
.q8:
    MR_READ MR_P_go_q8
.exps_done:
    pop     r12
    ret
%assign mr_lay LAY_STD

%ifndef QWEN35
%define DS_PART 2
%include "gguf_ds.inc"
%endif

; ----------------------------------------------------------------------------
; gg_walk_ik: an Inkling 2 image (gg_walk's frame: rbx = gg_hdr, r14 = dim, r15
; = the experts' width F): the tokenizer section and the embedding (Q8_0 rows) as
; for any file, every layer once (gg_ik_layer; gg_ik_lt keeps where each tensor
; is), the final norm; past the image token_embd_norm, output_res_query and
; output.weight (Q8_0 rows). The header then says how many layers run (gg_ik_nv:
; the loop's once per pass), its stride a share of what they take. Both passes.
; ----------------------------------------------------------------------------
gg_walk_ik:
    mov     qword [rel gg_wpos], 128
    mov     rax, [rel gg_val + 1*8]
    mov     [rbx + GH_LAYERS], eax
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
%ifdef GG_TOK_ONLY
    WPOS_TO [rbx + GH_SIZE]
    jmp     .toks
%endif
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB                 ; (checked after the layers: gg_check_emb)
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx                    ; ET_Q8
    xor     r8d, r8d
    call    gg_e_mat
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .layers_done
    call    gg_ik_layer
    inc     ebp
    jmp     .layer
.layers_done:
    PAD64
    mov     rax, [rel gg_wpos]
    sub     rax, [rbx + GH_OFF_LAYERS]
    mov     rcx, [rel gg_ik_nv]
    mov     [rbx + GH_LAYERS], ecx
    xor     edx, edx
    div     rcx
    and     rax, -64
    mov     [rbx + GH_STRIDE], rax
    call    gg_check_emb
    PAD64
    WPOS_TO [rbx + GH_OFF_NORM]
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    WPOS_TO [rel gg_x_iken]
    mov     edi, TN_IKEN
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rel gg_x_ikoq]
    mov     edi, TN_IKOQ
    mov     esi, r14d
    call    gg_e_vec
    PAD64
    WPOS_TO [rel gg_x_iklm]
    cmp     byte [rel gg_dry], 0
    je      .lm
    mov     edi, TN_OUT
    mov     esi, -1
    mov     edx, r14d
    mov     ecx, [rel gg_ik + 27*8]
    call    gg_tensor
.lm:
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     ecx, ecx
    xor     r8d, r8d
    call    gg_e_mat
.toks:
    cmp     qword [rel gg_pre], 9       ; inkling2: ignore_merges
    jne     .no_whole
    call    gg_walk_whole
.no_whole:
    cmp     byte [rel gg_dry], 0
    jne     gg_walk_ret
    call    gg_tpl_compile
    jmp     gg_walk_ret

; gg_ik_layer(ebp = layer): one layer, its gg_ik_lt entry filled. Keeps rbx, rbp,
; r14, r15.
%assign mr_lay LAY_IK
gg_ik_layer:
    push    r12
    push    r13
    sub     rsp, 8
    imul    r12d, ebp, TN_PER_LAYER
    imul    r13d, ebp, IK_LT_SZ
    lea     rax, [rel gg_ik_lt]
    add     r13, rax
    mov     rdi, r13
    mov     ecx, IK_LT_SZ / 8
    xor     eax, eax
    rep     stosq
    lea     rcx, [rel gg_gm_swa]
    cmp     byte [rcx + rbp], 0
    je      .full
    mov     qword [r13 + IK_FL], IKF_SWA
    mov     rax, [rel gg_ik + 8*8]
    mov     [r13 + IK_EXT], rax
    MR_READ MR_P_ik_swa
    mov     rax, [r13 + IK_AN]
    mov     [r13 + IK_AK], rax
    mov     [r13 + IK_AV], rax
    test    ebp, ebp
    jz      .vecs
    MR_READ MR_P_ik_resq1
    jmp     .vecs
.full:
    mov     rax, [rel gg_ik + 7*8]
    mov     [r13 + IK_EXT], rax
    MR_READ MR_P_ik_full
    test    ebp, ebp
    jz      .vecs
    MR_READ MR_P_ik_resq3
.vecs:
    MR_READ MR_P_ik_vecs
    cmp     rbp, [rel gg_ik]            ; in the loop
    jb      .no_loop
    cmp     rbp, [rel gg_ik + 8]
    jae     .no_loop
    MR_READ MR_P_ik_loop
.no_loop:
    MR_READ MR_P_ik_attn
    MR_READ MR_P_ik_exps
    REC     K_GSCALE_X
    call    gg_rec
    cmp     qword [rax + TN_SEEN], 0
    je      .no_gs
    MR_READ MR_P_ik_gscale
.no_gs:
    REC     K_DSCALE
    call    gg_rec
    cmp     qword [rax + TN_SEEN], 0
    je      .no_ds
    MR_READ MR_P_ik_dscale
.no_ds:
    add     rsp, 8
    pop     r13
    pop     r12
    ret
%assign mr_lay LAY_STD

; gg_nv_et(edi = record) -> ecx = the engine's type for a stack of experts:
; NVFP4 and Q4_K rows as they are, else Q8_0 rows
gg_nv_et:
    call    gg_rec
    mov     rax, [rax + TN_TYPE]
    xor     ecx, ecx
    mov     edx, ET_NV
    cmp     rax, GT_NVFP4
    cmove   ecx, edx
    mov     edx, ET_Q4K
    cmp     rax, GT_Q4_K
    cmove   ecx, edx
    ret

; gg_e_nvm(edi = record, esi = rows, edx = K, ecx = engine type, r8d = 1): gg_e_mat,
; or NVFP4 rows (a stack of gg_d2 matrices) as the engine reads them
; (matmul_nv.inc): each row's code bytes, then its K/16 scale bytes, bit 7 clear
; and 0x7F (not a number) as 0, as llama.cpp reads them.
gg_e_nvm:
    cmp     ecx, ET_NV
    jne     gg_e_mat
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_NVFP4
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rbx, rax
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    xor     r13d, r13d                  ; row
.row:
    cmp     r13d, ebp
    jae     .adv
    mov     r14, rdi
    mov     rdi, rbx
    mov     rdx, [rbx + TN_SRS]
    mov     rsi, r13
    imul    rsi, rdx
    call    gg_src
    mov     rsi, rax
    mov     rdi, r14
    mov     r8, r12
    shr     r8, 1
    add     r8, rdi                     ; the row's scale bytes
    mov     ecx, r12d
    shr     ecx, 6
.blk:
    mov     eax, [rsi]
    mov     edx, 4
.sc:
    mov     r9d, eax
    and     r9d, 0x7F
    cmp     al, 0x7F
    jne     .sc_ok
    xor     r9d, r9d
.sc_ok:
    mov     [r8], r9b
    inc     r8
    shr     eax, 8
    dec     edx
    jnz     .sc
    movdqu  xmm0, [rsi + 4]
    movdqu  xmm1, [rsi + 20]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    add     rsi, 36
    add     rdi, 32
    dec     ecx
    jnz     .blk
    mov     rdi, r8
    inc     r13d
    jmp     .row
.adv:
    mov     eax, r12d
    shr     eax, 1
    mov     ecx, r12d
    shr     ecx, 4
    add     eax, ecx                    ; K / 2 + K / 16
    imul    rax, rbp
    add     [rel gg_wpos], rax
    FILLS
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_trn(edi = record, esi = rows, edx = K): an F32 matrix, [rows][K] in the
; file, [K][rows] in the image
gg_e_trn:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    call    gg_rec
    mov     edi, ebx
    mov     edx, r12d
    mov     esi, GT_F32                 ; (F32 rows needn't be whole blocks of 32)
    cmp     qword [rax + TN_TYPE], GT_F32
    je      .f32
    mov     esi, -1
.f32:
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rbx, rax
    mov     r14, [rel gg_img]
    add     r14, [rel gg_wpos]
    xor     r13d, r13d                  ; row
.row:
    cmp     r13d, ebp
    jae     .adv
    mov     rdi, rbx
    mov     rdx, [rbx + TN_SRS]
    mov     rsi, r13
    imul    rsi, rdx
    call    gg_src
    mov     rsi, rax
    lea     rdi, [rel gg_fbuf]
    mov     edx, r12d
    mov     ecx, [rbx + TN_TYPE]
    call    gg_frow
    lea     rax, [rel gg_fbuf]
    lea     rdi, [r14 + r13*4]
    lea     rdx, [rbp*4]
    mov     ecx, r12d
.k:
    mov     esi, [rax]
    mov     [rdi], esi
    add     rax, 4
    add     rdi, rdx
    dec     ecx
    jnz     .k
    inc     r13d
    jmp     .row
.adv:
    mov     eax, ebp
    imul    rax, r12
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_tab(edi = record, esi = distances, edx = K): attn_rel_bias, F32
; [distance][K] in the file: [K][IK_ROW(distances)] in the image, the furthest
; distance first, zeros (the image's own) after the nearest
gg_e_tab:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rbx, rax
    mov     r14, [rel gg_img]
    add     r14, [rel gg_wpos]
    xor     r13d, r13d                  ; distance
.row:
    cmp     r13d, ebp
    jae     .adv
    mov     rdi, rbx
    mov     rdx, [rbx + TN_SRS]
    mov     rsi, r13
    imul    rsi, rdx
    call    gg_src
    mov     edi, ebp
    sub     edi, r13d
    lea     rdi, [r14 + rdi*4 - 4]
    lea     rdx, [rbp + 15]
    and     rdx, -8
    shl     rdx, 2
    mov     ecx, r12d
.k:
    mov     esi, [rax]
    mov     [rdi], esi
    add     rax, 4
    add     rdi, rdx
    dec     ecx
    jnz     .k
    inc     r13d
    jmp     .row
.adv:
    lea     rax, [rbp + 15]
    and     rax, -8
    imul    rax, r12
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_mx(edi = record, esi = rows, edx = K): MXFP4 rows (a stack of gg_d2
; matrices) as the engine reads them (matmul_mx.inc): each row's code bytes,
; then its K/32 scale bytes; no arithmetic. Pass 1 checks the tensor.
; With gg_rt ET_MXG in groups of 16 rows, 17 K / 32 bytes a row too: for each
; four blocks (then for those left) n * 256 code bytes, dword r of a block's
; z-th 64 being row r's code bytes 4z .. 4z + 3, then n * 16 scale bytes.
gg_e_mx:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_MXFP4
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rbx, rax
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     r13d, ebp                   ; rows
    mov     r14d, r12d
    shr     r14d, 5                     ; blocks per row
    push    qword 0                     ; rows left after those of the matrix at hand
%if SPLIT
    cmp     qword [rel g_gg_part + 8], 0
    je      .row
    call    gg_mx_mine                  ; a matrix of the stack at a time: this machine's rows
.row:
    cmp     r13d, [rsp]
    jne     .read
    test    r13d, r13d
    jz      .wrote
    cmp     qword [rel g_gg_part + 8], 0
    je      .wrote
    call    gg_mx_mine
    jnz     .read
.wrote:
    pop     rax
    jmp     .adv
.read:
%else
.row:
    test    r13d, r13d
    jz      .wrote
%endif
    push    rdi
    mov     rdi, rbx
    mov     esi, ebp
    sub     esi, r13d
    mov     rdx, [rbx + TN_SRS]
    imul    rsi, rdx
    call    gg_src
    mov     rsi, rax
    pop     rdi
    cmp     dword [rel gg_rt], ET_MXG
    je      .grow
    mov     r8, r12
    shr     r8, 1
    add     r8, rdi                     ; the row's scale bytes
    mov     ecx, r14d
.blk:
    movzx   eax, byte [rsi]
    mov     [r8], al
    inc     r8
    movdqu  xmm0, [rsi + 1]
    movdqu  [rdi], xmm0
    add     rsi, 17
    add     rdi, 16
    dec     ecx
    jnz     .blk
    mov     rdi, r8
    dec     r13d
    jmp     .row
.grow:                                  ; rdi = the group; a stack has whole ones (F, dim: K % 32 = 0)
    push    rdi
    mov     r8d, ebp
    sub     r8d, r13d
    and     r8d, 15                     ; the row's place
    mov     edx, r14d
.gu:
    mov     r9d, 4                      ; four blocks, or those left
    cmp     edx, r9d
    cmovb   r9d, edx
    mov     r10d, r9d
    shl     r10d, 8
    add     r10, rdi                    ; their scales
    mov     r11d, r9d
.gb:
    mov     al, [rsi]
    mov     [r10 + r8], al
%assign gg_z 0
%rep 4
    mov     eax, [rsi + 1 + 4*gg_z]
    mov     [rdi + r8*4 + 64*gg_z], eax
%assign gg_z gg_z + 1
%endrep
    add     rsi, 17
    add     rdi, 256
    add     r10, 16
    dec     r11d
    jnz     .gb
    mov     rdi, r10
    sub     edx, r9d
    jnz     .gu
    pop     rax                         ; the group again, or past its 16th row the next
    cmp     r8d, 15
    cmovne  rdi, rax
    dec     r13d
    jmp     .row
%if SPLIT == 0
.wrote:
    pop     rax
%endif
.adv:
    ROW_RC  eax, r12d, ET_MXG           ; bytes of a row
%if SPLIT
    push    r15
    mov     r14, rax
    call    gg_adv_own
    pop     r15
%else
    imul    rax, rbp
    add     [rel gg_wpos], rax
    FILLS
%endif
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if SPLIT
; gg_mx_mine (gg_e_mx, on its registers, its [rsp] at [rsp + 8] here): from r13d = the rows left at the start
; of a matrix of the stack, or after this machine's rows of one, to this machine's rows of it or of the
; next: r13d, rdi = the first one's place, the rows left after them. ZF: there is no next
gg_mx_mine:
    mov     eax, ebp
    xor     edx, edx
    div     dword [rel gg_d2]
    mov     r8d, eax                    ; rows of a matrix
    mov     ecx, eax
    call    gg_span
    mov     r9, rax                     ; [rsi, r9) of it
    mov     eax, ebp
    sub     eax, r13d                   ; the row at hand: which matrix, or the next
    xor     edx, edx
    div     r8d
    cmp     edx, esi
    jbe     .this
    inc     eax
.this:
    cmp     eax, [rel gg_d2]
    je      .none
    imul    eax, r8d
    lea     ecx, [rax + r9]
    neg     ecx
    add     ecx, ebp
    mov     [rsp + 8], rcx
    add     eax, esi                    ; its first row
    mov     r13d, ebp
    sub     r13d, eax
    ROW_RC  ecx, r12d, ET_MXG           ; bytes of a row, in groups too
    imul    rcx, rax
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    add     rdi, rcx
    test    r13d, r13d                  ; (never 0)
    ret
.none:
    xor     eax, eax
    ret
%endif
%endif

%ifdef QWEN35
; slot 4 gate | up (Q4_K when both are), slot 5 down of tensor kinds %1, %2, %3
; (the dense FFN, or a qwen35moe layer's shared expert)
; Qwen3.5 layers (convert_q35). [rsp] = q_dim, r13 = layer table entry.
%assign mr_lay LAY_Q35
gg_walk35:
%ifdef QWEN35
    call    gg_mtp_is
%endif
    mov     eax, [rbx + GH_LAYERS]
    imul    eax, GG_DESC
    add     eax, 256
%ifdef QWEN35
    imul    ecx, [rel g_gg_mtp], GG_PAGE ; the layer's row of the table: the model's weights lie one page further on, so with the layer they meet a
    add     eax, ecx                    ; CPU's caches as without it (moved by 192 bytes they took Zen 5 1.6% more time with 16 requests)
%endif
    mov     [rel gg_wpos], rax
    PAD64
    WPOS_TO [rbx + GH_OFF_TOK]
    call    gg_e_tok
%ifdef GG_TOK_ONLY
    mov     rax, [rel gg_q4x]           ; (Qwen4: its chat template, tokenizer.asm)
    mov     [rel g_q4_on], rax
    WPOS_TO [rbx + GH_SIZE]
    jmp     gg_walk_ret
%endif
    PAD64
    WPOS_TO [rbx + GH_OFF_EMBED]
    mov     edi, TN_EMB
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    call    gg_crt
    mov     [rel g_gg_embt], ecx
    mov     [rel g_gg_lmt], ecx         ; (tied)
    mov     edi, TN_EMB
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    xor     r8d, r8d
    call    gg_e_mat
    PAD64
    WPOS_TO [rbx + GH_OFF_LAYERS]
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]
    mov     [rsp], eax
    lea     r13, [rel gg_tab]
    xor     ebp, ebp
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jb      .layer_in
    ja      .layers_done
    cmp     dword [rel g_gg_mtp], 0     ; the guessing layer, one that attends
    je      .layers_done
    PAD64
    mov     rax, [rel gg_wpos]
    mov     [rel gg_trunk], rax
    mov     dword [r13], 0
.layer_in:
    imul    r12d, ebp, TN_PER_LAYER
    imul    eax, ebp, LT_SZ             ; this layer's weight types, from zero
    lea     rdi, [rel q35_lt]
    add     rdi, rax
    mov     [rel gg_lt_cur], rdi
    xor     eax, eax
    mov     ecx, LT_SZ / 8
    rep     stosq
    mov     dword [rel gg_run_t], -1
    mov     dword [rel gg_run_rows], 0
    cmp     qword [rel gg_q4x], 0       ; (qwen4exp: no norms, the hyper-connection
    je      .in_norm                    ; mixers stand for them: zeros in their places)
    PAD64
    WPOS_TO [r13 + 8 + 0*8]
    lea     eax, [r14*4]
    add     [rel gg_wpos], rax
    jmp     .in_norm_done
.in_norm:
    MR_READ MR_P_std_norm1
.in_norm_done:
    cmp     dword [r13], 0
    jne     .lin_small
    MR_READ MR_P_std_qknorm
    jmp     .post
.lin_small:
    MR_READ MR_P_q35_lin
    cmp     qword [rel gg_next], 0
    jne     .lin_ba
    MR_READ MR_P_q35_ab
    jmp     .post
.lin_ba:                                ; qwen3next: both from ssm_ba
    PAD64
    WPOS_TO [r13 + 8 + 10*8]
    xor     esi, esi
    call    gg_e_baf
    PAD64
    WPOS_TO [r13 + 8 + 11*8]
    mov     esi, 1
    call    gg_e_baf
.post:
    cmp     qword [rel gg_q4x], 0       ; (qwen4exp: zeros)
    je      .post_nq4
    PAD64
    WPOS_TO [r13 + 8 + 1*8]
    lea     eax, [r14*4]
    add     [rel gg_wpos], rax
    jmp     .post_done
.post_nq4:
    cmp     qword [rel gg_q3m], 0
    je      .post35
    MR_READ MR_P_std_norm2
    jmp     .post_done
.post35:
    MR_READ MR_P_q35_norm2
.post_done:
    PAD64
    WPOS_TO [r13 + 8 + 2*8]             ; slot 2 W_proj
    cmp     dword [r13], 0
    jne     .lin_proj
    cmp     qword [rel gg_q3m], 0       ; qwen3moe: q | k | v, no gate
    jne     .q3m_proj
    ; q | k | v | gate: attn_q has, per head, head_dim rows of q, then head_dim of the gate
    MR_READ MR_P_q35_q
    REC     K_Q                         ; (each run in attn_q's, attn_k's, attn_v's weight type)
    mov     esi, [rbx + GH_HEAD_DIM]    ; (a head's rows of q, then of the gate: whole groups)
    mov     edx, r14d
    call    gg_etcr
    mov     [rel gg_qh_t], ecx
    mov     edi, ecx
    mov     esi, [rsp]
    call    gg_run
    xor     esi, esi                    ; q rows: blocks 0, 2, 4, ...
    call    gg_e_qhalf
    MR_READ MR_P_q35_kv
    mov     edi, [rel gg_qh_t]
    mov     esi, [rsp]
    call    gg_run
    mov     esi, [rbx + GH_HEAD_DIM]    ; gate rows: blocks 1, 3, 5, ...
    call    gg_e_qhalf
    jmp     .q_done
.q3m_proj:
    MR_READ MR_P_q3m_qkv
.q_done:
    MR_READ MR_P_q35_o
    jmp     .ffn
.lin_proj:                              ; qkv | z, then out_proj
    cmp     qword [rel gg_next], 0      ; qwen3next without attn_qkv: ssm_in
    je      .lin_qkv
    lea     eax, [r12 + K_QKV]
    imul    eax, eax, TN_SIZE
    lea     rcx, [rel gg_tens]
    cmp     qword [rcx + rax + TN_SEEN], 0
    jne     .lin_qkv
    call    gg_e_ssmin
    jmp     .lin_out
.lin_qkv:
    MR_READ MR_P_q35_qkvz
.lin_out:
    MR_READ MR_P_q35_ssmout
.ffn:
    cmp     qword [rel gg_moe], 0
    jne     .ffn_moe
    MR_READ MR_P_q35_ffn
.next:
    cmp     ebp, [rbx + GH_LAYERS]
    jb      .trunk
    cmp     qword [rel gg_q4x], 0
    je      .nx35
    MR_READ MR_P_q4_mtp
    jmp     .trunk
.nx35:
    MR_READ MR_P_q35_mtp
.trunk:
    PAD64
    add     r13, GG_DESC
    inc     ebp
    jmp     .layer
.layers_done:
    call    gg_check_emb
    PAD64
%ifdef QWEN35
    cmp     dword [rel g_gg_mtp], 0
    je      .no_lay
    mov     rax, [rel gg_wpos]          ; (and what lies behind the layer, too)
    sub     rax, [rel gg_trunk]
    add     rax, GG_PAGE - 1
    and     rax, -GG_PAGE
    add     rax, [rel gg_trunk]
    mov     [rel gg_wpos], rax
.no_lay:
%endif
    WPOS_TO [rbx + GH_OFF_NORM]
    cmp     qword [rel gg_q4x], 0       ; (qwen4exp: no final norm, zeros in its place;
    je      .onorm                      ; the mixer before the LM head stands for it)
    lea     eax, [r14*4]
    add     [rel gg_wpos], rax
    jmp     .onorm_done
.onorm:
    mov     edi, TN_ONORM
    mov     esi, r14d
    call    gg_e_vec
.onorm_done:
    lea     rax, [rel gg_tens]          ; an untied output.weight as Q8_0 rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0 ; after the final norm, at off_lm_head
    je      .no_lm                      ; with the tied flag clear (the v3 untied head)
    PAD64
    WPOS_TO [rbx + GH_OFF_LM]
    and     dword [rbx + GH_FLAGS], ~HDR_FLAG_TIED_EMB
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    call    gg_crt
    mov     [rel g_gg_lmt], ecx
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, r14d
    mov     r8d, 1
    call    gg_e_mat
.no_lm:
    cmp     qword [rel gg_q4x], 0       ; qwen4exp: its own tensors after the rest (q4_lt)
    je      .no_q4
    call    gg_walk_q4
.no_q4:
    PAD64
    WPOS_TO [rbx + GH_SIZE]
    jmp     gg_walk_ret

    ; ---- qwen35moe: the FFN is a mixture of experts. The shared expert is the
    ; layer's dense FFN (slots 4, 5; hidden_dim = its width); the router (slot 12)
    ; and the shared expert's gate (slot 13) stay F32; the experts are two
    ; matrices of rows moe.inc addresses by expert: slot 14 the gate rows of all
    ; experts, then their up rows; slot 15 their down rows. Q4_K stays Q4_K
    ; where both gate and up are (down: where it is), every other type becomes
    ; Q8_0 rows, as aarch64/gguf.s lays them out (q35_moe_wt: the two types) ----
.ffn_moe:
    cmp     qword [rel gg_q3m], 0       ; (qwen3moe: no shared expert, no dense FFN)
    jne     .ffn_router
    MR_READ MR_P_moe_ffn
.ffn_router:
    MR_READ MR_P_moe_router
    cmp     qword [rel gg_q3m], 0
    jne     .shg_done
    cmp     qword [rel gg_next], 0
    jne     .shg_any
    MR_READ MR_P_moe_shg
    jmp     .shg_done
.shg_any:
    MR_READ MR_P_next_shg
.shg_done:
    MR_READ MR_P_moe_exps
    jmp     .next
%assign mr_lay LAY_STD

; ----------------------------------------------------------------------------
; gg_walk_q4 (gg_walk35, both passes; rbx = gg_hdr, r14d = dim): a qwen4exp
; file's own tensors past the LM head, each from a 64-byte boundary, and
; where they are (q4_lt, g_q4g: absolute addresses in the image, set in pass
; 2): per layer the two hyper-connection mixers (norm F32, down_inject [hc dim
; -> lr + hc] and up [lr -> hc dim]), an attention layer's indexer (norms
; F32, k_proj / q_proj), the PLE layer's key and value matrices, its three
; norms and its conv weights (F16, as in the file); then the mixer before the
; LM head (output_hc_*: no inject rows). Matrices: Q4_K stays Q4_K, every other
; type becomes Q8_0 rows (gg_et35), as aarch64/gguf.s gg_plan_q4 has them.
; ----------------------------------------------------------------------------
%macro Q4PTR 1                          ; [r13 + %1] = the image address at gg_wpos (pass 2)
    PAD64
    cmp     byte [rel gg_dry], 0
    jne     %%dry
    mov     rax, [rel gg_img]
    add     rax, [rel gg_wpos]
    mov     [r13 + %1], rax
%%dry:
%endmacro
%define K_OHCN          (TN_OHCN - TN_EMB) ; (of the records from TN_EMB on)
%define K_OHCD          (TN_OHCD - TN_EMB)
%define K_OHCU          (TN_OHCU - TN_EMB)
%assign mr_lay LAY_Q4
gg_walk_q4:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; 6 pushes + 24 + ret = 80
    lea     rax, [rel g_q4k]
    mov     ecx, [rax + Q4K_HC*8]
    mov     [rsp + 16], ecx             ; hc
    imul    ecx, r14d
    mov     [rsp], ecx                  ; hc dim
    mov     ecx, [rax + Q4K_LR*8]
    mov     [rsp + 8], ecx              ; lr
    mov     ecx, [rax + Q4K_IKL*8]
    mov     [rsp + 12], ecx             ; ikl
    mov     ecx, [rax + Q4K_IH*8]
    imul    ecx, [rsp + 12]
    mov     [rsp + 20], ecx             ; ih ikl: rows of q_proj
    xor     ebp, ebp                    ; layer
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jb      .in
    ja      .glob
    cmp     dword [rel g_gg_mtp], 0     ; the guessing layer behind them
    je      .glob
.in:
    imul    r12d, ebp, TN_PER_LAYER
    imul    eax, ebp, Q4L_STRIDE
    lea     r13, [rel q4_lt]
    add     r13, rax
    MR_READ MR_P_q4_hc
    cmp     ebp, [rbx + GH_LAYERS]
    jb      .trunk
    MR_READ MR_P_q4_nx
    jmp     .next
.trunk:
    lea     rax, [rel g_q4rec]
    cmp     byte [rax + rbp], 0
    jne     .ple
    MR_READ MR_P_q4_idx                 ; an attention layer: its indexer
    mov     byte [r13 + Q4L_QSA], 1
    jmp     .next
.ple:
    lea     rax, [rel g_q4k]
    cmp     [rax + Q4K_PLEL*8], rbp
    jne     .next
    mov     rcx, [rax + Q4K_NG*8]       ; the PLE layer: its heads times their width is dim
    dec     rcx
    imul    rcx, [rax + Q4K_PER*8]      ; (1 .. Q4_MAX_PH: gg_q4_check)
    mov     rdx, [rax + Q4K_PHD*8]      ; (32 bits: the product fits in 64)
    test    edx, 31                     ; (rows of the table in blocks of 32)
    jnz     .shape
    imul    rcx, rdx
    mov     edx, r14d
    cmp     rcx, rdx
    jne     .shape
    MR_READ MR_P_q4_ple
    mov     byte [r13 + Q4L_PLE], 1
.next:
    inc     ebp
    jmp     .layer
.glob:
    lea     r13, [rel g_q4g]            ; the mixer before the LM head
    mov     r12d, TN_EMB
    MR_READ MR_P_q4_head
    cmp     byte [rel gg_dry], 0
    jne     .ret
    mov     qword [rel g_q4_on], 1      ; qwen4.inc's forward pass
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.shape:
    FAIL    gg_e_q4shape
%assign mr_lay LAY_STD

; gg_e_pconv(edi = record, esi = hc dim): ple_conv1d [4, hc dim], F16, BF16 or F32 in the file,
; float32 in the image; checked in pass 1. r12 = record, r13 = channel, r14 = the image's row
gg_e_pconv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    call    gg_rec
    mov     r12, rax
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F16
    mov     rax, [r12 + TN_TYPE]
    test    eax, eax                    ; (F32)
    cmovz   esi, eax
    cmp     eax, GT_BF16
    cmove   esi, eax
    mov     edi, ebx
    mov     edx, 4
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    mov     r14, [rel gg_img]
    add     r14, [rel gg_wpos]
    xor     r13d, r13d
.ch:
    mov     rdi, r12
    mov     rdx, [r12 + TN_SRS]
    mov     rsi, r13
    imul    rsi, rdx
    call    gg_src
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, 4
    mov     ecx, [r12 + TN_TYPE]
    call    gg_fdec
    add     r14, 16
    inc     r13d
    cmp     r13d, ebp
    jb      .ch
.adv:
    mov     eax, ebp
    shl     rax, 4
    add     [rel gg_wpos], rax
    FILLS
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

; gg_check_emb: the embedding, checked once the layers are (pass 1); a Q4_K
; one becomes Q8_0 rows in a file whose untied output.weight is the LM head
; (the embedding is then a lookup only: Qwen3 8B and up, llama, qwen2,
; granite, phi3), as on ARM64, and is refused otherwise (no Q4_K kernel for
; the LM head)
gg_check_emb:
    cmp     byte [rel gg_dry], 0
    je      .ret
    sub     rsp, 8
    mov     edi, TN_EMB
    mov     esi, -1
    mov     edx, [rel gg_hdr + GH_DIM]
    mov     ecx, [rel gg_hdr + GH_VOCAB]
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_INKLING ; (inkling2_loop: rows without a token after them)
    jne     .rows
    mov     ecx, [rel gg_ik + 27*8]
.rows:
%endif
    call    gg_tensor
    add     rsp, 8
    cmp     qword [rel gg_arch], GA_QWEN35 ; (Qwen3.5: converted, as every matrix)
    je      .ret
    cmp     qword [rel gg_arch], GA_GEMMA4 ; (gemma4: converted, as every matrix)
    je      .ret
    cmp     qword [rel gg_arch], GA_GPTOSS ; (gpt-oss, Inkling 2 too)
    je      .ret
%if ARCH_GG
    cmp     qword [rel gg_arch], GA_INKLING
    je      .ret
%endif
    mov     edi, TN_EMB
    call    gg_rec
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    je      .q4
.ret:
    ret
.q4:
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    jne     .ret
    FAIL    gg_e_embq4

; gg_same(edi, esi = records): pass 1, both Q4_K or neither (aarch64/gguf.s: one matrix, one type)
gg_same:
    cmp     byte [rel gg_dry], 0
    je      .ret
    call    gg_rec
    mov     r8, [rax + TN_TYPE]
    mov     edi, esi
    call    gg_rec
    mov     r9, [rax + TN_TYPE]
    cmp     r8, GT_Q4_K
    sete    r8b
    cmp     r9, GT_Q4_K
    sete    r9b
    cmp     r8b, r9b
    jne     .mixed
.ret:
    ret
.mixed:
    FAIL    gg_e_mixed

; gg_e_lmat(edi = record, esi = rows, edx = K, ecx = GQ_* group; ebp = layer):
; a Qwen3 layer matrix in its group's engine type, checked in pass 1. A
; group of gg_q4pl: where it is Q4_K in this layer, its matrices' Q4_K rows
; one after another from the start of the group's Q8_0 slots (q|k|v and
; gate|up are one matmul), the rest of the slots after them (gg_pldef, added
; by PLFLUSH after the group's last matrix); else Q8_0.
gg_e_lmat:
    xor     eax, eax
    test    [rel gg_q4], ecx
    setnz   al
    jnz     .q4
    test    [rel gg_q4pl], ecx
    jnz     .pl
.q4:
    lea     ecx, [rax + rax]            ; ET_Q4K = 2
    mov     r8d, 1
    jmp     gg_e_mat
.pl:
    push    rsi
    push    rdx
    push    rcx
    push    rdi
    mov     edi, ebp
    call    gg_layer_q4
    pop     rdi
    pop     rcx
    test    ecx, edx                    ; Q4_K in this layer?
    pop     rdx
    pop     rsi
    jnz     .pl4
    jmp     .q4                         ; (eax = 0: Q8_0; a Q6_K group's copy: gg_e_q6reg)
.pl4:
    push    rsi
    push    rdx
    mov     ecx, 2
    mov     r8d, 1
    call    gg_e_mat
    pop     rdx
    pop     rsi
    shr     edx, 1                      ; the rest of the Q8_0 slot: rows * K / 2
    imul    rdx, rsi
    add     [rel gg_pldef], rdx
    ret

; gg_q6r(ecx = GQ_* group) -> rax = bytes of the group's Q6_K copy (rows *
; K / 256 * 210 over its tensors, up to a multiple of 64); also kept in
; g_gg_q6r (QKV, O, GU, DOWN). Clobbers rdx, r8-r10.
gg_q6r:
    push    rbx
    push    r14
    push    r15
    lea     rbx, [rel gg_hdr]
    mov     r14d, [rbx + GH_DIM]
    mov     r15d, [rbx + GH_HIDDEN]
    MR_READ MR_Q6BYTES
.bytes:
    shr     rax, 8
    imul    rax, rax, 210
    add     rax, 63
    and     rax, -64
    lea     r10, [rel g_gg_q6r]
    mov     [r10 + r9*8], rax
    pop     r15
    pop     r14
    pop     rbx
    ret

; gg_e_q6reg(ecx = GQ_* group), in gg_walk before the group's matrices (ebp =
; layer, r12d = its first record, rbx = gg_hdr, r14d = dim, r15d = hidden;
; gg_e_dup: they are written with the group): a group of g_gg_q6grp
; (fast mode, Q6_K in some layer) has a Q6_K copy, gg_q6r bytes: in a layer
; where the group is Q6_K its tensors' rows as the file has them, one after
; the other (the rows of its matmul in order), the place untouched in the
; other layers' parts. Generating reads the copy, prompt chunks the Q8_0 rows.
gg_e_q6reg:
    cmp     byte [rel gg_dry], 0
    jne     .ret
    test    [rel g_gg_q6grp], ecx
    jz      .ret
    push    r13
    push    rcx
    sub     rsp, 8
    mov     r13, [rel gg_wpos]          ; the layer's place, kept
    xor     eax, eax                    ; the copy: gg_copy_layout's region
    cmp     ecx, GQ_O
    jne     .c1
    mov     eax, 2
.c1:
    cmp     ecx, GQ_GU
    jne     .c2
    mov     eax, 3
.c2:
    cmp     ecx, GQ_DOWN
    jne     .c3
    mov     eax, 4
.c3:
    lea     rdx, [rel g_gg_coff]
    mov     rax, [rdx + rax*8]
    lea     rdx, [rel g_gg_ctab]
    add     rax, [rdx + rbp*8]
    add     rax, [rel gg_cbase]
    mov     [rel gg_wpos], rax
    mov     edi, ebp
    call    gg_layer_q6
    mov     ecx, [rsp + 8]
    test    edx, ecx
    jz      .skip
    MR_READ MR_Q6ROWS
.skip:
    mov     [rel gg_wpos], r13
    add     rsp, 8
    pop     rcx
    pop     r13
.ret:
    ret
.one:
    mov     ecx, ET_Q6K
%if GH_ON
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: gate's tensor again in the up
    je      gg_e_dup                    ; place, whose own rows are not written (NM_DRY)
    lea     eax, [r12 + K_UP]
    cmp     edi, eax
    je      gg_e_mat
%endif
    jmp     gg_e_dup

; gg_e_qkvmix, in gg_walk before the q|k|v group (ebp = layer, r12d = its
; first record, rbx = gg_hdr, r14d = dim): with g_gg_qkvmix (--fast-native,
; some layer whose attn_q and attn_k are Q4_K and attn_v Q6_K) every part of
; the copy region (gg_copy_layout) has g_gg_mixr bytes for it: in such a layer
; attn_q's then attn_k's rows as Q4_K (the engine's layout), and from
; g_gg_mixa attn_v's rows as the file has them (Q6_K); untouched elsewhere.
; Generating reads them (matmul_q6k.inc q6m_range), prompts the group's
; Q8_0 rows.
gg_e_qkvmix:
    cmp     byte [rel gg_dry], 0
    jne     .ret
    cmp     dword [rel g_gg_qkvmix], 0
    je      .ret
    push    r13
    sub     rsp, 16
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]    ; q_dim
    mov     ecx, [rbx + GH_KV_HEADS]
    imul    ecx, [rbx + GH_HEAD_DIM]    ; kv_dim
    mov     [rsp], eax
    mov     [rsp + 4], ecx
    mov     r13, [rel gg_wpos]          ; the layer's place, kept
    lea     rax, [rel g_gg_ctab]        ; the copy: gg_copy_layout's region
    mov     rax, [rax + rbp*8]
    add     rax, [rel g_gg_coff + 8]
    add     rax, [rel gg_cbase]
    mov     [rel gg_wpos], rax
    push    rax
    sub     rsp, 8
    mov     edi, ebp
    call    gg_layer_mix
    test    edx, edx
    jz      .skip
    lea     edi, [r12 + K_Q]
    mov     esi, [rsp + 16]
    mov     edx, r14d
    mov     ecx, ET_Q4K
    call    gg_e_dup
    lea     edi, [r12 + K_K]
    mov     esi, [rsp + 20]
    mov     edx, r14d
    mov     ecx, ET_Q4K
    call    gg_e_dup
    mov     rax, [rsp + 8]
    add     rax, [rel g_gg_mixa]
    mov     [rel gg_wpos], rax
    lea     edi, [r12 + K_V]
    mov     esi, [rsp + 20]
    mov     edx, r14d
    mov     ecx, ET_Q6K
    call    gg_e_dup
.skip:
    add     rsp, 16
    mov     [rel gg_wpos], r13
    add     rsp, 16
    pop     r13
.ret:
    ret

; gg_copy_layout (after gg_prescan): --fast-native's copies of a layer
; (gg_e_q6reg, gg_e_qkvmix) go to a region after the image's other bytes, so
; the layers keep exact mode's layout (the bytes a prompt reads at the same
; places). A layer that has any of them has a part there (g_gg_ctab: the
; part's offset in the region; a Q4_K_M file has Q6_K matrices in about half
; its layers). Offsets in a part (g_gg_coff): the q|k|v Q6_K copy, the
; q|k + v copy, o, gate|up, down.
gg_copy_layout:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 8
    lea     rbx, [rel gg_hdr]
    xor     r12d, r12d                  ; offset
%macro CL_GRP 2                         ; group, g_gg_coff slot
    test    dword [rel g_gg_q6grp], %1
    jz      %%no
    mov     [rel g_gg_coff + 8*%2], r12
    mov     ecx, %1
    call    gg_q6r
    add     r12, rax
%%no:
%endmacro
    CL_GRP  GQ_QKV, 0
    cmp     dword [rel g_gg_qkvmix], 0
    je      .nomix
    mov     [rel g_gg_coff + 8], r12
    mov     eax, [rbx + GH_HEADS]
    imul    eax, [rbx + GH_HEAD_DIM]    ; q_dim
    mov     ecx, [rbx + GH_KV_HEADS]
    imul    ecx, [rbx + GH_HEAD_DIM]    ; kv_dim
    add     eax, ecx
    mov     edx, [rbx + GH_DIM]
    shr     edx, 8
    imul    edx, edx, 144               ; a Q4_K row: K / 256 * 144 bytes
    imul    rax, rdx
    add     rax, 63
    and     rax, -64
    mov     [rel g_gg_mixa], rax
    mov     edx, [rbx + GH_DIM]
    shr     edx, 8
    imul    edx, edx, 210               ; a Q6_K row: K / 256 * 210 bytes
    imul    rdx, rcx
    add     rdx, 63
    and     rdx, -64
    add     rax, rdx
    mov     [rel g_gg_mixr], rax
    add     r12, rax
.nomix:
    CL_GRP  GQ_O, 2
    CL_GRP  GQ_GU, 3
    CL_GRP  GQ_DOWN, 4
    xor     ebp, ebp                    ; the layers' parts, r12 bytes each
    xor     r13d, r13d
.layer:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .done
    lea     rax, [rel g_gg_ctab]
    mov     [rax + rbp*8], r13
    mov     edi, ebp
    call    gg_layer_q6
    mov     eax, edx
    and     eax, [rel g_gg_q6grp]
    mov     edi, ebp
    call    gg_layer_mix
    or      eax, edx
    jz      .next
    add     r13, r12
.next:
    inc     ebp
    jmp     .layer
.done:
    mov     [rel gg_csize], r13
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_copy_fills (after pass 1, gg_cbase set): what gg_e_q6reg and gg_e_qkvmix
; write in the copy region, for g_gg_fill: each layer's groups that are Q6_K
; and its mixed q|k|v, in the order of the parts
gg_copy_fills:
    push    rbp
    push    r12
    push    r13
    xor     ebp, ebp
.layer:
    cmp     ebp, [rel gg_hdr + GH_LAYERS]
    jae     .done
    lea     rax, [rel g_gg_ctab]
    mov     r13, [rax + rbp*8]
    add     r13, [rel gg_cbase]         ; the layer's part
    mov     edi, ebp
    call    gg_layer_mix
    shl     edx, 4
    mov     r12d, edx
    mov     edi, ebp
    call    gg_layer_q6
    and     edx, [rel g_gg_q6grp]
    or      r12d, edx                   ; GQ_* groups | mixed q|k|v << 4
%macro CF_PART 3                        ; its bit, its g_gg_coff slot, its bytes
    test    r12d, %1
    jz      %%no
    mov     rax, [rel %3]
    mov     rdx, [rel g_gg_coff + 8*%2]
    add     rdx, r13
    add     rdx, rax
    call    gg_fill_at
%%no:
%endmacro
    CF_PART GQ_QKV, 0, g_gg_q6r
    CF_PART GQ_QKV << 4, 1, g_gg_mixr
    CF_PART GQ_O, 2, g_gg_q6r + 8
    CF_PART GQ_GU, 3, g_gg_q6r + 16
    CF_PART GQ_DOWN, 4, g_gg_q6r + 24
    inc     ebp
    jmp     .layer
.done:
    pop     r13
    pop     r12
    pop     rbp
    ret

; gg_e_vec(edi = record, esi = floats): an F32 vector, as it is
gg_e_vec:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, ebp
    xor     ecx, ecx
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rdi, rax
    lea     rsi, [rbp*4]
    call    gg_copy
.adv:
    lea     rax, [rbp*4]
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

%if GG_D2
; gg_e_f32m(edi = record, esi = K, edx = rows): an F32 matrix [rows][K], as it is
gg_e_f32m:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, ebp
    mov     ecx, r12d
    call    gg_tensor
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rdi, rax
    mov     esi, ebp
    imul    rsi, r12
    shl     rsi, 2
    call    gg_copy
.adv:
    mov     eax, ebp
    imul    rax, r12
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif
%ifdef QWEN35

; gg_et35(edi = record) -> ecx = its weight type in the engine (Qwen3.5): Q4_K
; rows stay Q4_K, every other type becomes Q8_0, as on aarch64
; gg_mtp_is(rbx = gg_hdr): g_gg_mtp = 1 where the guessing layer behind the trunk is wanted (g_gg_mtpw), is one block, and there
; is a place for it.  Its matrix alone says that the file has it; what else it lacks gg_tensor says
gg_mtp_is:
    xor     ecx, ecx
    cmp     dword [rel g_gg_mtpw], 0
    je      .set
    mov     rax, [rel gg_next]
    or      rax, [rel gg_q3m]
    jnz     .set
    cmp     qword [rel g_q4k + Q4K_NEXTN*8], 1
    jne     .set
    mov     eax, [rbx + GH_LAYERS]
    cmp     eax, MODEL_MAX_LAYERS - 1
    ja      .set
    imul    eax, eax, TN_PER_LAYER * TN_SIZE
    lea     rdx, [rel gg_tens]
    cmp     qword [rdx + rax + K_NXEH * TN_SIZE + TN_SEEN], 0
    je      .set
    inc     ecx
.set:
    mov     [rel g_gg_mtp], ecx
    ret

gg_et35:
    call    gg_rec
    xor     ecx, ecx
    cmp     qword [rax + TN_TYPE], GT_Q4_K
    jne     .ret
    mov     ecx, ET_Q4K
.ret:
    ret

; gg_etcr(edi = record, esi = rows, edx = K) -> ecx: compact rows where they are made and fit it (cr_et), else gg_et35's
gg_etcr:
    push    rdi
    call    cr_et
    pop     rdi
    mov     ecx, eax
    test    eax, eax
    js      gg_et35
    ret

; gg_crt(the same) -> ecx: the compact type, else Q8_0: the embedding and the LM head, whose Q4_K isn't kept
gg_crt:
    call    cr_et
    xor     ecx, ecx
    test    eax, eax
    cmovns  ecx, eax
    ret

; gg_up_at: gate's rows are laid out, up's follow: a matrix of its own (LT_UPB) where its type is another
gg_up_at:
    mov     ecx, [rel gg_rt2]
    cmp     ecx, [rel gg_rt]
    je      .ret
    PAD64
    mov     rdx, [rel gg_lt_cur]
    mov     rax, [rel gg_wpos]
    sub     rax, [r13 + 8 + 4*8]
    mov     [rdx + LT_UPB], eax
    mov     ecx, [rel gg_rt2]
    mov     [rdx + LT_UPWT], cl
.ret:
    ret

%include "gguf_cr.inc"

; gg_run(edi = weight type, esi = rows): the next rows of W_proj (gg_lt_cur).
; Rows of the last run's type extend it; another type starts a piece, a
; matrix of its own from a 64-byte boundary.
gg_run:
    mov     rdx, [rel gg_lt_cur]
    mov     eax, [rel gg_run_t]
    cmp     eax, -1
    jne     .more
    mov     [rdx + LT_WT], dil          ; the first run: slot 2's type
    jmp     .set
.more:
    cmp     eax, edi
    je      .add
    PAD64
    mov     eax, [rdx + LT_NPC]
    test    eax, eax
    jnz     .pc
    mov     ecx, [rel gg_run_rows]
    mov     [rdx + LT_PROJM], ecx       ; slot 2's rows: those so far
.pc:
    mov     [rdx + LT_PCWT + rax], dil
    inc     dword [rdx + LT_NPC]
    shl     eax, 4
    lea     rax, [rdx + rax + LT_PC]
    mov     rcx, [rel gg_wpos]
    mov     [rax + PC_OFF], rcx
    mov     ecx, [rel gg_run_rows]
    mov     [rax + PC_ROW], ecx
.set:
    mov     [rel gg_run_t], edi
.add:
    add     [rel gg_run_rows], esi
    mov     eax, [rdx + LT_NPC]
    test    eax, eax
    jz      .ret
    dec     eax
    shl     eax, 4
    add     [rdx + rax + LT_PC + PC_M], esi
.ret:
    ret

; gg_e_run(edi = record, esi = rows, edx = K): a W_proj run in its weight type
gg_e_run:
    push    rbx
    push    rbp
    push    r12
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    call    gg_etcr
    push    rcx
    mov     edi, ecx
    mov     esi, ebp
    call    gg_run
    pop     rcx
    mov     edi, ebx
    mov     esi, ebp
    mov     edx, r12d
    mov     r8d, 1
    call    gg_e_mat
    pop     r12
    pop     rbp
    pop     rbx
    ret

%endif

; gg_e_mat(edi = record, esi = rows, edx = K, ecx = engine type, r8d = 1: check in pass 1)
gg_e_mat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
%if SPLIT
    push    r15
%endif
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    mov     r13d, ecx
    cmp     byte [rel gg_dry], 0
    je      .write
    test    r8d, r8d
    jz      .adv
    mov     esi, -1
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
%if SPLIT
    mov     edx, r12d                   ; this machine's rows, at their places
    mov     ecx, r13d
    call    gg_rowb
    mov     r14, rax
    call    gg_stack
.mine:
    call    gg_own
    mov     edx, eax
    push    qword [rel gg_wpos]
    mov     eax, esi
    imul    rax, r14
    add     [rel gg_wpos], rax
    mov     edi, ebx
    mov     ecx, r12d
    mov     r8d, r13d
    call    gg_rows
    pop     qword [rel gg_wpos]
    dec     r15d
    jnz     .mine
%else
    mov     edi, ebx
    xor     esi, esi
    mov     edx, ebp
    mov     ecx, r12d
    mov     r8d, r13d
    call    gg_rows
%endif
.adv:
    mov     edx, r12d
    mov     ecx, r13d
    call    gg_rowb
%if SPLIT
    mov     r14, rax
    call    gg_adv_own
    add     [rel gg_own_r], ebp
    pop     r15
%else
    imul    rax, rbp
    add     [rel gg_wpos], rax
    FILLS
%endif
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%if SPLIT
; gg_own(ebp = rows of a tensor, r15d as gg_stack's) -> esi = the first of them that this machine
; computes, eax = how many: all, where the model isn't split (g_gg_part) or the
; tensor is no part of a split product (GG_OWN) and no stack. The rows that sp_matmul gives this
; machine; the others' stay unwritten, so their pages take no memory. Clobbers rcx, rdx
;
; gg_stack -> r15d = how often to ask gg_own: a stack's matrices (gg_d2), each a product, or 1.
; Counted down from there. Clobbers rcx
;
; gg_adv_own(ebp = rows, r14 = bytes a row): gg_wpos past a tensor, of which this
; machine's rows alone take memory. Clobbers rax, rcx, rdx, rsi, r15
;
; gg_span(ecx = rows of a product) -> rsi, rax = its rows [rsi, rax) that this
; machine computes. Clobbers rdx
gg_span:
    xor     esi, esi
    mov     eax, ecx
    cmp     qword [rel g_gg_part + 8], 0
    je      .ret
    cmp     ecx, SP_MIN
    jb      .ret
    mov     rax, [rel g_gg_part]
    SP_FIRST [rel g_gg_part + 8]
    mov     rsi, rax
    mov     rax, [rel g_gg_part]
    inc     rax
    SP_FIRST [rel g_gg_part + 8]
.ret:
    ret
gg_stack:
    mov     r15d, 1
    cmp     qword [rel g_gg_part + 8], 0
    je      .ret
    mov     ecx, [rel gg_d2]
    test    ecx, ecx
    cmovnz  r15d, ecx
.ret:
    ret
gg_adv_own:
    call    gg_stack
.next:
    call    gg_own
    mov     edx, eax
    push    qword [rel gg_wpos]
    add     eax, esi
    imul    rax, r14
    add     [rel gg_wpos], rax
    mov     eax, edx
    imul    rax, r14
    FILLS
    pop     qword [rel gg_wpos]
    dec     r15d
    jnz     .next
    mov     rax, r14
    imul    rax, rbp
    add     [rel gg_wpos], rax
    ret
gg_own:
    xor     esi, esi
    mov     eax, ebp
    cmp     qword [rel g_gg_part + 8], 0
    je      .ret
    mov     ecx, [rel gg_d2]
    jrcxz   .part
    xor     edx, edx                    ; matrix gg_d2 - r15d of the stack
    div     ecx
    mov     ecx, eax
    call    gg_span
    sub     eax, esi
    mov     edx, [rel gg_d2]
    sub     edx, r15d
    imul    edx, ecx
    add     esi, edx
    ret
.part:
    mov     ecx, [rel gg_own_m]
    jrcxz   .ret
    call    gg_span
    xor     ecx, ecx                    ; [rsi, rax) of the product, as rows of this tensor
    mov     edx, [rel gg_own_r]
    sub     rsi, rdx
    cmovl   rsi, rcx
    sub     rax, rdx
    cmovl   rax, rcx
    cmp     rsi, rbp
    cmovg   rsi, rbp
    cmp     rax, rbp
    cmovg   rax, rbp
    sub     rax, rsi
.ret:
    ret
%endif

; gg_rowb(edx = K, ecx = engine type) -> rax = bytes of an engine row (row_sizes.inc). Leaf;
; clobbers rdx.
gg_rowb:
    mov     edx, edx
%ifdef QWEN35
    cmp     ecx, CR_FIRST
    jae     cr_rowb
%endif
    mov     ecx, ecx
    ROW_RS  rax, rdx, rcx
    ret
; the engine's rows are as long as the file's of the type that they come from
%macro RS_IS 2
%assign rs_n %1
%if RS_BY_%[rs_n] * MR_TN_%2 != 256 * MR_TB_%2
%error "row_sizes.inc: another size than model_rules.inc has"
%endif
%endmacro
    RS_IS   ET_Q8, Q8_0
    RS_IS   ET_Q8G, Q8_0
    RS_IS   ET_Q4K, Q4_K
    RS_IS   ET_Q4G, Q4_K
    RS_IS   ET_Q6K, Q6_K
    RS_IS   ET_Q5, Q5_0
    RS_IS   ET_Q5G, Q5_0
    RS_IS   ET_Q40, Q4_0
    RS_IS   ET_NV, NVFP4
    RS_IS   ET_MX, MXFP4
    RS_IS   ET_MXG, MXFP4

; gg_e_dup(edi = record, esi = rows, edx = K, ecx = engine type), pass 2,
; before the tensor's own gg_e_mat: gg_rows writes its rows a second time, in
; that type, at gg_wpos (one read of the file for both); gg_wpos moves on
gg_e_dup:
    push    rbx
    push    r12
    mov     ebx, esi
    mov     r12d, edx
    push    rcx
    call    gg_rec
    pop     rcx
    mov     rdx, [rel gg_wpos]
    mov     [rax + TN_DUP], rdx
    mov     [rax + TN_DUPT], rcx
    mov     edx, r12d
    call    gg_rowb
    imul    rax, rbx
    add     [rel gg_wpos], rax
    pop     r12
    pop     rbx
    ret

; gg_e_qhalf(esi = 0 for the q rows, head_dim for the gate rows) of attn_q (Qwen3.5,
; record r12 + K_Q): per head, head_dim rows from row 2 * head_dim * h + esi, in
; weight type gg_qh_t
gg_e_qhalf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r13d, esi
    lea     r14d, [r12 + K_Q]
    mov     ebx, [rel gg_hdr + GH_HEADS]
    mov     ebp, [rel gg_hdr + GH_HEAD_DIM]
    xor     r12d, r12d                  ; head
.lp:
    cmp     r12d, ebx
    jae     .done
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     edi, r14d
    lea     esi, [r12 + r12]
    imul    esi, ebp
    add     esi, r13d
    mov     edx, ebp
    mov     ecx, [rel gg_hdr + GH_DIM]
    mov     r8d, [rel gg_qh_t]
    call    gg_rows
.adv:
    mov     edx, [rel gg_hdr + GH_DIM]
    mov     ecx, [rel gg_qh_t]
    call    gg_rowb
    imul    rax, rbp
    add     [rel gg_wpos], rax
    FILLS
    inc     r12d
    jmp     .lp
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_conv(edi = record): ssm_conv1d, F32 [channel][tap] in the file, [tap][channel] in the image
gg_e_conv:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, [rel gg_hdr + GH_LIN_KH]
    imul    ebp, [rel gg_hdr + GH_LIN_KD]
    add     ebp, ebp
    mov     eax, [rel gg_hdr + GH_LIN_VH]
    imul    eax, [rel gg_hdr + GH_LIN_VD]
    add     ebp, eax                    ; channels
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, GT_F32
    mov     edx, LIN_CONV_V
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rdi, rax
    xor     esi, esi
    mov     rdx, [rax + TN_BYTES]
    call    gg_src
    mov     rsi, rax
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    xor     ecx, ecx                    ; channel
.ch:
    cmp     ecx, ebp
    jae     .adv
    xor     edx, edx                    ; tap
.tap:
    mov     eax, [rsi]
    add     rsi, 4
    mov     r8d, edx
    imul    r8d, ebp
    add     r8d, ecx
    mov     [rdi + r8*4], eax
    inc     edx
    cmp     edx, LIN_CONV_V
    jb      .tap
    inc     ecx
    jmp     .ch
.adv:
    imul    eax, ebp, LIN_CONV_V * 4
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; gg_e_fmat(edi = record, esi = rows, edx = K): a matrix (ssm_beta, ssm_alpha) as float32,
; the file's values (not requantized). One that is F32 goes as it is, however long its rows are; the others go through a buffer
gg_e_fmat:
%if GG_D2
    call    gg_rec                      ; (leaf: keeps edi, esi, edx)
    cmp     qword [rax + TN_TYPE], GT_F32
    jne     .other
    xchg    esi, edx
    jmp     gg_e_f32m
.other:
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     ebp, esi
    mov     r12d, edx
    push    rsi
    push    rsi
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, -1
    mov     edx, r12d
    mov     ecx, ebp
    call    gg_tensor
    jmp     .adv
.write:
    call    gg_rec
    mov     rbx, rax
    xor     r13d, r13d                  ; offset in the tensor
    mov     r14, [rel gg_img]
    add     r14, [rel gg_wpos]
.row:
    test    ebp, ebp
    jz      .done
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, [rbx + TN_SRS]
    add     r13, rdx
    call    gg_src
    mov     rsi, rax
    mov     rdi, r14
    mov     edx, r12d
    mov     ecx, [rbx + TN_TYPE]
    call    gg_frow
    lea     r14, [r14 + r12*4]
    dec     ebp
    jmp     .row
.done:
.adv:
    pop     rax                         ; rows
    pop     rax
    imul    eax, r12d
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef QWEN35
; gg_e_baf(esi = 0 beta, 1 alpha): qwen3next ssm_ba [dim, 2 Hv] (record r12 + K_BA),
; per key head the beta rows of its r value heads, then their alpha rows: the Hv rows
; of one part as float32, the file's values (aarch64/gguf.s gg_item_ba): value head i
; is file row (i / r) * 2r + part * r + i % r
%assign mr_lay LAY_Q35
gg_e_baf:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r15d, esi                   ; part
    MR_READ MR_P_next_ba
    lea     ebx, [r12 + K_BA]
    mov     ebp, [rel gg_hdr + GH_LIN_VH]    ; Hv
    mov     r13d, [rel gg_hdr + GH_DIM]      ; K
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     eax, ebp
    xor     edx, edx
    div     dword [rel gg_hdr + GH_LIN_KH]
    mov     r14d, eax                   ; r
    mov     edi, ebx
    call    gg_rec
    mov     [rsp + 8], rax
    mov     r12, [rel gg_img]
    add     r12, [rel gg_wpos]
    mov     dword [rsp], 0
.row:
    mov     eax, [rsp]
    cmp     eax, ebp
    jae     .adv
    xor     edx, edx
    div     r14d
    imul    eax, r14d
    add     eax, eax
    add     eax, edx
    mov     ecx, r15d
    imul    ecx, r14d
    add     eax, ecx                    ; its row in the file
    mov     rdi, [rsp + 8]
    mov     rdx, [rdi + TN_SRS]
    imul    rax, rdx
    mov     rsi, rax
    call    gg_src
    mov     rsi, rax
    mov     r8, [rsp + 8]
    mov     rdi, r12
    mov     edx, r13d
    mov     ecx, [r8 + TN_TYPE]
    call    gg_frow
    lea     r12, [r12 + r13*4]
    inc     dword [rsp]
    jmp     .row
.adv:
    mov     eax, ebp
    imul    eax, r13d
    shl     rax, 2
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gg_e_fvec(edi = record, esi = floats): a vector of any type as float32, the file's
; values (qwen3next's ffn_gate_inp_shexp: F16 or BF16)
gg_e_fvec:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebx, edi
    mov     ebp, esi
    cmp     byte [rel gg_dry], 0
    je      .write
    mov     esi, -1
    mov     edx, ebp
    xor     ecx, ecx
    call    gg_tensor
    mov     edi, ebx                    ; (gg_tensor checked no bytes for a vector)
    call    gg_rec
    mov     rcx, [rax + TN_SRS]
    mov     [rax + TN_BYTES], rcx
    add     rcx, [rax + TN_AT]
    cmp     rcx, [rel ld_size]
    ja      .range
    jmp     .adv
.write:
    mov     edi, ebx
    call    gg_rec
    mov     rbx, rax
    mov     rdi, rax
    xor     esi, esi
    mov     rdx, [rax + TN_BYTES]
    call    gg_src
    mov     rsi, rax
    mov     ecx, [rbx + TN_TYPE]
    mov     rdi, [rel gg_img]
    add     rdi, [rel gg_wpos]
    mov     edx, ebp
    call    gg_frow
.adv:
    lea     rax, [rbp*4]
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret
.range:
    FAIL    gg_e_range

; gg_e_ssmin (qwen3next files from before llama.cpp split it; record r12 + K_SSMIN):
; W_proj from ssm_in, whose rows are per key head q (D), k (D), v (r D), z (r D):
; every key head's q rows, then their k rows, v rows, z rows (aarch64/gguf.s: four
; runs of blocks), in the tensor's weight type
gg_e_ssmin:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    MR_READ MR_P_next_in
    lea     ebx, [r12 + K_SSMIN]
    mov     r13d, [rel gg_hdr + GH_LIN_KD]  ; D
    mov     eax, [rel gg_hdr + GH_LIN_VH]
    xor     edx, edx
    div     dword [rel gg_hdr + GH_LIN_KH]
    imul    eax, r13d
    mov     r14d, eax                   ; r D
    lea     ebp, [r13 + r14]
    add     ebp, ebp                    ; a key head's rows: 2D + 2 r D
    mov     edi, ebx
    call    gg_et35
    mov     r15d, ecx
    mov     edi, ecx
    mov     esi, ebp
    imul    esi, [rel gg_hdr + GH_LIN_KH]
    call    gg_run
    xor     r12d, r12d                  ; part: q, k, v, z
.part:
    cmp     r12d, 4
    jae     .done
    xor     eax, eax                    ; its first row in a key head's, its rows
    mov     ecx, r13d
    cmp     r12d, 1
    jne     .p2
    mov     eax, r13d
.p2:
    cmp     r12d, 2
    jne     .p3
    lea     eax, [r13 + r13]
    mov     ecx, r14d
.p3:
    cmp     r12d, 3
    jne     .set
    lea     eax, [r13*2 + r14]
    mov     ecx, r14d
.set:
    mov     [rsp + 16], rax
    mov     [rsp + 24], rcx
    mov     dword [rsp + 8], 0
.grp:
    mov     eax, [rsp + 8]
    cmp     eax, [rel gg_hdr + GH_LIN_KH]
    jae     .next_part
    cmp     byte [rel gg_dry], 0
    jne     .adv
    mov     edi, ebx
    mov     esi, eax
    imul    esi, ebp
    add     esi, [rsp + 16]
    mov     edx, [rsp + 24]
    mov     ecx, [rel gg_hdr + GH_DIM]
    mov     r8d, r15d
    call    gg_rows
.adv:
    mov     eax, [rel gg_hdr + GH_DIM]  ; bytes of an engine row: K or K / 2, then K / 16
    mov     ecx, eax
    shr     ecx, 4
    test    r15d, r15d
    jz      .q8
    shr     eax, 1
.q8:
    add     eax, ecx
    imul    eax, [rsp + 24]
    add     [rel gg_wpos], rax
    FILLS
    inc     dword [rsp + 8]
    jmp     .grp
.next_part:
    inc     r12d
    jmp     .part
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%assign mr_lay LAY_STD
%endif

; ----------------------------------------------------------------------------
; gg_rows(edi = record, esi = first row, edx = rows, ecx = K, r8d = engine
; type): engine rows of a checked tensor at the image's gg_wpos, and at its
; second place (gg_e_dup) if it has one
; rbx = the record, r14 = offset in the tensor, r15 = bytes of a file row
; ----------------------------------------------------------------------------
gg_rows:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; +0 destination, +8 bytes of its row, +16 second
    cmp     ecx, MODEL_MAX_K            ; (gg_tensor has refused it: the buffers for one row are so long)
    ja      .range
    mov     ebp, edx                    ; rows    ; destination or 0, +24 bytes of its row,
    mov     r12d, ecx                   ; K       ; +32 the file row
    mov     r13d, r8d                   ; engine type
    call    gg_rec
    mov     rbx, rax
    mov     r15, [rbx + TN_SRS]
    mov     r14d, esi
    mov     edx, r12d
    mov     ecx, r13d
    call    gg_rowb
    mov     [rsp + 8], rax
    imul    rax, rbp                    ; all of it lies in the image
    add     rax, [rel gg_wpos]
    jc      .range
    cmp     rax, [rel gg_imgsz]
    ja      .range
    mov     rax, [rel gg_img]
    add     rax, [rel gg_wpos]
    mov     [rsp], rax
    mov     qword [rsp + 16], 0
    cmp     qword [rbx + TN_DUP], 0
    je      .one
    mov     edx, r12d
    mov     ecx, [rbx + TN_DUPT]
    call    gg_rowb
    mov     [rsp + 24], rax
    lea     rcx, [r14 + rbp]            ; and so do the rows at the second place
    imul    rcx, rax
    add     rcx, [rbx + TN_DUP]
    jc      .range
    cmp     rcx, [rel gg_imgsz]
    ja      .range
    imul    rax, r14
    add     rax, [rbx + TN_DUP]
    add     rax, [rel gg_img]
    mov     [rsp + 16], rax
.one:
    imul    r14, r15
.lp:
    test    ebp, ebp
    jz      .done
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r15
    call    gg_src
    mov     [rsp + 32], rax
    mov     rsi, rax
    mov     rdi, [rsp]
    mov     edx, r12d
%if GH_ON
    cmp     r13d, ET_Q40
    je      .q40
%endif
%ifdef QWEN35
    cmp     r13d, CR_FIRST
    jae     .cr
%endif
%if XG_ON
    cmp     r13d, ET_Q8G
    jae     .grp
%endif
    mov     ecx, [rbx + TN_TYPE]
    mov     r8d, r13d
    call    gg_row
    mov     rax, [rsp + 8]
    add     [rsp], rax
    mov     rdi, [rsp + 16]
    test    rdi, rdi
    jz      .next
    mov     rsi, [rsp + 32]
    mov     edx, r12d
    mov     ecx, [rbx + TN_TYPE]
    mov     r8d, [rbx + TN_DUPT]
    call    gg_row
    mov     rax, [rsp + 24]
    add     [rsp + 16], rax
.next:
    add     r14, r15
    dec     ebp
    jmp     .lp
%if GH_ON
.q40:                                   ; [rsp] = its group (a stack has whole ones)
    mov     ecx, ebp
    neg     ecx
    and     ecx, 15
    call    gg_q40g_row
%endif
%ifdef QWEN35
.cr:
    mov     ecx, ebp
    neg     ecx
    and     ecx, 15
    mov     r8d, r13d
    mov     r9d, [rbx + TN_TYPE]
    call    gg_cr_row
%endif
%if XG_ON
.gnext:
    lea     eax, [rbp - 1]
    test    al, 15
    jnz     .next
    mov     rax, [rsp + 8]
    shl     rax, 4
    add     [rsp], rax
    jmp     .next
.grp:                                   ; the row as ever, then into its lane
%if GH_ON
    cmp     r13d, ET_Q5G
    je      .grp5
%endif
    lea     rdi, [rel gg_gbuf]
    mov     ecx, [rbx + TN_TYPE]
    xor     r8d, r8d
    cmp     r13d, ET_Q8G
    je      .grow
    mov     r8d, ET_Q4K
.grow:
    call    gg_row
    lea     rsi, [rel gg_gbuf]
    mov     rdi, [rsp]
    mov     edx, r12d
    mov     ecx, ebp
    neg     ecx
    and     ecx, 15
    lea     rax, [rel gg_q8g_row]
    lea     r8, [rel gg_q4g_row]
    cmp     r13d, ET_Q8G
    cmovne  rax, r8
    call    rax
    jmp     .gnext
%if GH_ON
.grp5:
    cmp     qword [rbx + TN_TYPE], GT_Q4_0 ; (beside another type: first as Q5_0 blocks)
    jne     .g5
    lea     rdi, [rel gg_gbuf]
    call    gg_q40_q50
    lea     rsi, [rel gg_gbuf]
.g5:
    mov     rdi, [rsp]
    mov     edx, r12d
    mov     ecx, ebp
    neg     ecx
    and     ecx, 15
    call    gg_q5g_row
    jmp     .gnext
%endif
%endif
.done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.range:
    FAIL    gg_e_range

; gg_row8(rsi = file row, rdi = Q8_0 row, edx = K, ecx = GGUF type): a type and a K that fit (gg_frowb)
global gg_row8
gg_row8:
    lea     r8, [rel gg_ibuf]
    jmp     gg_to_q8                    ; (gguf_rows.inc)

; gg_row(rsi = file row, rdi = engine row, edx = K, ecx = GGUF type, r8d = engine type)
gg_row:
    cmp     r8d, ET_Q6K
    je      .q6
%if GH_ON
    cmp     r8d, ET_Q5
    je      .q5
%endif
    test    r8d, r8d
    jnz     gg_q4k_row                  ; Q4_K kept (the group is Q4_K)
    lea     r8, [rel gg_ibuf]
    jmp     gg_to_q8                    ; (gguf_rows.inc)
.q6:                                    ; Q6_K kept: the file's row
    mov     ecx, edx
    shr     ecx, 8
    imul    ecx, ecx, 210
    rep     movsb
    ret
%if GH_ON
.q5:
    cmp     ecx, GT_Q4_0
    jne     gg_q5p_row                  ; Q5_0 kept, its bits rearranged
    push    rdi                         ; Q4_0: first as the file's Q5_0 blocks would be
    push    rdx
    lea     rdi, [rel gg_fbuf]
    call    gg_q40_q50
    pop     rdx
    pop     rdi
    lea     rsi, [rel gg_fbuf]
    jmp     gg_q5p_row

; gg_q40_q50(rsi = file row, rdi = out, edx = K): Q4_0 blocks (fp16 d, 16 bytes:
; weight j = d * (c - 8) in the low nibble of byte j, weight 16 + j in the high
; one) as Q5_0 blocks of the same weights: q = c + 8, so its low nibble is
; c ^ 8 and its high bit c's bit 3; the block's own d. Leaf; clobbers rax, rcx,
; rsi, rdi, ymm0, ymm1.
gg_q40_q50:
    mov     ecx, edx
    shr     ecx, 5
.b:
    movzx   eax, word [rsi]
    mov     [rdi], ax
    vmovdqu xmm0, [rsi + 2]
    vpsllw  xmm1, xmm0, 4               ; bit 7 of byte j: bit 3 of weight j's code
    vinserti128 ymm1, ymm1, xmm0, 1     ; and of weight 16 + j's
    vpmovmskb eax, ymm1
    mov     [rdi + 2], eax
    vpxor   xmm0, xmm0, [rel gg_c88]
    vmovdqu [rdi + 6], xmm0
    add     rsi, 18
    add     rdi, 22
    dec     ecx
    jnz     .b
    vzeroupper
    ret

; gg_q5p_row(rsi = file row, rdi = engine row, edx = K): Q5_0 blocks as the
; engine's Q5_0 rows (matmul.asm, ET_Q5): the low nibbles of four blocks to
; 64 bytes (blocks 4u, 4u+1 low, 4u+2, 4u+3 high), past the last whole four
; two blocks to 32 bytes and an odd last block's 16 bytes as they are; then
; each block's high bits inverted, then each block's d. No arithmetic on the
; values. Leaf; clobbers rax, rcx, rdx, rsi, rdi, r8-r11, ymm0-ymm4.
gg_q5p_row:
    push    rbx
    mov     ebx, edx
    shr     ebx, 5                      ; nb
    mov     r8d, ebx
    shl     r8d, 4
    add     r8, rdi                     ; high bits
    lea     r9, [r8 + rbx*4]            ; scales
    xor     ecx, ecx
    mov     r10, rsi
.hd:                                    ; each block's high bits and d
    mov     eax, [r10 + 2]
    not     eax
    mov     [r8 + rcx*4], eax
    mov     ax, [r10]
    mov     [r9 + rcx*2], ax
    add     r10, 22
    inc     ecx
    cmp     ecx, ebx
    jb      .hd
    vpbroadcastb ymm4, [rel gg_c0f]
    mov     r11d, ebx
    and     r11d, -4                    ; blocks in whole fours
    xor     ecx, ecx
%macro GG_Q5N 2                         ; ymm%1 = block's 32 nibbles (file block at %2)
    vmovdqu xmm%1, [%2 + 6]
    vpsrlw  xmm3, xmm%1, 4
    vinserti128 ymm%1, ymm%1, xmm3, 1
    vpand   ymm%1, ymm%1, ymm4
%endmacro
.four:
    cmp     ecx, r11d
    jae     .rest
    GG_Q5N  0, rsi
    GG_Q5N  1, rsi + 22
    GG_Q5N  2, rsi + 44
    vpsllw  ymm2, ymm2, 4
    vpor    ymm0, ymm0, ymm2            ; blocks 0 | 2
    GG_Q5N  2, rsi + 66
    vpsllw  ymm2, ymm2, 4
    vpor    ymm1, ymm1, ymm2            ; blocks 1 | 3
    vmovdqu [rdi], ymm0
    vmovdqu [rdi + 32], ymm1
    add     rsi, 88
    add     rdi, 64
    add     ecx, 4
    jmp     .four
.rest:
    mov     eax, ebx
    sub     eax, ecx
    cmp     eax, 2
    jb      .odd
    GG_Q5N  0, rsi
    GG_Q5N  1, rsi + 22
    vpsllw  ymm1, ymm1, 4
    vpor    ymm0, ymm0, ymm1
    vmovdqu [rdi], ymm0
    add     rsi, 44
    add     rdi, 32
    sub     eax, 2
.odd:
    test    eax, eax
    jz      .done
    vmovdqu xmm0, [rsi + 6]
    vmovdqu [rdi], xmm0
.done:
    vzeroupper
    pop     rbx
    ret
%endif

%if GH_ON
; gg_q40g_row(rsi = file row, rdi = its group, edx = K, ecx = its place there,
; 0 .. 15): a Q4_0 row into its lane of a group of 16 (matmul_q40.inc), the
; codes' bytes and d as they are. Leaf; clobbers rax, rcx, rdx, rsi, rdi,
; r8-r11.
gg_q40g_row:
    shr     edx, 5                      ; blocks
    mov     r8d, ecx
.u:
    mov     r9d, 4                      ; four blocks, or those left
    cmp     edx, r9d
    cmovb   r9d, edx
    mov     r10d, r9d
    shl     r10d, 8
    add     r10, rdi                    ; their scales
    mov     r11d, r9d
.b:
    movzx   eax, word [rsi]
    mov     [r10 + r8*2], ax
%assign gg_z 0
%rep 4
    mov     eax, [rsi + 2 + 4*gg_z]
    mov     [rdi + r8*4 + 64*gg_z], eax
%assign gg_z gg_z + 1
%endrep
    add     rsi, 18
    add     rdi, 256
    add     r10, 32
    dec     r11d
    jnz     .b
    mov     rdi, r10
    sub     edx, r9d
    jnz     .u
    ret
%endif

%if XG_ON
; gg_q8g_row, gg_q4g_row(rsi = engine row, rdi = its group, edx = K, ecx = its
; place there, 0 .. 15): a Q8_0 (Q4_K) row into its lane of a group of 16
; (matmul_q40.inc; matmul_q4g.inc). Leaf; clobbers rax, rcx, rdx, rsi, rdi, r8-r11.
gg_q8g_row:
    push    rbx
    mov     r8d, ecx
    mov     ebx, edx
    add     rbx, rsi                    ; its scales
    shr     edx, 5                      ; blocks
.u:
    mov     r9d, 4                      ; four blocks, or those left
    cmp     edx, r9d
    cmovb   r9d, edx
    mov     r10d, r9d
    shl     r10d, 9
    add     r10, rdi                    ; their scales
    mov     r11d, r9d
.b:
    movzx   eax, word [rbx]
    mov     [r10 + r8*2], ax
%assign gg_z 0
%rep 8
    mov     eax, [rsi + 4*gg_z]
    xor     eax, 0x80808080             ; (c + 128)
    mov     [rdi + r8*4 + 64*gg_z], eax
%assign gg_z gg_z + 1
%endrep
    add     rsi, 32
    add     rbx, 2
    add     rdi, 512
    add     r10, 32
    dec     r11d
    jnz     .b
    mov     rdi, r10
    sub     edx, r9d
    jnz     .u
    pop     rbx
    ret
; gg_q5g_row, the same from a row of the file's Q5_0 blocks (matmul_q40.inc q5g_rows)
gg_q5g_row:
    push    rbx
    push    r12
    mov     r8d, ecx
    shr     edx, 5                      ; blocks
.u:
    mov     r9d, 4                      ; four blocks, or those left
    cmp     edx, r9d
    cmovb   r9d, edx
    imul    r10d, r9d, 320
    add     r10, rdi                    ; their scales
    mov     r11d, r9d
.b:
    movzx   eax, word [rsi]
    mov     [r10 + r8*2], ax
%assign gg_z 0
%rep 4
    mov     eax, [rsi + 6 + 4*gg_z]
    mov     [rdi + r8*4 + 64*gg_z], eax
%assign gg_z gg_z + 1
%endrep
    mov     ebx, [rsi + 2]              ; the fifth bits: four to each vector's mask
    mov     r12d, r8d
    shr     r12d, 1
    lea     r12, [rdi + r12 + 256]      ; the byte of the row (two rows each)
    mov     ecx, r8d
    and     ecx, 1
    shl     ecx, 2
%assign gg_z 0
%rep 8
    mov     eax, ebx
    and     eax, 15
    shl     eax, cl
    test    ecx, ecx
    jnz     .fb%[gg_z]
    mov     byte [r12 + 8*gg_z], 0
.fb%[gg_z]:
    or      [r12 + 8*gg_z], al
    shr     ebx, 4
%assign gg_z gg_z + 1
%endrep
    add     rsi, 22
    add     rdi, 320
    add     r10, 32
    dec     r11d
    jnz     .b
    mov     rdi, r10
    sub     edx, r9d
    jnz     .u
    pop     r12
    pop     rbx
    ret
gg_q4g_row:
    mov     r8d, ecx
    lea     rdi, [rdi + r8*4]
    mov     r9d, edx
    shr     r9d, 1
    add     r9, rsi                     ; its headers
    shr     edx, 8
.sb:
    mov     r10d, 32
.c:
    mov     eax, [rsi]
    mov     [rdi], eax
    add     rsi, 4
    add     rdi, 64
    dec     r10d
    jnz     .c
%assign gg_z 0
%rep 4
    mov     eax, [r9 + 4*gg_z]
    mov     [rdi + 64*gg_z], eax
%assign gg_z gg_z + 1
%endrep
    add     r9, 16
    add     rdi, 256
    dec     edx
    jnz     .sb
    ret
%endif

%ifdef QWEN35
; gg_unfuse(): some converters store two matrices one below the other as one tensor (model_rules.inc MR_JOIN: attn_qkv and attn_gate
; as attn_qkv_gate). A matrix lies in the file row by row, so each is two records of the ones that the engine knows.
; A shape that doesn't fit stays in one piece, and is refused as such.
gg_unfuse:
    push    rbx
    push    r12
    push    r13
    push    r14
    lea     rbx, [rel gg_tens]
    mov     r12d, MODEL_MAX_LAYERS
.layer:
    lea     r14, [rel gg_joins]
.join:
    movsxd  rdi, dword [r14]
    test    rdi, rdi
    js      .next
    imul    rdi, rdi, TN_SIZE
    mov     r10d, [r14 + 4]
    imul    r10, r10, TN_SIZE
    mov     r11d, [r14 + 8]
    imul    r11, r11, TN_SIZE
    add     rdi, rbx
    add     r10, rbx
    add     r11, rbx
    mov     r13, [rel gg_q35 + 4*8]     ; ssm.inner_size: the gate's rows
    cmp     dword [r14 + 12], JR_INNER
    je      .rows
    mov     r13, [rel g_q4k + Q4K_HC*8] ; the mixers' inject rows, one per stream
    cmp     dword [r14 + 12], JR_HC
    je      .rows
    mov     r13, [rdi + TN_D1]
    shr     r13, 1
.rows:
    call    .two
    add     r14, 16
    jmp     .join
.next:
    add     rbx, TN_PER_LAYER * TN_SIZE
    dec     r12d
    jnz     .layer
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.two:                                   ; rdi = the joined record, r10 the upper part's, r11 the lower one's, r13 rows of that
    cmp     qword [rdi + TN_SEEN], 0
    je      .ret
    mov     rax, [r10 + TN_SEEN]        ; both ways in one file: named twice
    or      rax, [r11 + TN_SEEN]
    jnz     gg_fail_meta
%assign o 0
%rep TN_SIZE / 8
    mov     rax, [rdi + o]
    mov     [r10 + o], rax
%assign o o+8
%endrep
    mov     qword [rdi + TN_SEEN], 0
    cmp     qword [r10 + TN_SEEN], 3
    jne     .ret
    test    r13, r13
    jz      .ret
    cmp     [r10 + TN_D1], r13
    jbe     .ret
    push    rdi
    mov     rsi, [r10 + TN_TYPE]
    mov     rdi, [r10 + TN_D0]
    call    gg_frowb                    ; (0: a type or a width that is refused later)
    pop     rdi
    mov     rcx, [r10 + TN_D1]
    sub     rcx, r13
    mov     [r10 + TN_D1], rcx
    mul     rcx
    jc      gg_fail_meta
    add     rax, [r10 + TN_OFF]
    jc      gg_fail_meta
    mov     [r11 + TN_OFF], rax
    mov     [r11 + TN_D1], r13
    mov     rax, [r10 + TN_TYPE]
    mov     [r11 + TN_TYPE], rax
    mov     rax, [r10 + TN_D0]
    mov     [r11 + TN_D0], rax
    mov     qword [r11 + TN_SEEN], 3
.ret:
    ret
%endif

; gg_frowb(rdi = K, esi = GGUF type) -> rax = bytes of such a row in the file, 0: no type that the loader reads, or K
; isn't whole blocks of it (qwen4.inc: the rows of the table that stays in its file). Leaf; clobbers rcx, rdx, r8, r9.
global gg_frowb
global gg_frow
gg_frowb:
    lea     rcx, [rel gg_fmt]
.t:
    movzx   edx, byte [rcx]
    cmp     edx, 0xFF
    je      .no
    cmp     edx, esi
    je      .is
    add     rcx, 4
    jmp     .t
.is:
    movzx   r8d, byte [rcx + 1]
    movzx   r9d, word [rcx + 2]
    mov     rax, rdi
    xor     edx, edx
    div     r9
    test    rdx, rdx
    jnz     .no
    imul    rax, r8
    ret
.no:
    xor     eax, eax
    ret

; gg_frow(rsi = file row, rdi = float32 out, edx = K, ecx = GGUF type): the file's values
gg_frow:
    xchg    rdi, rcx                    ; (gguf_rows.inc)
    mov     edx, edx
    jmp     gg_row_f32

%define GGUF_ASM
%include "gguf_rows.inc"

; gg_hexd(eax = a hex digit's character) -> eax = its value; anything else
; fails. Leaf; clobbers edx.
gg_hexd:
    lea     edx, [rax - '0']
    cmp     edx, 9
    jbe     .ok
    or      eax, 0x20                   ; a-f, A-F
    lea     edx, [rax - 'a']
    cmp     edx, 5
    ja      .bad
    add     edx, 10
.ok:
    mov     eax, edx
    ret
.bad:
    FAIL    gg_e_bytetok

; ----------------------------------------------------------------------------
; gg_e_tok: the tokenizer section of an .asmbin (export_weights.py's layout):
; 64-byte header {off byte table, off token offsets, off token bytes, off
; merge table}, u32 byte table[256], u32 token offsets[vocab + 1], token
; bytes, merge table 2^19 x {u64 left << 32 | right, u32 merged, u32 rank}
; (Fibonacci hash, linear probing, in merge order). A NORMAL token's
; characters are the GPT-2 byte alphabet, one byte each; control and
; user-defined tokens are their text; UNUSED entries are empty.
; ----------------------------------------------------------------------------
gg_e_tok:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    lea     rax, [rbp*4 + 4 + 1088 + 63]
    and     rax, -64
    mov     [rsp], rax                  ; token bytes at
    add     rax, [rel gg_tokbytes]
    add     rax, 63
    and     rax, -64
    mov     [rsp + 8], rax              ; merge table at
    add     rax, TOK_HT_BYTES           ; (a multiple of 64)
    cmp     byte [rel gg_dry], 0
    jne     .adv

    mov     rbx, [rel gg_img]
    add     rbx, [rel gg_wpos]          ; the section
    mov     qword [rbx], 64
    mov     qword [rbx + 8], 1088
    mov     rax, [rsp]
    mov     [rbx + 16], rax
    mov     rax, [rsp + 8]
    mov     [rbx + 24], rax
    ; ---- every token: its text into the token bytes, its string into the hash ----
    mov     r12, [rel gg_tok_off]       ; cursor in the tokens array
    mov     r13, rbx
    add     r13, [rsp]                  ; token bytes cursor
    xor     r14d, r14d                  ; id
.tk:
    cmp     r14d, ebp
    jae     .tk_done
    mov     rax, [rel gg_ptrs]
    mov     [rax + r14*8], r12
    mov     rax, r13
    sub     rax, rbx
    sub     rax, [rsp]
    mov     [rbx + 1088 + r14*4], eax
    mov     r15, [r12]                  ; length
    lea     rsi, [r12 + 8]
    mov     rax, [rel gg_tt_off]
    mov     eax, [rax + r14*4]
    cmp     eax, GG_TOK_UNUSED
    je      .tk_hash
    cmp     qword [rel gg_spm], 0
    jne     .tk_spm
    cmp     eax, GG_TOK_NORMAL
    je      .tk_bpe
.tk_text:
    mov     rdi, r13                    ; control, user-defined: the text as it is
    mov     rcx, r15
    rep     movsb
    mov     r13, rdi
    jmp     .tk_hash
.tk_bpe:
    lea     rdi, [rsi + r15]            ; end
.bpe:
    cmp     rsi, rdi
    jae     .tk_hash
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 0x80
    jb      .bpe_byte
    mov     edx, eax
    and     edx, 0xE0
    cmp     edx, 0xC0
    jne     .notbpe                     ; the alphabet ends at U+0143: two bytes at most
    cmp     rsi, rdi
    jae     .notbpe
    movzx   edx, byte [rsi]
    inc     rsi
    mov     ecx, edx
    and     ecx, 0xC0
    cmp     ecx, 0x80
    jne     .notbpe
    and     eax, 0x1F
    shl     eax, 6
    and     edx, 0x3F
    or      eax, edx
    cmp     eax, 0x100
    jb      .bpe_byte
    lea     edx, [rax - 0x100]          ; 0x100 .. 0x120: bytes 0 .. 0x20
    cmp     eax, 0x120
    jbe     .bpe_put
    lea     edx, [rax - (0x121 - 0x7F)] ; 0x121 .. 0x142: bytes 0x7F .. 0xA0
    cmp     eax, 0x142
    jbe     .bpe_put
    mov     edx, 0xAD                   ; 0x143: byte 0xAD
    cmp     eax, 0x143
    je      .bpe_put
.notbpe:
    FAIL    gg_e_notbpe
.bpe_byte:
    mov     edx, eax
.bpe_put:
    mov     [r13], dl
    inc     r13
    jmp     .bpe
.tk_spm:                                ; SentencePiece: a NORMAL token's U+2581 is a
    cmp     eax, GG_TOK_BYTE            ; space, a BYTE token <0xNN> is that byte, any
    je      .tk_byte                    ; other its text
    cmp     eax, GG_TOK_NORMAL
    jne     .tk_text
    lea     rdi, [rsi + r15]            ; end
.spm_c:
    cmp     rsi, rdi
    jae     .tk_hash
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, 0xE2
    jne     .spm_put
    mov     rcx, rdi
    sub     rcx, rsi
    cmp     rcx, 2
    jb      .spm_put
    cmp     word [rsi], 0x8196          ; E2 96 81: U+2581
    jne     .spm_put
    add     rsi, 2
    mov     eax, ' '
.spm_put:
    mov     [r13], al
    inc     r13
    jmp     .spm_c
.tk_byte:
    cmp     r15, 6
    jne     .badbyte
    cmp     word [rsi], '<0'
    jne     .badbyte
    cmp     byte [rsi + 2], 'x'
    jne     .badbyte
    cmp     byte [rsi + 5], '>'
    jne     .badbyte
    movzx   eax, byte [rsi + 3]
    call    gg_hexd
    shl     eax, 4
    mov     ecx, eax
    movzx   eax, byte [rsi + 4]
    call    gg_hexd
    or      eax, ecx
    mov     [r13], al
    inc     r13
.tk_hash:
    lea     rdi, [r12 + 8]
    mov     rsi, r15
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup                   ; -> rax = id or -1, r8 = the free slot
    test    rax, rax
    jns     .tk_next                    ; a text seen before keeps its first id
    lea     eax, [r14 + 1]
    mov     [r8], eax
.tk_next:
    lea     r12, [r12 + 8 + r15]
    inc     r14d
    jmp     .tk
.tk_done:
    mov     rax, r13
    sub     rax, rbx
    sub     rax, [rsp]
    mov     [rbx + 1088 + rbp*4], eax
    cmp     qword [rel gg_spm], 0       ; SentencePiece: its byte table (gg_spm_post)
    jne     .b2t_done

    ; ---- byte table: the token whose text is the character of byte b ----
    xor     r14d, r14d
.b2t:
    mov     eax, r14d                   ; itself if printable, else 0x100 + its rank among the others
    lea     ecx, [r14 - 0x21]
    cmp     ecx, 0x7E - 0x21
    jbe     .b2t_c
    lea     ecx, [r14 - 0xA1]
    cmp     ecx, 0xAC - 0xA1
    jbe     .b2t_c
    cmp     r14d, 0xAE
    jae     .b2t_c
    lea     eax, [r14 + 0x100]          ; 0 .. 0x20
    cmp     r14d, 0x20
    jbe     .b2t_c
    lea     eax, [r14 + 0x121 - 0x7F]   ; 0x7F .. 0xA0
    cmp     r14d, 0xA0
    jbe     .b2t_c
    mov     eax, 0x143                  ; 0xAD
.b2t_c:
    lea     rdi, [rsp + 16]
    cmp     eax, 0x80
    jae     .b2t_2
    mov     [rdi], al
    mov     esi, 1
    jmp     .b2t_look
.b2t_2:
    mov     ecx, eax
    shr     ecx, 6
    or      ecx, 0xC0
    mov     [rdi], cl
    and     eax, 0x3F
    or      eax, 0x80
    mov     [rdi + 1], al
    mov     esi, 2
.b2t_look:
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    jns     .b2t_ok
    cmp     qword [rel gg_arch], GA_LLAMA ; llama, qwen2, granite: a byte without a token
    jb      .nobyte                     ; (SmolLM2 and Granite have none for 0xC0, 0xF5..,
.b2t_ok:                                ; which UTF-8 never has) is dropped: -1 (tok_bpe_piece)
    mov     [rbx + 64 + r14*4], eax
    inc     r14d
    cmp     r14d, 256
    jb      .b2t
.b2t_done:

    ; ---- merge table ----
    mov     rdi, rbx
    add     rdi, [rsp + 8]
    mov     [rsp + 8], rdi              ; (now its address)
    mov     ecx, MODEL_HT_MASK + 1
    mov     rax, 0xFFFFFFFF00000000     ; merged 0, rank empty
.ht0:
    mov     qword [rdi], 0
    mov     [rdi + 8], rax
    add     rdi, 16
    dec     ecx
    jnz     .ht0
    mov     rax, [rel gg_mg_off]
    mov     [rel gg_pos], rax
    mov     r15, [rel gg_mg_n]
%if ARCH_GG
    cmp     qword [rel gg_gm4], 0       ; gemma4: its merges go by pair into SPM_RANK
    je      .mg_bpe                     ; (gg_gm_ranks), none into this table
    xor     r15d, r15d
.mg_bpe:
%endif
    cmp     r15, GG_MAX_MERGES          ; three quarters full at most: probing stays short
    ja      .merges
    xor     r14d, r14d                  ; rank
.mg:
    cmp     r14, r15
    jae     .mg_done
    call    gg_str                      ; "left right"
    xor     ecx, ecx
.sp:
    cmp     rcx, rdx
    jae     .mg_bad
    cmp     byte [rax + rcx], ' '
    je      .sp_ok
    inc     rcx
    jmp     .sp
.sp_ok:
    mov     [rsp + 16], rax             ; left, its length
    mov     [rsp + 24], rcx
    lea     rsi, [rax + rcx + 1]
    mov     [rsp + 32], rsi             ; right, its length
    sub     rdx, rcx
    dec     rdx
    mov     [rsp + 40], rdx
    mov     rdi, rax
    mov     rsi, rcx
    xor     edx, edx
    xor     ecx, ecx
    call    gg_mlookup
    test    rax, rax
    js      .mg_bad
    mov     r12, rax                    ; left id
    mov     rdi, [rsp + 32]
    mov     rsi, [rsp + 40]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_mlookup
    test    rax, rax
    js      .mg_bad
    mov     r13, rax                    ; right id
    mov     rdi, [rsp + 16]
    mov     rsi, [rsp + 24]
    mov     rdx, [rsp + 32]
    mov     rcx, [rsp + 40]
    call    gg_mlookup                   ; the two joined
    test    rax, rax
    js      .mg_bad
    shl     r12, 32
    or      r12, r13                    ; key
    mov     rcx, FIB_MULT_64
    mov     rdx, r12
    imul    rdx, rcx
    shr     rdx, HT_SHIFT
    mov     rdi, [rsp + 8]
    xor     r11d, r11d
.probe:
    mov     rcx, rdx
    shl     rcx, 4
    cmp     dword [rdi + rcx + HT_RANK], HT_EMPTY_RANK
    je      .slot
    PROBED
    inc     edx
    and     edx, MODEL_HT_MASK
    jmp     .probe
.slot:
    mov     [rdi + rcx + HT_KEY], r12
    mov     [rdi + rcx + HT_MERGED], eax
    mov     [rdi + rcx + HT_RANK], r14d
    inc     r14
    jmp     .mg
.mg_done:
    mov     rdi, [rsp + 8]
    add     rdi, HT_RANK
    TABLE_RUNS MODEL_HT_MASK + 1, 16, HT_EMPTY_RANK
    ; ---- the ids the engine has built in must be these tokens (Qwen3; the ids
    ; of a Qwen3.5 file are where gg_parse found the texts) ----
    cmp     qword [rel gg_arch], GA_QWEN3 ; (llama, qwen2: gg_tpl_compile)
    jne     .write_done
    lea     r12, [rel gg_specials]
.spc:
    mov     eax, [r12]
    test    eax, eax
    jz      .write_done
    cmp     eax, ebp
    jae     .specials
    mov     ecx, [rbx + 1088 + rax*4]
    mov     edx, [rbx + 1088 + rax*4 + 4]
    sub     edx, ecx                    ; length
    mov     rdi, rbx
    add     rdi, [rsp]
    add     rdi, rcx
    movzx   ecx, byte [r12 + 4]         ; {u32 id, u8 length, text}
    lea     r8, [r12 + 5]
    mov     rsi, rdx
    mov     rdx, r8
    call    gg_eq
    test    eax, eax
    jz      .specials
    movzx   ecx, byte [r12 + 4]
    lea     r12, [r12 + 5 + rcx]
    jmp     .spc
.write_done:
    mov     rax, [rsp + 8]
    sub     rax, rbx
    add     rax, TOK_HT_BYTES
.adv:
    add     [rel gg_wpos], rax
    FILLS
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.nobyte:
    FAIL    gg_e_nobyte
.badbyte:
    FAIL    gg_e_bytetok
.slow:
    FAIL    gg_e_runs
.merges:
    FAIL    gg_e_merges
.mg_bad:
    FAIL    gg_e_merge
.specials:
    FAIL    gg_e_specials

; gg_form(r13 = the template, r14 = its bytes): the form of the prompt where a front end found it by running the file's template:
; --chat-form, or a line that tie build put in front of the template, {#- TIE's form: NN #}.  It goes in the place of what
; gg_tpl_sniff and the template's hash say: a kind of arch_tpls, or from 32 on Qwen's (docs/USAGE.md).  What it isn't in this
; build is refused as an unknown template.  Clobbers rax, rcx, rdx.
gg_form:
    mov     rax, [rel g_tpl_form]
    test    rax, rax
    jnz     .form
    cmp     r14, 18
    jb      .r
    mov     rax, [rel gg_s_form]
    mov     rcx, [rel gg_s_form + 8]
    cmp     rax, [r13]
    jne     .r
    cmp     rcx, [r13 + 8]
    jne     .r
    movzx   eax, byte [r13 + 16]
    movzx   ecx, byte [r13 + 17]
    sub     eax, '0'
    sub     ecx, '0'
    cmp     eax, 9
    ja      .r
    cmp     ecx, 9
    ja      .r
    lea     eax, [rax + rax*4]
    lea     eax, [rcx + rax*2]
    test    eax, eax
    jz      .r
.form:
    xor     ecx, ecx
    mov     [rel gg_tplh], rcx
    cmp     rax, TPL_LAST               ; (more than arch_tpls has: none of .qwen's either, up to 32)
    ja      .qwen
%if ARCH_GG
    imul    ecx, eax, (TPL_SEQS + 2) * 8 ; a number without a row there is no form of a file: as an unknown template
    lea     rdx, [rel arch_tpls]
    cmp     qword [rdx + rcx - (TPL_SEQS + 2) * 8], 0
    cmove   rax, [rdx + rcx - (TPL_SEQS + 2) * 8]
%endif
    mov     [rel gg_tplk], rax
    lea     rdx, [rel gg_templates_n]
    cmp     eax, TPL_Q3N
    je      .hash
%ifdef QWEN35
    lea     rdx, [rel gg_templates_q4]
    cmp     eax, 18
    je      .hash
%endif
.r: ret
.qwen:
    mov     [rel gg_tplk], rcx
    lea     rdx, [rel gg_templates]
    cmp     rax, 32
    je      .hash
    lea     rdx, [rel gg_templates35]
    cmp     rax, 34
    je      .hash
%ifdef QWEN35
    lea     rdx, [rel gg_templates35k]
    cmp     rax, 35                     ; Ornith 1.5
    je      .hash
    lea     rdx, [rel gg_templates35e]
    cmp     rax, 36                     ; Qwen3.8
    je      .hash
    lea     rdx, [rel gg_templates_c]
    cmp     rax, 40                     ; Qwen3-Coder-30B
    je      .hash
    sub     rax, 38                     ; Qwen3-Next, and with Qwen3-Coder's calls
    cmp     rax, 1
    ja      .r
    mov     qword [rel gg_tplk], 6
    mov     [rel g_tpl_calls], rax
%endif
    ret
.hash:
    mov     rcx, [rdx]
    mov     [rel gg_tplh], rcx
    ret

; ----------------------------------------------------------------------------
; gg_tpl_sniff(rdi template text, rsi length) -> rax = which built-in
; template stands for it (index + 1 into arch.asm arch_tpls), or 0. A llama
; or qwen2 file's template is told by the tokens it writes (gg_tpl_rules,
; first match), not by its hash: the many fine-tunes on these two bases
; reword their templates. Both builds (the Qwen3.5 build refuses such a
; file later, with its line).
; gg_find(rdi text, rsi length, rdx needle: length byte, bytes) -> eax = 1
; if the needle is in the text (a needle of length 0 always is). Leaf.
; ----------------------------------------------------------------------------
gg_tpl_sniff:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    lea     rbx, [rel gg_tpl_rules]
.rule:
    movzx   r14d, byte [rbx]            ; rule: kind, needle, needle; kind 0 ends
    test    r14d, r14d
    jz      .none
    lea     rbp, [rbx + 1]              ; the first needle
    movzx   eax, byte [rbp]
    lea     rbx, [rbp + rax + 1]        ; the second
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    call    gg_find
    mov     rbp, rbx
    movzx   ecx, byte [rbx]
    lea     rbx, [rbx + rcx + 1]        ; the next rule
    test    eax, eax
    jz      .rule
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbp
    call    gg_find
    test    eax, eax
    jz      .rule
    mov     rax, r14
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

gg_find:
    movzx   r8d, byte [rdx]
    inc     rdx
    test    r8d, r8d
    jz      .yes
    cmp     rsi, r8
    jb      .no
    mov     r9, rsi
    sub     r9, r8                      ; last start
    xor     r10d, r10d
.start:
    cmp     r10, r9
    ja      .no
    xor     ecx, ecx
.cmp:
    lea     r11, [r10 + rcx]
    mov     al, [rdi + r11]
    cmp     al, [rdx + rcx]
    jne     .adv
    inc     rcx
    cmp     rcx, r8
    jb      .cmp
.yes:
    mov     eax, 1
    ret
.adv:
    inc     r10
    jmp     .start
.no:
    xor     eax, eax
    ret

%if GH_ON
; gg_nme_et(edi = record) -> ecx = the engine type of an expert stack, al = its
; GHL_EWT byte: Q5_0 rows (ET_Q5, 1: the file's Q5_0, read natively as
; llama.cpp reads it, nemoe.inc, or its Q4_0 with the codes as Q5_0's), Q4_0
; rows in groups of 16 (ET_Q40, 2) where the layer's up and down experts are
; both Q4_0, any other type Q8_0 rows (ET_Q8, 0). With g_gg_mxg the Q5_0 and the
; Q8_0 rows are in groups too (ET_Q5G, 3; ET_Q8G, 4). r12d = the layer's first record.
; Keeps edi.
gg_nme_et:
    imul    eax, edi, TN_SIZE
    lea     rcx, [rel gg_tens]
    mov     rcx, [rax + rcx + TN_TYPE]
    cmp     rcx, GT_Q5_0
    je      .q5
    cmp     rcx, GT_Q4_0
    mov     ecx, ET_Q8
    mov     eax, 0
    jne     .ret
    imul    eax, r12d, TN_SIZE          ; (this one is Q4_0: both of them?)
    lea     rcx, [rel gg_tens]
    add     rcx, rax
    cmp     qword [rcx + K_UP_EXPS * TN_SIZE + TN_TYPE], GT_Q4_0
    jne     .q5
    cmp     qword [rcx + K_DOWN_EXPS * TN_SIZE + TN_TYPE], GT_Q4_0
    jne     .q5
    mov     ecx, ET_Q40
    mov     eax, 2
    ret
.q5:
    mov     ecx, ET_Q5
    mov     eax, 1
.ret:
    cmp     dword [rel g_gg_mxg], 0     ; AVX-512 VNNI: these in groups of 16 too
    je      .rows
    cmp     ecx, ET_Q8
    mov     ecx, ET_Q5G
    mov     eax, 3
    jne     .rows
    mov     ecx, ET_Q8G
    mov     eax, 4
.rows:
    ret

; gg_nme_ext: a nemotron_h_moe file's experts, past the Qwen3 image (gg_walk_ext;
; both passes): for each engine layer with an FFN block, from 64-byte boundaries,
; the router f32 [E][dim], exp_probs_b f32 [E], the experts' up rows [dim, F, E]
; and down rows [F, dim, E]: Q4_0 stacks as Q4_0 rows in groups (ET_Q40), Q5_0 ones
; (and a Q4_0 one beside another type) as Q5_0 rows (ET_Q5), others Q8_0
; rows (never Q4_K); their offsets in the layer's gg_gh_lt entry (GHL_ROUT ..
; GHL_EDN), their types in GHL_EWT
%assign mr_lay LAY_GH
gg_nme_ext:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    lea     rbx, [rel gg_hdr]
    mov     r14d, [rbx + GH_DIM]
    xor     ebp, ebp                    ; engine layer
.l:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .done
    lea     rax, [rel gg_nm_map]
    cmp     byte [rax + rbp*2 + 1], 0xFF
    je      .n
    imul    r12d, ebp, TN_PER_LAYER
    imul    r13d, ebp, GHL_SZ
    lea     rax, [rel gg_gh_lt]
    add     r13, rax
    MR_READ MR_P_nme_exps
    cmp     dword [rel gg_nm_mtp], 0    ; the last one is the guessing layer: its own matrix and norms
    je      .n
    lea     eax, [rbp + 1]
    cmp     eax, [rbx + GH_LAYERS]
    jb      .n
    MR_READ MR_P_q35_mtp
.n:
    inc     ebp
    jmp     .l
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%assign mr_lay LAY_STD
%endif

%if ARCH_GG
; ----------------------------------------------------------------------------
; gg_walk_ext: a llama / qwen2 file's tensors the .asmbin layout has no place
; for, past its end (gg_walk, both passes; offsets in gg_x_*): q | k | v
; biases per layer where layer 0 has them (qwen2), F32 as they are;
; rope_freqs.weight (Llama 3.1+), or a phi3 file's rope_factors_short.weight;
; output.weight as Q8_0 rows (Q4_K refused,
; as the ARM64 engine does); the whole-token hash (llama-bpe, built in pass
; 2 by gg_whole). Pass 2 then compiles the chat template (gg_tpl_compile).
; ----------------------------------------------------------------------------
gg_walk_ext:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    lea     rbx, [rel gg_hdr]
%ifdef GG_TOK_ONLY
    jmp     .whole
%endif
%if GH_ON
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: the experts (gg_nme_ext)
    jne     .no_nme
    call    gg_nme_ext
.no_nme:
%endif
    mov     r13d, [rbx + GH_HEADS]
    imul    r13d, [rbx + GH_HEAD_DIM]   ; q_dim
    mov     r14d, [rbx + GH_KV_HEADS]
    imul    r14d, [rbx + GH_HEAD_DIM]   ; kv_dim
    lea     rax, [rel gg_tens]
    cmp     qword [rax + K_BQ * TN_SIZE + TN_SEEN], 0
    je      .rope
    PAD64
    WPOS_TO [rel gg_x_bias]
    xor     ebp, ebp                    ; layer
.bias:
    cmp     ebp, [rbx + GH_LAYERS]
    jae     .rope
    imul    r12d, ebp, TN_PER_LAYER
    MR_READ MR_P_std_bias
    inc     ebp
    jmp     .bias
.rope:
    lea     rax, [rel gg_tens]
    cmp     qword [rel gg_arch], GA_PHI3
    jne     .ropef
    cmp     qword [rax + TN_ROPEF * TN_SIZE + TN_SEEN], 0
    jne     .phi3freqs                  ; (llama.cpp's phi3 reads no rope_freqs.weight)
    cmp     qword [rax + TN_ROPES * TN_SIZE + TN_SEEN], 0
    jne     .phi3facs
    cmp     qword [rax + TN_ROPEL * TN_SIZE + TN_SEEN], 0
    je      .out                        ; (the long ones alone: the short ones are missing, gg_e_vec)
.phi3facs:
    PAD64
    WPOS_TO [rel gg_x_ropeff]           ; the LongRoPE short factors: rot / 2 divisors
    mov     edi, TN_ROPES
    call    .phi3vec
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_ROPEL * TN_SIZE + TN_SEEN], 0
    je      .out
    PAD64
    WPOS_TO [rel gg_x_ropel]            ; and the long ones
    mov     edi, TN_ROPEL
    call    .phi3vec
    jmp     .out
.phi3vec:
    mov     esi, [rel gg_p3]            ; rope.dimension_count (0: the whole head)
    test    esi, esi
    cmovz   esi, [rbx + GH_HEAD_DIM]
    shr     esi, 1
    sub     rsp, 8
    call    gg_e_vec
    add     rsp, 8
    ret
.ropef:
    cmp     qword [rax + TN_ROPEF * TN_SIZE + TN_SEEN], 0
    je      .out
    PAD64
    WPOS_TO [rel gg_x_ropeff]
    mov     edi, TN_ROPEF
    mov     esi, [rbx + GH_HEAD_DIM]
    shr     esi, 1
    call    gg_e_vec
.out:
    call    gg_walk_lm
.whole:
    cmp     qword [rel gg_pre], 1       ; llama-bpe, tekken: ignore_merges
    je      .whole_on
    cmp     qword [rel gg_pre], 8
    jne     .spm
.whole_on:
    call    gg_walk_whole
.spm:
    cmp     qword [rel gg_spm], 0       ; SentencePiece: its tables (gg_spm_post)
    je      .tpl
    PAD64
    WPOS_TO [rel gg_x_spm]
    xor     eax, eax
    call    gg_spm_addrs                ; -> rax = their size
    add     [rel gg_wpos], rax
    FILLS
.tpl:
    cmp     byte [rel gg_dry], 0
    jne     .ret
    cmp     qword [rel gg_spm], 0
    je      .tpl_c
    call    gg_spm_post
.tpl_c:
    call    gg_tpl_compile
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.phi3freqs:
    FAIL    gg_e_phi3freqs

; ----------------------------------------------------------------------------
; gg_walk_lm: output.weight, when the file has one (an untied LM head: llama,
; qwen2, qwen3), as Q8_0 rows at gg_wpos (gg_x_lm); Q4_K is refused, as the
; ARM64 engine refuses it, but in a muse-glimmer file, whose forward pass has
; Q4_K rows for it (gg_lmt: their type). Both passes of gg_walk.
; ----------------------------------------------------------------------------
gg_walk_lm:
    push    rbx
    lea     rbx, [rel gg_hdr]
    lea     rax, [rel gg_tens]
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_SEEN], 0
    je      .ret
    cmp     byte [rel gg_dry], 0
    je      .mat
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .mat
%ifndef QWEN35
    cmp     qword [rel gg_muse], 0
    jne     .mat
%endif
    FAIL    gg_e_outq4
.mat:
    PAD64
    WPOS_TO [rel gg_x_lm]
    mov     edi, TN_OUT
    mov     esi, [rbx + GH_VOCAB]
    mov     edx, [rbx + GH_DIM]
    mov     ecx, ET_Q8
    mov     r8d, 1
%ifndef QWEN35
    lea     rax, [rel gg_tens]          ; Q4_K (muse-glimmer): Q4_K rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_TYPE], GT_Q4_K
    jne     .not_q4
    mov     ecx, ET_Q4K
.not_q4:
    mov     [rel gg_lmt], ecx
%endif
    lea     rax, [rel gg_tens]          ; fast mode, Q6_K: the file's rows
    cmp     qword [rax + TN_OUT * TN_SIZE + TN_TYPE], GT_Q6_K
    jne     .q8
    cmp     dword [rel g_gg_q6], 0
    je      .q8
    mov     dword [rel g_gg_lmq6], 1
    call    gg_e_q6m
    jmp     .ret
.q8:
    GG_OWN  esi
    call    gg_e_mat
    GG_OWN  0
.ret:
    pop     rbx
    ret


; gg_walk_whole (rbx = gg_hdr): the whole-token hash's place (gg_whole), both passes
gg_walk_whole:
    cmp     dword [rbx + GH_VOCAB], 1 << (TOK_WHOLE_BITS - 1) ; the hash at most half full
    jae     .ret                        ; (a vocabulary this large: merges only)
    PAD64
    WPOS_TO [rel gg_x_whole]
    cmp     byte [rel gg_dry], 0
    jne     .adv
    sub     rsp, 8
    call    gg_whole
    add     rsp, 8
.adv:
    mov     eax, 4 << TOK_WHOLE_BITS
    add     [rel gg_wpos], rax
    FILLS
.ret:
    ret

; ----------------------------------------------------------------------------
; gg_whole: llama-bpe's ignore_merges. The whole-token hash at gg_x_whole
; (2^TOK_WHOLE_BITS u32 slots of 1 + id, 0 free, zeros in a new image): every
; NORMAL token by its bytes in the image's tokenizer section, FNV-1a, linear
; probing, the first id of a text wins. tok_encode_bpe emits a
; pre-tokenizer piece that is a token as that token, as the reference
; tokenizer does (588 of Llama 3's tokens are not reachable by its merges).
; The hash of aarch64/gguf.s gg_whole.
; ----------------------------------------------------------------------------
gg_whole:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, [rel gg_img]
    mov     r12, rax
    add     r12, [rel gg_x_whole]       ; the hash
    add     rax, [rel gg_hdr + GH_OFF_TOK]
    mov     r13, rax
    add     r13, [rax + 8]              ; token offsets
    mov     r14, rax
    add     r14, [rax + 16]             ; token bytes
    mov     r15, [rel gg_tt_off]        ; token types (in the file)
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    xor     ebx, ebx                    ; id
.tok:
    cmp     ebx, ebp
    jae     .done
    cmp     dword [r15 + rbx*4], GG_TOK_NORMAL
    jne     .next
    mov     ecx, [r13 + rbx*4]
    mov     esi, [r13 + rbx*4 + 4]
    sub     esi, ecx                    ; length
    jz      .next
    lea     rdi, [r14 + rcx]            ; bytes
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    xor     r11d, r11d
.probe:
    mov     ecx, [r12 + rax*4]
    test    ecx, ecx
    jz      .put
    dec     ecx                         ; a token with these bytes already?
    mov     edx, [r13 + rcx*4]
    mov     r8d, [r13 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .step
    add     rdx, r14
    xor     r9d, r9d
.cmp:
    movzx   r10d, byte [rdx + r9]
    cmp     r10b, [rdi + r9]
    jne     .step
    inc     r9
    cmp     r9, rsi
    jb      .cmp
    jmp     .next                       ; yes: the first one keeps the slot
.step:
    PROBED
    inc     eax
    and     eax, (1 << TOK_WHOLE_BITS) - 1
    jmp     .probe
.put:
    lea     ecx, [rbx + 1]
    mov     [r12 + rax*4], ecx
.next:
    inc     ebx
    jmp     .tok
.done:
    mov     rdi, r12
    TABLE_RUNS 1 << TOK_WHOLE_BITS, 4, 0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.slow:
    FAIL    gg_e_runs

; ----------------------------------------------------------------------------
; SentencePiece (tokenizer.ggml.model llama), as aarch64/gguf.s. Its tables
; sit past the image's other gg_walk_ext items (gg_x_spm):
;   text offsets  u32[vocab + 1]   the token texts as the file has them
;   texts                          (U+2581 for a space; every token type)
;   score keys    u32[vocab]       tokenizer.ggml.scores as unsigned keys
;   text hash     u32[2^TOK_WHOLE_BITS]  text -> 1 + id, the later id wins
;   tok_spm's scratch: symbols, candidate pairs, the escaped text
; The token bytes of the tokenizer section are what the engine writes for a
; token: a NORMAL token's text with U+2581 as a space, a BYTE token's byte,
; any other token its text (gg_e_tok .tk_spm). The merge table stays empty.
;
; gg_spm_addrs(rax = address of the tables, or 0) -> rax = past their end;
; their addresses go to g_spm (SPM_TOFF .. SPM_RANK). Clobbers rcx, rdx.
; ----------------------------------------------------------------------------
gg_spm_addrs:
    mov     edx, [rel gg_hdr + GH_VOCAB]
    mov     [rel g_spm + SPM_TOFF], rax
    lea     rcx, [rdx*4 + 4 + 63]
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_TXT], rax
    mov     rcx, [rel gg_tok_txt]
    add     rcx, 63
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_KEY], rax
    lea     rcx, [rdx*4 + 63]
    and     rcx, -64
    add     rax, rcx
    mov     [rel g_spm + SPM_HASH], rax
    mov     ecx, (1 << TOK_WHOLE_BITS) - 1  ; a large vocabulary (gemma4): 2^SPM_HBITS_BIG slots
    cmp     edx, 1 << (TOK_WHOLE_BITS - 1)
    jb      .hsz
    mov     ecx, (1 << SPM_HBITS_BIG) - 1
.hsz:
    mov     [rel g_spm + SPM_HMASK], rcx
    lea     rax, [rax + rcx*4 + 4]
    mov     qword [rel g_spm + SPM_RANK], 0
%ifndef QWEN35
    cmp     qword [rel gg_gm4], 0       ; gemma4: the merges by pair
    je      .norank
    mov     [rel g_spm + SPM_RANK], rax
    add     rax, SPM_RSLOTS * 16
.norank:
%endif
    ret

; ----------------------------------------------------------------------------
; gg_spm_post (pass 2, after gg_e_tok): the SentencePiece tables from the
; file's tokens (gg_ptrs) and scores; the byte table (the token <0xNN> of
; each byte, or the token whose text is the byte, as llama.cpp's
; byte_to_token); BOS and the space prefix from tokenizer.ggml.bos_token_id
; / add_bos_token / add_space_prefix, with llama.cpp's defaults (1, yes,
; yes) where the file has none. g_spm then says SentencePiece.
; ----------------------------------------------------------------------------
gg_spm_post:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     ebp, [rel gg_hdr + GH_VOCAB]
    cmp     rbp, [rel gg_sc_n]
    jne     .scores
    mov     rax, [rel gg_img]
    add     rax, [rel gg_x_spm]
    call    gg_spm_addrs
    lea     r12, [rel g_spm]
    ; ---- texts ----
    mov     r13, [r12 + SPM_TOFF]
    mov     r14, [r12 + SPM_TXT]
    mov     r15, [rel gg_ptrs]
    xor     r8d, r8d                    ; bytes so far
    xor     ebx, ebx                    ; id
.t:
    cmp     ebx, ebp
    jae     .t_done
    mov     [r13 + rbx*4], r8d
    mov     rsi, [r15 + rbx*8]          ; {u64 length, bytes} in the file
    mov     rcx, [rsi]
    add     rsi, 8
    lea     rdi, [r14 + r8]
    add     r8, rcx
    rep     movsb
    inc     ebx
    jmp     .t
.t_done:
    mov     [r13 + rbp*4], r8d
    ; ---- scores -> keys: x ^ 0x80000000 if x >= 0, else ~x (-0 is 0) ----
    mov     rsi, [rel gg_sc_off]
    mov     rdi, [r12 + SPM_KEY]
    xor     ecx, ecx
.k:
    cmp     ecx, ebp
    jae     .k_done
    mov     eax, [rsi + rcx*4]
    cmp     eax, 0x80000000
    jne     .k_sign
    xor     eax, eax
.k_sign:
    test    eax, eax
    js      .k_neg
    xor     eax, 0x80000000
    jmp     .k_put
.k_neg:
    not     eax
.k_put:
    mov     [rdi + rcx*4], eax
    inc     ecx
    jmp     .k
.k_done:
    ; ---- the text hash ----
    mov     rcx, [r12 + SPM_HMASK]
    shr     rcx, 1
    cmp     rbp, rcx                    ; at most half full
    jae     .big
    mov     rdi, [r12 + SPM_HASH]
    mov     rcx, [r12 + SPM_HMASK]
    inc     rcx
    xor     eax, eax
    rep     stosd
    mov     r15, [r12 + SPM_HASH]
    xor     ebx, ebx                    ; id
.h:
    cmp     ebx, ebp
    jae     .h_done
    mov     ecx, [r13 + rbx*4]
    mov     esi, [r13 + rbx*4 + 4]
    sub     esi, ecx                    ; length
    jz      .h_next
    lea     rdi, [r14 + rcx]            ; bytes
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.hc:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .hc
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [r12 + SPM_HMASK]
    xor     r11d, r11d
.hp:
    mov     ecx, [r15 + rax*4]
    test    ecx, ecx
    jz      .h_put
    dec     ecx                         ; a token with this text already?
    mov     edx, [r13 + rcx*4]
    mov     r8d, [r13 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .h_step
    add     rdx, r14
    xor     r9d, r9d
.hcmp:
    movzx   r10d, byte [rdx + r9]
    cmp     r10b, [rdi + r9]
    jne     .h_step
    inc     r9
    cmp     r9, rsi
    jb      .hcmp
    jmp     .h_put                      ; yes: the later id takes the slot
.h_step:
    PROBED
    inc     eax
    and     rax, [r12 + SPM_HMASK]
    jmp     .hp
.h_put:
    lea     ecx, [rbx + 1]
    mov     [r15 + rax*4], ecx
.h_next:
    inc     ebx
    jmp     .h
.h_done:
    mov     rdi, r15
    mov     rax, [r12 + SPM_HMASK]
    inc     eax
    TABLE_RUNS eax, 4, 0
    ; ---- byte table: "<0xNN>", else the byte itself ----
    mov     r15, [rel gg_img]
    add     r15, [rel gg_hdr + GH_OFF_TOK]
    add     r15, 64                     ; u32 byte_to_tok[256]
    xor     ebx, ebx
.b:
    mov     dword [rsp], '<0x'
    mov     eax, ebx
    shr     eax, 4
    lea     rcx, [rel gg_hexdig]
    movzx   eax, byte [rcx + rax]
    mov     [rsp + 3], al
    mov     eax, ebx
    and     eax, 15
    movzx   eax, byte [rcx + rax]
    mov     [rsp + 4], al
    mov     byte [rsp + 5], '>'
    mov     rdi, rsp
    mov     esi, 6
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    jns     .b_put
    mov     [rsp], bl
    mov     rdi, rsp
    mov     esi, 1
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .nobyte
.b_put:
    mov     [r15 + rbx*4], eax
    inc     ebx
    cmp     ebx, 256
    jb      .b
    ; ---- BOS, space prefix ----
    mov     rdx, [rel gg_have]
    mov     eax, 1                      ; add_bos_token: yes unless the file says no
    bt      rdx, KEY_ADDBOS
    jnc     .bos_id
    mov     rax, [rel gg_addbos]
.bos_id:
    mov     ecx, 1                      ; bos_token_id: 1 unless the file names another
    bt      rdx, KEY_BOS
    jnc     .bos_set
    mov     rcx, [rel gg_bos]
.bos_set:
    test    rax, rax
    jz      .bos_store
    cmp     rcx, rbp
    jae     .badbos
    lea     rax, [rcx + 1]
.bos_store:
    mov     [r12 + SPM_BOS], rax
    mov     eax, 1                      ; add_space_prefix: yes unless the file says no
    bt      rdx, KEY_ADDSP
    jnc     .pfx_set
    mov     rax, [rel gg_addsp]
.pfx_set:
    mov     [r12 + SPM_PFX], rax
%ifndef QWEN35
    cmp     qword [r12 + SPM_RANK], 0   ; gemma4: its merges by pair
    je      .no_rank
    call    gg_gm_ranks
.no_rank:
%endif
    mov     qword [r12 + SPM_STRIP], 0
    mov     qword [r12 + SPM_ON], 1
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.slow:
    FAIL    gg_e_runs
.scores:
    FAIL    gg_e_scores
.big:
    FAIL    gg_e_spmbig
.nobyte:
    FAIL    gg_e_nobyte
.badbos:
    FAIL    gg_e_spmbos

%ifndef QWEN35
; ----------------------------------------------------------------------------
; gg_gm_ranks (gg_spm_post, gemma4): the merges ("left right", rank = their
; index) into SPM_RANK by token pair: slot = the pair's Fibonacci hash
; (left << 32 | right), linear probing, {left, right, 1 + rank}; the first
; merge of a pair keeps it, as llama.cpp's bpe_ranks. Ids by text through
; the SentencePiece hash just built (the later id of a text, as tok_spm
; finds it). A merge without a space after its first byte, or naming a text
; that is no token, fails; so do more merges than 3/4 of the slots.
; r12 = g_spm. Keeps r12.
; ----------------------------------------------------------------------------
gg_gm_ranks:
    push    rbx
    push    rbp
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     rdi, [r12 + SPM_RANK]
    mov     ecx, SPM_RSLOTS * 2
    xor     eax, eax
    rep     stosq
    mov     r13, [rel gg_mg_n]
    cmp     r13, SPM_RSLOTS / 4 * 3
    ja      .bad
    mov     r14, [rel gg_mg_off]        ; {u64 length, bytes} per merge (gg_parse walked them)
    xor     ebx, ebx                    ; rank
.m:
    cmp     rbx, r13
    jae     .done
    mov     rcx, [r14]
    lea     rsi, [r14 + 8]
    lea     rax, [rsi + rcx]
    mov     [rsp], rax                  ; the next merge
    mov     edx, 1                      ; the first space after the first byte
.sp:
    cmp     rdx, rcx
    jae     .bad
    cmp     byte [rsi + rdx], ' '
    je      .split
    inc     rdx
    jmp     .sp
.split:
    lea     r15, [rsi + rdx + 1]        ; right
    sub     rcx, rdx
    dec     rcx
    mov     [rsp + 8], rcx
    mov     rdi, rsi
    mov     rsi, rdx
    call    gg_spm_find
    test    rax, rax
    js      .bad
    mov     ebp, eax                    ; left id
    mov     rdi, r15
    mov     rsi, [rsp + 8]
    call    gg_spm_find
    test    rax, rax
    js      .bad
    mov     rdx, rbp                    ; key = left << 32 | right
    shl     rdx, 32
    or      rdx, rax
    mov     rcx, FIB_MULT_64
    imul    rcx, rdx
    shr     rcx, 64 - SPM_RBITS
    mov     r8, rdx
    rol     r8, 32                      ; as stored: {u32 left, u32 right}
    mov     r9, [r12 + SPM_RANK]
    xor     r11d, r11d
.probe:
    mov     r10, rcx
    shl     r10, 4
    add     r10, r9
    cmp     dword [r10 + 8], 0
    je      .put
    cmp     [r10], r8
    je      .next                       ; the pair is there: the first merge keeps it
    PROBED
    inc     ecx
    and     ecx, SPM_RSLOTS - 1
    jmp     .probe
.put:
    mov     [r10], r8
    lea     eax, [rbx + 1]
    mov     [r10 + 8], eax
.next:
    mov     r14, [rsp]
    inc     rbx
    jmp     .m
.done:
    mov     rdi, [r12 + SPM_RANK]
    add     rdi, 8
    TABLE_RUNS SPM_RSLOTS, 16, 0
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    pop     rbx
    ret
.slow:
    FAIL    gg_e_runs
.bad:
    FAIL    gg_e_gmrank

; gg_spm_find(rdi bytes, rsi length) -> rax = the token with this text in
; the SentencePiece tables (r12 = g_spm), or -1: tok_spm_find's lookup.
; Clobbers rcx, rdx, r8-r11.
gg_spm_find:
    test    rsi, rsi
    jz      .none
    mov     r9, [r12 + SPM_HASH]
    mov     r10, [r12 + SPM_TOFF]
    mov     r11, [r12 + SPM_TXT]
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
    xor     ecx, ecx
.h:
    movzx   edx, byte [rdi + rcx]
    xor     rax, rdx
    imul    rax, r8
    inc     rcx
    cmp     rcx, rsi
    jb      .h
    mov     rdx, rax
    shr     rdx, 32
    xor     rax, rdx
    and     rax, [r12 + SPM_HMASK]
.probe:
    mov     ecx, [r9 + rax*4]
    test    ecx, ecx
    jz      .none
    dec     ecx
    mov     edx, [r10 + rcx*4]
    mov     r8d, [r10 + rcx*4 + 4]
    sub     r8d, edx
    cmp     r8, rsi
    jne     .next
    add     rdx, r11
    push    rbx
    xor     r8d, r8d
.cmp:
    movzx   ebx, byte [rdx + r8]
    cmp     bl, [rdi + r8]
    jne     .ne
    inc     r8
    cmp     r8, rsi
    jb      .cmp
    pop     rbx
    mov     eax, ecx
    ret
.ne:
    pop     rbx
.next:
    inc     eax
    and     rax, [r12 + SPM_HMASK]
    jmp     .probe
.none:
    mov     rax, -1
    ret
%endif

%if ARCH_GG
; gg_form_ids: a qwen3 file whose template is a form of its own (TPL_Q3N): its token ids, as a llama file's.  Keeps what
; gg_tpl_compile keeps
gg_form_ids:
    cmp     qword [rel gg_arch], GA_QWEN3
    jne     .r
    cmp     qword [rel gg_tplk], TPL_Q3N
    jne     .r
    cmp     byte [rel gg_dry], 0
    je      gg_tpl_compile
.r: ret
%endif

; ----------------------------------------------------------------------------
; gg_tpl_compile (pass 2, after gg_e_tok): the template of gg_tplk
; (arch.asm arch_tpls) with its special tokens found by text in the
; vocabulary (gg_lookup): g_tpl_seq, and the end-of-turn ids in the header
; (GH_EOS_1 / GH_EOS_2). A text that is no token fails.
; ----------------------------------------------------------------------------
gg_tpl_compile:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rax, [rel gg_tplk]
    dec     rax
    imul    rax, rax, (TPL_SEQS + 2) * 8
    lea     rbx, [rel arch_tpls]
    add     rbx, rax                    ; the template
    lea     r12, [rel g_tpl_seq]
    xor     r13d, r13d                  ; sequence
.seq:
    mov     rbp, [rbx + r13*8]          ; source
    imul    r14, r13, TPL_ITEMS * 16
    add     r14, r12                    ; out
    mov     r15d, TPL_ITEMS - 1         ; items left (the last one stays the end)
.item:
    movzx   eax, byte [rbp]
    test    eax, eax
    jz      .seq_end
    test    r15d, r15d
    jz      .meta
    cmp     eax, 'D'                    ; today's date (tok_tpl_items)
    jne     .not_d
    mov     qword [r14], 3
    mov     qword [r14 + 8], 0
    jmp     .item_next
.not_d:
    mov     dword [rel gg_tpl_on], 0    ; 3: an item that is there with thinking on alone: kind 4 or 5
    cmp     eax, 'Y'
    jb      .kind_on
    sub     eax, 'Y' - 'S'              ; ('Y' -> 'S', 'Z' -> 'T')
    mov     dword [rel gg_tpl_on], 3
.kind_on:
    cmp     eax, 'S'
    jne     .text
    movzx   esi, byte [rbp + 1]
    lea     rdi, [rbp + 2]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .no_token
    mov     ecx, [rel gg_tpl_on]
    inc     ecx
    mov     [r14], rcx
    mov     [r14 + 8], rax
    jmp     .item_next
.no_token:                              ; a file without Gemma 4's <|think|>: no thinking, the start is its first token
    cmp     dword [rel gg_tpl_on], 0
    je      .special
    lea     r14, [r12 + 16]
    jmp     .seq_end
.text:
    mov     ecx, [rel gg_tpl_on]
    add     ecx, 2
    mov     [r14], rcx
    lea     rax, [rbp + 1]
    mov     [r14 + 8], rax
.item_next:
    add     r14, 16
    movzx   eax, byte [rbp + 1]
    lea     rbp, [rbp + rax + 2]
    dec     r15d
    jmp     .item
.seq_end:
    mov     qword [r14], 0
    mov     qword [r14 + 8], 0
    inc     r13d
    cmp     r13d, TPL_SEQS
    jb      .seq
    mov     rbp, [rbx + TPL_SEQS * 8]   ; the end-of-turn tokens
    movzx   esi, byte [rbp]
    lea     rdi, [rbp + 1]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .special
    mov     [rel gg_hdr + GH_EOS_1], eax
    mov     rbp, [rbx + TPL_SEQS * 8 + 8]
    movzx   esi, byte [rbp]
    lea     rdi, [rbp + 1]
    xor     edx, edx
    xor     ecx, ecx
    call    gg_lookup
    test    rax, rax
    js      .special
    mov     [rel gg_hdr + GH_EOS_2], eax
    cmp     qword [rel gg_tplk], TPL_INK ; Inkling 2: a front end takes <|message_model|> for the
    jne     .not_ink                    ; id after <|message_user|> (READY has room for six ids)
    lea     rcx, [rel g_tpl_seq]
    mov     rax, [rcx + 1 * TPL_ITEMS * 16 + 8]
    inc     rax
    cmp     rax, [rcx + 4 * TPL_ITEMS * 16 + 24]
    jne     .special
.not_ink:
    cmp     qword [rel gg_tplk], TPL_DS ; DeepSeek V4.1: </think> for the id after <think>
    jne     .ids_ok
    lea     rcx, [rel g_tpl_seq]
    mov     rax, [rcx + 2 * TPL_ITEMS * 16 + 24]
    inc     rax
    cmp     rax, [rcx + 4 * TPL_ITEMS * 16 + 40]
    jne     .special
.ids_ok:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.special:
    FAIL    gg_e_tplspecial
.meta:
    FAIL    gg_e_meta

; gg_publish: a llama / qwen2 image is built; its flags and the addresses
; of the gg_walk_ext items go to arch.asm (model_init cleared them before)
gg_publish:
    cmp     qword [rel gg_arch], GA_LLAMA
    jae     .fam
    cmp     qword [rel gg_arch], GA_QWEN3 ; (qwen3 with a form of its own: gg_form_ids)
    jne     .done
    cmp     qword [rel gg_tplk], TPL_Q3N
    jne     .done
    mov     qword [rel g_tok_tpl], TPL_Q3N
    jmp     .done
.fam:
    mov     rcx, [rel gg_img]
    mov     eax, AF_NO_QKNORM           ; qwen2: NeoX RoPE as Qwen3
    cmp     qword [rel gg_arch], GA_QWEN2
    je      .bias
    cmp     qword [rel gg_arch], GA_PHI3 ; phi3: NeoX RoPE on the first rot dims
    je      .bias
    or      eax, AF_NO_ROPE             ; granitehybrid: no position encoding
    cmp     qword [rel gg_arch], GA_GRANITEH
    jne     .not_gh
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: FFN up, ReLU^2, down
    je      .bias
    or      eax, AF_RELU2
    jmp     .bias
.not_gh:
    xor     eax, AF_NO_ROPE | AF_ROPE_PAIRS ; llama.cpp's llama (and granite) q / k rows: RoPE on pairs
.bias:
    mov     rdx, [rel gg_x_bias]
    test    rdx, rdx
    jz      .nobias
    or      eax, AF_QKV_BIAS
    add     rdx, rcx
.nobias:
    mov     [rel g_arch_bias], rdx
    mov     [rel g_arch_flags], rax
%macro PUB 2
    mov     rdx, [rel %1]
    test    rdx, rdx
    jz      %%z
    add     rdx, rcx
%%z:
    mov     [rel %2], rdx
%endmacro
    PUB     gg_x_ropeff, g_arch_ropeff
%if LR_ON
    PUB     gg_x_ropel, g_lr_long
    cmp     qword [rel g_lr_long], 0
    je      .no_lr
    mov     rdx, [rel gg_p3 + 16]
    mov     [rel g_lr_orig], rdx
.no_lr:
%endif
    PUB     gg_x_lm, g_arch_lm
    PUB     gg_x_whole, g_tok_whole
    mov     rdx, [rel gg_pre]
    mov     eax, 5                      ; (inkling2: gpt-4o's)
    cmp     rdx, 9
    cmove   edx, eax
    xor     eax, eax                    ; llama-bpe, gpt-4o, dbrx: \p{N}{1,3}
    cmp     rdx, 1
    sete    al
    cmp     rdx, 5
    sete    cl
    or      al, cl
    cmp     rdx, 6
    sete    cl
    or      al, cl
    cmp     rdx, 10                     ; joyai-llm
    sete    cl
    or      al, cl
    mov     [rel g_tok_num3], rax
    xor     eax, eax                    ; gpt-4o: its own expression (pretok.asm); tekken:
    cmp     rdx, 5                      ; without contractions, single digits (2)
    sete    al
    mov     ecx, 2
    cmp     rdx, 8
    cmove   eax, ecx
    mov     [rel g_tok_gpt4o], rax
    xor     eax, eax                    ; tekken: a BOS before --raw text too (llama.cpp's
    cmp     qword [rel gg_muse], 0      ; add_bos for tekken, unless the file says no);
    jne     .bos_mu                     ; muse-glimmer: where the file says so
    cmp     rdx, 8
    jne     .bos_set
    mov     rdx, [rel gg_have]
    bt      rdx, KEY_ADDBOS
    jnc     .bos_on
    cmp     qword [rel gg_addbos], 0
    je      .bos_set
    jmp     .bos_on
.bos_mu:
    mov     rdx, [rel gg_have]
    cmp     qword [rel gg_addbos], 0
    je      .bos_set
.bos_on:
    mov     ecx, 1                      ; bos_token_id (1 unless the file names another)
    bt      rdx, KEY_BOS
    jnc     .bos_id
    mov     rcx, [rel gg_bos]
.bos_id:
    cmp     ecx, [rel gg_hdr + GH_VOCAB]
    jae     .bos_set
    lea     eax, [rcx + 1]
.bos_set:
    mov     [rel g_bpe_bos], rax
    mov     rax, [rel gg_p3]          ; phi3: RoPE on the first rot dims (0: the
    cmp     eax, [rel gg_hdr + GH_HEAD_DIM] ; whole head), cos / sin times attn_factor
    jne     .rot
    xor     eax, eax
.rot:
    mov     [rel g_arch_rot], rax
    mov     eax, [rel gg_p3 + 8]
    xor     ecx, ecx
    cmp     eax, 0x3F800000             ; 1.0: nothing to scale
    cmove   eax, ecx
    mov     [rel g_arch_af], eax
    xor     eax, eax                    ; smollm, refact: digits alone, GPT-2's expression
    cmp     qword [rel gg_pre], 4
    sete    al
    mov     ecx, 2                      ; granite-docling: GPT-2's expression (2)
    cmp     qword [rel gg_pre], 7
    cmove   eax, ecx
    mov     ecx, 3                      ; joyai-llm: DeepSeek-V3's (3)
    cmp     qword [rel gg_pre], 10
    cmove   eax, ecx
    mov     [rel g_tok_gpt2], rax
    mov     eax, [rel gg_g_emb]         ; granite: its scales (gg_granite), else 0
    mov     [rel g_arch_emb], eax
    mov     eax, [rel gg_g_att]
    mov     [rel g_arch_attsc], eax
    mov     eax, [rel gg_g_logit]
    mov     [rel g_arch_logit], eax
    mov     rax, [rel gg_tplk]          ; the template's kind (READY names it)
    mov     [rel g_tok_tpl], rax
    cmp     qword [rel gg_arch], GA_GPTOSS
    je      .go
    cmp     qword [rel gg_arch], GA_INKLING
    je      .ik
    cmp     qword [rel gg_arch], GA_GRANITEH
    je      .gh
    cmp     qword [rel gg_arch], GA_GEMMA4
    jne     .done
    ; gemma4 (gemma.inc): no arch_qk; the layers' tensors at their addresses,
    ; the global layers' shape and RoPE, the window, the scales
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_tok_gpt2], rax
    cmp     qword [rel gg_muse], 0      ; (muse-glimmer: gpt-4o's word split, above)
    jne     .gm_tok
    mov     [rel g_tok_num3], rax
    mov     [rel g_tok_gpt4o], rax
.gm_tok:
    mov     [rel g_arch_rot], rax
    mov     [rel g_arch_af], eax
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_gm_lt]
    mov     edx, [rel gg_hdr + GH_LAYERS]
    imul    edx, edx, GM_LT_SZ / 8
    xor     r8d, r8d                    ; layer
.gm_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .gm_l_done
    imul    r9, r8, GM_LT_SZ
    add     r9, rsi
    xor     r10d, r10d
.gm_f:
    add     [r9 + r10*8], rcx           ; GM_AN .. GM_WD
    inc     r10d
    cmp     r10d, GM_FL / 8
    jb      .gm_f
    inc     r8d
    jmp     .gm_l
.gm_l_done:
    mov     [rel g_gm_lt], rsi
    mov     rax, [rel gg_val + 7*8]
    mov     [rel g_gm_hdg], rax
    movzx   eax, byte [rel gg_gm_kvh + MODEL_MAX_LAYERS]
    mov     [rel g_gm_kvg], rax
    mov     rax, [rel gg_gm + 6*8]
    mov     [rel g_gm_win], rax
    xor     eax, eax
    bt      qword [rel gg_gmhave], 8    ; final_logit_softcapping (0: none)
    jnc     .gm_cap
    mov     eax, [rel gg_gm + 8*8]
.gm_cap:
    mov     [rel g_gm_softcap], eax
    mov     eax, [rel gg_val + 9*8]
    mov     [rel g_gm_thetag], eax
    mov     rax, [rel gg_x_gmff]
    add     rax, rcx
    mov     rdx, [rel gg_muse]
    mov     [rel g_mu_on], rdx
    mov     esi, [rel g_gm_embq4]       ; the LM head's rows: the embedding's,
    test    rdx, rdx
    jz      .gm_lm
    xor     eax, eax                    ; or muse-glimmer's own; no divisors
    mov     esi, [rel gg_lmt]
    mov     rdx, [rel gg_muls]
    mov     [rel g_arch_logit], edx     ; logit_scale (arch_logits)
.gm_lm:
    mov     [rel g_gm_lmq4], esi
    mov     [rel g_gm_ropeff], rax
    cvtsi2ss xmm0, dword [rel gg_hdr + GH_DIM] ; sqrtf(dim), as llama.cpp scales
    sqrtss  xmm0, xmm0                  ; the embedding
    movd    [rel g_gm_emb], xmm0
    mov     rax, [rel gg_gm_s]          ; shared KV layers, the KV place
    mov     [rel g_gm_s], rax
    mov     rax, [rel gg_gm_kva]
    mov     [rel g_gm_kva], rax
    mov     rax, [rel gg_gm + 11*8]     ; experts: count, per token, width
    mov     [rel g_gm_ne], rax
    mov     rax, [rel gg_gm + 12*8]
    mov     [rel g_gm_nk], rax
    mov     rax, [rel gg_gm + 13*8]
    mov     [rel g_gm_nf], rax
    mov     rax, [rel gg_gm + 9*8]      ; per-layer embeddings: width, tables
    mov     [rel g_gm_ple], rax
    test    rax, rax
    jz      .gm_np
    mov     rax, [rel gg_x_ple]
    add     rax, rcx
    mov     [rel g_gm_plemb], rax
    mov     rax, [rel gg_x_plep]
    add     rax, rcx
    mov     [rel g_gm_plprj], rax
    mov     rax, [rel gg_x_plen]
    add     rax, rcx
    mov     [rel g_gm_plnrm], rax
.gm_np:
    mov     dword [rel g_gm_ready], 0
    mov     qword [rel g_gm_on], 1
.done:
    ret
.go:
    ; gpt-oss (gptoss.inc): its own forward pass; the layers' tensors at their
    ; addresses, the window, the RoPE scaling, the untied LM head
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_arch_rot], rax
    mov     [rel g_arch_af], eax
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_go_lt]
    xor     r8d, r8d                    ; layer
.go_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .go_l_done
    imul    r9, r8, GO_LT_SZ
    add     r9, rsi
    xor     r10d, r10d
.go_f:
    add     [r9 + r10*8], rcx           ; GO_AN .. GO_WD
    inc     r10d
    cmp     r10d, GO_FL / 8
    jb      .go_f
    inc     r8d
    jmp     .go_l
.go_l_done:
    mov     [rel g_go_lt], rsi
    mov     rax, [rel gg_go + 3*8]
    mov     [rel g_go_win], rax
    lea     rdx, [rel g_go_yarn]        ; scaling type, factor, original context,
    lea     r9, [rel gg_go + 4*8]       ; beta fast, beta slow
    xor     r8d, r8d
.go_y:
    mov     rax, [r9 + r8*8]
    mov     [rdx + r8*8], rax
    inc     r8d
    cmp     r8d, 5
    jb      .go_y
    mov     rax, [rel gg_x_golm]
    test    rax, rax
    jz      .go_lm
    add     rax, rcx
.go_lm:
    mov     [rel g_go_lm], rax
    mov     rax, [rel gg_go]
    mov     [rel g_go_e], rax
    mov     rax, [rel gg_go + 8]
    mov     [rel g_go_k], rax
    mov     dword [rel g_go_ready], 0
    mov     qword [rel g_gm_on], 2
    cmp     qword [rel gg_ds], 0
    jne     gg_ds_publish
    ret
.ik:
    ; Inkling 2 (inkling.inc): its own forward pass; the layers' tensors at their
    ; addresses, the header's numbers
    xor     eax, eax
    mov     [rel g_arch_flags], rax
    mov     [rel g_tok_gpt2], rax
    mov     [rel g_arch_rot], rax
    mov     [rel g_arch_af], eax
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_ik_lt]
    mov     r8, [rel gg_val + 1*8]
    imul    r8, r8, IK_LT_SZ
.ik_l:
    sub     r8, IK_LT_SZ
    js      .ik_l_done
    lea     r9, [rsi + r8]
    xor     r10d, r10d
.ik_a:
    cmp     r10d, IK_EXT                ; (a number)
    je      .ik_n
    cmp     qword [r9 + r10], 0         ; 0: the layer has no such tensor
    je      .ik_n
    add     [r9 + r10], rcx
.ik_n:
    add     r10d, 8
    cmp     r10d, IK_WT
    jb      .ik_a
    jmp     .ik_l
.ik_l_done:
    mov     [rel g_ik_lt], rsi
    PUB     gg_x_iken, g_ik_en
    PUB     gg_x_ikoq, g_ik_oq
    PUB     gg_x_iklm, g_ik_lm
    mov     rax, [rel gg_val + 1*8]
    mov     [rel g_ik_h], rax
    lea     rsi, [rel gg_ik_order]      ; the rest of g_ik_h: which of gg_ik
    lea     rdi, [rel g_ik_h + 8]
    lea     r9, [rel gg_ik]
.ik_h:
    movzx   eax, byte [rsi]
    cmp     eax, 0xFF
    je      .ik_done
    mov     rax, [r9 + rax*8]
    mov     [rdi], rax
    inc     rsi
    add     rdi, 8
    jmp     .ik_h
.ik_done:
    mov     dword [rel g_ik_ready], 0
    mov     qword [rel g_gm_on], 3
    ret
.gh:
    ; granitehybrid (granite.inc): its Mamba-2 layers' tensors at their addresses
    mov     rcx, [rel gg_img]
    lea     rsi, [rel gg_gh_lt]
    xor     r8d, r8d                    ; layer
    xor     r11d, r11d                  ; Mamba-2 layers
.gh_l:
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jae     .gh_l_done
    imul    r9, r8, GHL_SZ
    add     r9, rsi
    inc     r8d
    cmp     byte [r9 + GHL_TYPE], LAYER_TYPE_MAMBA2
    jne     .gh_l
    inc     r11d
    xor     r10d, r10d
.gh_f:
    add     [r9 + r10*8], rcx           ; GHL_CONV .. GHL_WOUT
    inc     r10d
    cmp     r10d, GHL_NPTR
    jb      .gh_f
    jmp     .gh_l
.gh_l_done:
    cmp     qword [rel gg_nemo], 0      ; nemotron_h: which layers have no FFN block
    je      .gh_nf_done
    xor     r8d, r8d
    lea     r10, [rel gg_nm_map]
.gh_nf:
    mov     eax, [rel gg_hdr + GH_LAYERS]
    add     eax, [rel gg_nm_mtp]        ; (the guessing layer's row too)
    cmp     r8d, eax
    jae     .gh_nme
    imul    r9, r8, GHL_SZ
    add     r9, rsi
    cmp     byte [r10 + r8*2 + 1], 0xFF
    sete    byte [r9 + GHL_NOFFN]
    je      .gh_nf_n
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: its experts' addresses
    jne     .gh_nf_n
    add     [r9 + GHL_ROUT], rcx
    add     [r9 + GHL_PB], rcx
    add     [r9 + GHL_EUP], rcx
    add     [r9 + GHL_EDN], rcx
    cmp     r8d, [rel gg_hdr + GH_LAYERS]
    jb      .gh_nf_n
    add     [r9 + GHL_NXEN], rcx
    add     [r9 + GHL_NXHN], rcx
    add     [r9 + GHL_NXSN], rcx
    add     [r9 + GHL_NXP], rcx
.gh_nf_n:
    inc     r8d
    jmp     .gh_nf
.gh_nme:
    cmp     qword [rel gg_nemo], 2      ; nemotron_h_moe: the routing (nemoe.inc);
    jne     .gh_nf_done                 ; expert_weights_scale absent: 1
    mov     rax, [rel gg_ghexp]
    mov     [rel g_nme_e], rax
    mov     rax, [rel gg_ghx]
    mov     [rel g_nme_k], rax
    mov     rax, [rel gg_ghx + 8]
    mov     [rel g_nme_f], rax
    mov     rax, [rel gg_ghx + 24]
    mov     [rel g_nme_norm], rax
    mov     eax, [rel gg_ghx + 32]
    mov     edx, 0x3F800000
    test    eax, eax
    cmovz   eax, edx
    mov     [rel g_nme_scale], eax
.gh_nf_done:
    mov     [rel g_gh_lt], rsi
    mov     [rel g_gh_nssm], r11
    mov     dword [rel g_gh_ready], 0
    mov     qword [rel g_gh_on], 1
    ret
%endif

; gg_granite(eax = the file's RMSNorm epsilon, f32 bits) -> eax = epsilon /
; residual_scale^2. A granite file: x = e * es, then x += rs * f(x) per
; attention and FFN block, run as y = x / rs: y = e * (es / rs), y += f(y),
; with eps / rs^2 in every RMSNorm (each reads the residual stream, so each
; gives the vector it gives on x); scores times as; logits times 1 / ls.
; Each scale a positive normal float; the products in double, rounded once,
; as aarch64/gguf.s. Keeps es / rs, as, 1 / ls for gg_publish.
gg_granite:
    lea     rcx, [rel gg_gscale]
    mov     r8d, 4
.chk:
    mov     rdx, [rcx]
    add     rcx, 8
    cmp     rdx, 0x00800000
    jb      .bad
    cmp     rdx, 0x7F800000
    jae     .bad
    dec     r8d
    jnz     .chk
    movd    xmm5, eax
    cvtss2sd xmm5, xmm5
    movss   xmm0, [rel gg_gscale]       ; embedding_scale
    movss   xmm1, [rel gg_gscale + 8]   ; residual_scale
    cvtss2sd xmm0, xmm0
    cvtss2sd xmm1, xmm1
    divsd   xmm0, xmm1
    cvtsd2ss xmm0, xmm0
    movss   [rel gg_g_emb], xmm0
    mov     eax, [rel gg_gscale + 16]   ; attention.scale
    mov     [rel gg_g_att], eax
    movss   xmm3, [rel gg_gscale + 24]  ; logit_scale
    cvtss2sd xmm3, xmm3
    mov     rax, 0x3FF0000000000000     ; 1.0
    movq    xmm4, rax
    divsd   xmm4, xmm3
    cvtsd2ss xmm4, xmm4
    movss   [rel gg_g_logit], xmm4
    mulsd   xmm1, xmm1
    divsd   xmm5, xmm1
    cvtsd2ss xmm5, xmm5
    movd    eax, xmm5
    ret
.bad:
    FAIL    gg_e_gscale

; gg_mlookup(as gg_lookup): a merge's text. U+FFFD is written there in the tokens' alphabet; a file may have its token as the
; character itself, as Unsloth's Phi-4-mini
gg_mlookup:
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    call    gg_lookup
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    test    rax, rax
    jns     .ret
    lea     r8, [rsi + rcx]
    cmp     r8, 6
    jne     .ret
    xor     r9d, r9d                    ; its six bytes
    xor     r8d, r8d
.b:
    mov     r10, rdi
    mov     r11, r8
    cmp     r8, rsi
    jb      .in
    mov     r10, rdx
    sub     r11, rsi
.in:
    movzx   r10d, byte [r10 + r11]
    shl     r9, 8
    or      r9, r10
    inc     r8d
    cmp     r8d, 6
    jb      .b
    mov     r8, 0xC3AFC2BFC2BD
    cmp     r9, r8
    jne     .ret
    lea     rdi, [rel gg_fffd]
    mov     esi, 3
    xor     edx, edx
    xor     ecx, ecx
    jmp     gg_lookup
.ret:
    ret

; gg_lookup(rdi = a, rsi = its length, rdx = b, rcx = its length) -> rax = id
; of the token whose string in the file is a followed by b, or -1; r8 = the
; hash slot where the search ended (free when the result is -1).
; Clobbers r9-r11.
gg_lookup:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     rdx, 0xcbf29ce484222325
    call    gg_fnv
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, rax
    call    gg_fnv
    mov     rbx, rax
    shr     rbx, 32
    xor     rbx, rax
    and     ebx, (1 << GG_HASH_BITS) - 1
    lea     rbp, [r13 + r15]            ; length of the whole
    xor     r11d, r11d
.probe:
    mov     r8, [rel gg_hash]
    lea     r8, [r8 + rbx*4]
    mov     eax, [r8]
    test    eax, eax
    jz      .none
    dec     eax
    mov     r9, [rel gg_ptrs]
    mov     r9, [r9 + rax*8]            ; candidate: length, then bytes
    cmp     [r9], rbp
    jne     .next
    add     r9, 8
    xor     ecx, ecx
.ca:
    cmp     rcx, r13
    jae     .cb0
    mov     r10b, [r12 + rcx]
    cmp     r10b, [r9 + rcx]
    jne     .next
    inc     rcx
    jmp     .ca
.cb0:
    add     r9, r13
    xor     ecx, ecx
.cb:
    cmp     rcx, r15
    jae     .found
    mov     r10b, [r14 + rcx]
    cmp     r10b, [r9 + rcx]
    jne     .next
    inc     rcx
    jmp     .cb
.found:
    jmp     .ret
.next:
    PROBED
    inc     ebx
    and     ebx, (1 << GG_HASH_BITS) - 1
    jmp     .probe
.slow:
    FAIL    gg_e_runs
.none:
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
section .rodata
align 16
gg_c88:         times 16 db 0x88
gg_scalar_size: db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8
; key index (in gg_val) of the header's dim, hidden_dim, n_layers, n_heads, n_kv_heads, head_dim
gg_hdr_fields:  db 3, 4, 1, 5, 6, 7
; group bit (GQ_*) of kinds K_Q .. K_DOWN
gg_group_of:                            ; by kind, K_Q .. K_DOWN
%assign mr_next K_Q
MR_READ MR_GROUPS
; GGUF matrix types the loader turns into engine rows: {type, bytes of a block, u16 weights in it}
gg_fmt:
MR_READ MR_FMT
    db 0xFF, 0, 0, 0
%macro FN_NOTE 0+
%endmacro
%macro FN_BLOCK 5
%if %2 != MR_NB_%1 || %3 != MR_NN_%1
%error "finite_rules.inc: another size of a block than model_rules.inc has"
%endif
    db %1, %2, %4, %5
%endmacro
gg_fin:                                 ; gg_numbers: type, bytes of a block, where its numbers are
    db AB_Q4K_HEAD, 16, 0, 2            ; (no type of a GGUF file: the head of 256 weights in an .asmbin's Q4_K row)
%include "finite_rules.inc"
    db 0xFF, 0, 0, 0
gg_s_gpt2:      db "gpt2"
gg_hexdig:      db "0123456789ABCDEF"
gg_n_emb:       db "token_embd.weight"
gg_n_emb_e:
gg_n_onorm:     db "output_norm.weight"
gg_n_onorm_e:
gg_n_output:    db "output.weight"
gg_n_output_e:
gg_n_ple:       db "per_layer_token_embd.weight"
gg_n_ple_e:
gg_n_ropef:     db "rope_freqs.weight"
gg_n_ropef_e:
gg_s_llama:     db "llama"
gg_s_qwen2:     db "qwen2"
gg_s_llamabpe:  db "llama-bpe"
gg_s_llamabpe_e:
gg_s_r1qwen:    db "deepseek-r1-qwen"
gg_s_r1qwen_e:
gg_s_none:      db "none"
gg_s_smollm:    db "smollm"
gg_s_refact:    db "refact"
gg_s_gpt4o:     db "gpt-4o"
gg_n_ropes:     db "rope_factors_short.weight"
gg_n_ropes_e:
gg_n_ropel:     db "rope_factors_long.weight"
gg_n_ropel_e:
gg_n_plep:      db "per_layer_model_proj.weight"
gg_n_plep_e:
gg_n_plen:      db "per_layer_proj_norm.weight"
gg_n_plen_e:

%macro KS 2
%1: db %2
%1_e:
%endmacro
%ifdef QWEN35
KS gg_n_ohcn, "output_hc_norm.weight"
KS gg_n_ohcd, "output_hc_down.weight"
KS gg_n_ohcu, "output_hc_up.weight"
gg_s_qwen35moe: db "qwen35moe"
gg_s_qwen3next: db "qwen3next"
gg_s_qwen3moe:  db "qwen3moe"
gg_s_qwen4exp:  db "qwen4exp"
gg_s_think:     db 7, "<think>"
gg_s_function:  db 10, "<function="
%else
gg_s_gemma4:    db "gemma4"
gg_s_muse:      db "muse-glimmer."
gg_s_deepseek41: db "deepseek41."
gg_s_gptoss:    db "gpt-oss"
gg_s_joyai:     db "joyai-llm"
gg_s_joyai_e:
gg_s_inkling2:  db "inkling2"
gg_s_yarn:      db "yarn"
gg_s_graniteh:  db "granitehybrid"
gg_s_nemoh:     db "nemotron_h_moe."
gg_s_tekken:    db "tekken"
gg_s_pixtral:   db "pixtral"
gg_s_dbrx:      db "dbrx"
gg_s_gdocl:     db "granite-docling"
%endif
MR_READ MR_TEXT
MR_READ MR_FAMTEXT

align 8
gg_families:
MR_READ MR_FAMTAB
    dq 0
%ifndef QWEN35
gg_ds_own:                              ; (ds_rules.inc's keys: DSO_*)
MR_READ MR_OWNTAB
%endif
gg_keys:
MR_READ MR_KEYTAB
    dq 0, 0
gg_suffixes:
MR_READ MR_KINDTAB
    dq 0, 0
%ifdef QWEN35
gg_joins:                               ; {the file's tensor, its upper matrix, its lower one, rows of that}
MR_READ MR_JOINS
    dd -1
%endif
; FNV-1a (64 bit) of the chat templates the built-in template stands for
gg_templates:
MR_READ MR_TPL_qwen3
    dq 0
gg_s_form:      db "{#- TIE's form: "   ; 16 bytes (gg_form)
gg_templates_n:
MR_READ MR_TPL_qwen3n
    dq 0
gg_templates35:
MR_READ MR_TPL_qwen35
    dq 0
%ifdef QWEN35
gg_templates35k:                        ; HDR_FLAG2_KEEP_THINK, then with HDR_FLAG2_EFFORT
MR_READ MR_TPL_qwen35k
    dq 0
gg_templates35e:
MR_READ MR_TPL_qwen35e
    dq 0
gg_templates_c:
MR_READ MR_TPL_qwen3c
    dq 0
; qwen4exp: the names of its global tensors (gg_classify, gg_tname): {name, length, record}
gg_q4names:
    dq gg_n_ohcn, gg_n_ohcn_e - gg_n_ohcn, TN_OHCN
    dq gg_n_ohcd, gg_n_ohcd_e - gg_n_ohcd, TN_OHCD
    dq gg_n_ohcu, gg_n_ohcu_e - gg_n_ohcu, TN_OHCU
    dq 0, 0, 0
; FNV-1a (64 bit) of the Qwen4 chat templates the built-in one stands for
; (tokenizer.asm: its system turn, reasoning off, <think></think>)
gg_templates_q4:
MR_READ MR_TPL_qwen4
    dq 0
%endif
; texts of the template tokens of a Qwen3.5 file, in the order of the v3 header
; fields: 16 bytes each, the length first
align 16
gg_spec_texts:
    db 13, "<|endoftext|>"
    align 16, db 0
    db 12, "<|im_start|>"
    align 16, db 0
    db 10, "<|im_end|>"
    align 16, db 0
    db 7, "<think>"
    align 16, db 0
    db 8, "</think>"
    align 16, db 0
    db 4, "user"
    align 16, db 0
    db 9, "assistant"
    align 16, db 0
    db 2, 0xC4, 0x8A                    ; "\n" in the byte-level BPE alphabet (U+010A)
    align 16, db 0
    db 4, 0xC4, 0x8A, 0xC4, 0x8A        ; "\n\n"
    align 16, db 0
; token ids the engine has built in, and the text each must have: {u32 id, u8 length, text}
gg_specials:
    dd TOK_ENDOFTEXT
    db 13, "<|endoftext|>"
    dd TOK_IM_START
    db 12, "<|im_start|>"
    dd TOK_IM_END
    db 10, "<|im_end|>"
    dd TOK_THINK_START
    db 7, "<think>"
    dd TOK_THINK_END
    db 8, "</think>"
    dd TOK_USER
    db 4, "user"
    dd TOK_ASSISTANT
    db 9, "assistant"
    dd TOK_NL
    db 1, 10
    dd TOK_NL2
    db 2, 10, 10
    dd 0
; {kind, needle, needle} in the order gg_tpl_sniff tries them (kinds: arch.asm arch_tpls)
%macro NEEDLE 1
    db      %%e - %%s
%%s: db     %1
%%e:
%endmacro
gg_tpl_rules:
    db      1
    NEEDLE  "<|start_header_id|>"
    NEEDLE  "Cutting Knowledge Date"
    db      2
    NEEDLE  "<|start_header_id|>"
    db      0
    db      TPL_DS                      ; DeepSeek V4.1: a token for system messages, its tool tags
    NEEDLE  "<｜System｜>"
    NEEDLE  "｜DSML｜"
    db      4
    NEEDLE  "<｜Assistant｜><think>"
    db      0
    db      3
    NEEDLE  "<｜Assistant｜>"
    db      0
    db      25                          ; Phi-4: a token of its own behind the role
    NEEDLE  "<|im_start|>"
    NEEDLE  "<|im_sep|>"
    db      16                          ; ChatML, empty system turn, <think></think> when
    NEEDLE  "<|im_start|>"              ; thinking is off (Granite 4.2, Nemotron 3)
    NEEDLE  "<|im_start|>assistant\n<think></think>"
    db      5
    NEEDLE  "<|im_start|>"
    NEEDLE  "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    db      8
    NEEDLE  "<|im_start|>"
    NEEDLE  "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
    db      6
    NEEDLE  "<|im_start|>"
    db      0
    db      23                          ; Granite 3.0: a role of its own for calls, no default system message
    NEEDLE  "<|start_of_role|>"
    NEEDLE  "assistant_tool_call"
    db      9                           ; Granite 3.1: the default system message
    NEEDLE  "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM."
    NEEDLE  "<|end_of_text|> '"         ; and a space after <|end_of_text|>
    db      14                          ; Granite 4.0: its default system message
    NEEDLE  "<|start_of_role|>"
    NEEDLE  "Please ensure responses are professional, accurate, and safe."
    db      15                          ; Granite 4.1: the 4.0 template's tool text, no
    NEEDLE  "<|start_of_role|>"         ; default system message
    NEEDLE  "tools_system_message_prefix"
    db      10                          ; Phi-4-mini
    NEEDLE  "<|assistant|>"
    NEEDLE  "|>' + message['content'] + '<|end|>'"
    db      11                          ; Gemma 4: an empty thought channel opens
    NEEDLE  "<|turn>"                   ; the reply when thinking is off
    NEEDLE  "<|channel>thought\n<channel|>"
    db      12                          ; Gemma 4 without it (earlier templates)
    NEEDLE  "<|turn>"
    NEEDLE  "<turn|>"
    db      13                          ; gpt-oss: the harmony format
    NEEDLE  "<|start|>"
    NEEDLE  "<|channel|>"
    db      TPL_MUSE                    ; Muse Glimmer: messages to a recipient
    NEEDLE  "<|start|>"
    NEEDLE  "assistant to=self<|message|>"
    db      TPL_INK                     ; Inkling 2
    NEEDLE  "<|content_model_end_sampling|>"
    NEEDLE  "Thinking effort level: "
    db      7
    NEEDLE  "[INST]"
    NEEDLE  "[/INST]"
    db      0
; GGUF tensor type numbers and names (for the refusal line); 0xFF ends the list
gg_type_names:
MR_READ MR_TYPENAMES
    db 0xFF
gg_m_key1:      db "error: GGUF metadata key ", 0
gg_m_key2:      db " is missing or has an unexpected type", 0
gg_m_key3:      db " has a value the engine does not run", 0
gg_m_tensor:    db "error: GGUF tensor ", 0
gg_m_missing:   db " is missing", 0
gg_m_wide:      db " has rows of more than 32768 numbers, which the engine does not run", 0
gg_m_shape:     db " does not have the shape the model's dimensions give", 0
gg_m_type:      db " has type ", 0
gg_m_finite:    db " has a number that is not finite: the file is damaged", 0
gg_m_type2:     db ", which is not supported", 10, 0
gg_e_scale:     db "error: GGUF file with a weight scale (a tensor NAME.scale, as NVFP4 files have) that the engine does not apply", 10, 0
%ifdef QWEN35
gg_e_alllin:    db E_ALLLIN, 10, 0
%endif
gg_e_twice:     db "error: GGUF file with a metadata key that is there twice", 10, 0
gg_e_meta:      db "error: GGUF metadata is malformed, or the file ends inside it", 10, 0
gg_e_mem:       db "error: not enough memory for the model", 10, 0
gg_e_read:      db "error: cannot read the model file", 10, 0
gg_e_range:     db "error: a tensor in the model header lies outside the file", 10, 0
gg_e_arch:      db "error: not a Qwen3 or Qwen3.5 GGUF file (general.architecture is not qwen3 or qwen35)", 10, 0
gg_e_tokmodel:  db "error: GGUF tokenizer is neither byte-level BPE nor SentencePiece (tokenizer.ggml.model is not gpt2 or llama)", 10, 0
gg_e_gmple:     db "error: Gemma 4 per-layer embeddings of a width the engine does not run (whole blocks of 32)", 10, 0
gg_e_gmmoe:     db "error: Gemma 4 experts the engine does not run (at most 256, 16 per token, width in blocks of 32)", 10, 0
gg_e_gmboth:    db "error: a Gemma 4 file with per-layer embeddings and experts: the engine does not run the two together", 10, 0
gg_e_gmhead:    db "error: a Gemma 4 file with an LM head of its own (output.weight): the engine runs this family with the embedding as its head", 10, 0
gg_e_gmshape:   db "error: Gemma 4 or Muse Glimmer layer shapes the engine does not run (head widths, KV heads per layer, sliding-window pattern)", 10, 0
gg_e_gmrank:    db "error: Gemma 4 merges: a merge names a text that is no token, or too many merges", 10, 0
gg_e_spmarch:   db "error: GGUF file with a SentencePiece tokenizer (tokenizer.ggml.model llama) that is not a llama file", 10, 0
gg_e_scores:    db "error: GGUF tokenizer: scores and tokens differ in number", 10, 0
gg_e_bytetok:   db "error: GGUF tokenizer: a byte token is not <0xNN>", 10, 0
gg_e_spmbig:    db "error: GGUF tokenizer: more tokens than the SentencePiece tables hold", 10, 0
gg_e_spmbos:    db "error: GGUF tokenizer: tokenizer.ggml.bos_token_id is not a token", 10, 0
gg_e_template:  db "error: the chat template in the GGUF file is not a known Qwen template: its form, if TIE has it, is --chat-form N (docs/USAGE.md)", 10, 0
gg_e_toktypes:  db "error: GGUF tokenizer: token types and tokens differ in number", 10, 0
gg_e_mixed:     db "error: GGUF tensors that the engine runs as one matrix (attn_q with attn_k, ffn_gate with ffn_up) have different types", 10, 0
gg_e_embq4:     db "error: GGUF tensor token_embd.weight has type Q4_K, which is not supported for the embedding", 10, 0
gg_e_notbpe:    db "error: GGUF tokenizer: a token is not text of the byte-level BPE alphabet", 10, 0
gg_e_nobyte:    db "error: GGUF tokenizer: a byte value has no token", 10, 0
gg_e_runs:      db "error: GGUF tokenizer: too many of its texts or merges share one place in the engine's tables (a damaged file, or one made to be slow)", 10, 0
gg_e_merges:    db "error: GGUF tokenizer: more merges than the merge table holds", 10, 0
gg_fffd:        db 0xEF, 0xBF, 0xBD
gg_e_merge:     db "error: GGUF tokenizer: a merge names a token that is not in the vocabulary", 10, 0
gg_e_specials35: db "error: GGUF tokenizer: a token the Qwen chat template needs is not in the vocabulary", 10, 0
gg_e_lingroup:  db "error: GGUF file with fewer Gated DeltaNet key heads than value heads (export it from the Hugging Face files with scripts/export_weights.py)", 10, 0
gg_e_specials:  db "error: GGUF tokenizer: the Qwen special tokens are not at the ids the engine uses", 10, 0
gg_e_lin:       db "error: unsupported Gated DeltaNet shape (needs 1 to 64 value heads, a whole number of them per key head, head dim 128, conv kernel 4)", 10, 0
gg_e_vocab:     db "error: GGUF tokenizer: more tokens than the tokenizer tables hold", 10, 0
gg_e_pre:       db "error: GGUF tokenizer.ggml.pre names a pre-tokenizer the engine does not have (it has llama-bpe, qwen2, deepseek-r1-qwen, smollm, refact, gpt-4o, inkling2)", 10, 0
gg_e_template2: db "error: the chat template in the GGUF file is none the engine knows (Llama 3, ChatML, DeepSeek-R1, Mistral, Granite, Phi-4-mini, gpt-oss, Muse Glimmer, Inkling 2): its form, if TIE has it, is --chat-form N (docs/USAGE.md)", 10, 0
gg_e_gomoe:     db "error: unsupported mixture of experts (needs 1 to 256 experts, 1 to 16 of them per token, expert widths a multiple of 32 up to 4096)", 10, 0
gg_e_ikshape:   db "error: Inkling 2 shapes the engine does not run (widths, the loop, blocks, clips, vocabulary)", 10, 0
gg_e_ikmoe:     db "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 32 of them per token, expert widths a multiple of 64 up to 4096)", 10, 0
gg_n_iken:      db "token_embd_norm.weight"
gg_n_iken_e:
gg_n_ikoq:      db "output_res_query.weight"
gg_n_ikoq_e:
gg_ik_order:    db 0, 1, 2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 0xFF ; inkling.inc IKH_LS ..
gg_e_dsshape:   db "error: DeepSeek V4.1 widths the engine does not run (layers, heads, blocks of 32, output groups, sliding window, indexer, n-gram sizes)", 10, 0
gg_e_dslist:    db "error: DeepSeek V4.1 lists that do not fit the model's layers (ple, compress_ratios, swiglu_clamp, kv_source_layers, indexer source_layers and candidate_source_layer)", 10, 0
gg_e_dsmap:     db "error: DeepSeek V4.1 engram.token_map or engram.pad_token_id does not fit the vocabulary", 10, 0
gg_e_dsrope:    db "error: DeepSeek V4.1 RoPE scaling the engine does not run (it needs YaRN, with a factor and betas that are numbers)", 10, 0
gg_e_dsmoe:     db "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them per token, expert widths a multiple of 32 up to 4096)", 10, 0
gg_e_goshape:   db "error: gpt-oss shapes the engine does not run (head width, sliding window, RoPE scaling)", 10, 0
gg_e_gscale:    db "error: GGUF granite scales must be positive numbers", 10, 0
gg_e_ropescale: db "error: GGUF file asks for RoPE scaling (rope.scaling.type), which is not supported", 10, 0
gg_e_yarn:      db "error: GGUF rope.scaling.type yarn needs a rope.scaling.factor above 1 and a rope.scaling.original_context_length", 10, 0
gg_e_tplspecial: db "error: GGUF tokenizer: a token the chat template needs is not in the vocabulary", 10, 0
gg_e_phi3rot:   db "error: GGUF phi3.rope.dimension_count is larger than the head or not a multiple of 16, which is not supported", 10, 0
gg_e_phi3freqs: db "error: GGUF phi3 file with rope_freqs.weight, which llama.cpp's phi3 does not read", 10, 0
gg_e_outq4:     db "error: GGUF tensor output.weight has type Q4_K, which is not supported for the LM head", 10, 0
gg_e_gh:        db "error: unsupported granitehybrid file (needs head_count_kv per layer, no experts, no RoPE)", 10, 0
%if GH_ON
gg_e_nmmoe:     db "error: unsupported nemotron_h_moe file (needs up to 512 experts, up to 16 per token, expert and shared expert widths a multiple of 32)", 10, 0
%else
gg_e_nmmoe:     db "error: unsupported nemotron_h_moe file (Nemotron-H with experts: not yet)", 10, 0
%endif
gg_e_nm:        db "error: unsupported nemotron_h file (needs feed_forward_length per layer, one FFN width, each FFN block after a Mamba-2 or attention block, no gate)", 10, 0
gg_e_ssm:       db "error: unsupported Mamba-2 shape (needs conv kernel 4, head width a multiple of 16, state size a multiple of 4, groups dividing the heads, 32-channel multiples)", 10, 0
%if ARCH_GG && GM_ON == 0
gg_e_isa:       db "error: Gemma 4, Muse Glimmer, gpt-oss, Granite 4.0-H and Nemotron-H require the AVX2 build with FAST_Q8=1", 10, 0
%endif
%ifdef QWEN35
gg_e_moe:       db "error: unsupported mixture of experts (needs 1 to 512 experts, 1 to 16 of them per token, expert widths a multiple of 32 up to 2048)", 10, 0
gg_e_moew:      db "error: unsupported mixture of experts (the model can be up to 8192 wide)", 10, 0
gg_e_fambuild:  db "error: this is a Llama 3 or Qwen2 GGUF file; use the default build (make inference)", 10, 0
gg_e_q4layers:  db "error: Qwen4 GGUF file whose full_attention_interval, attention.compress_ratios and attention.recurrent_layers do not name the same layers for attention", 10, 0
gg_e_q4shape:   db "error: unsupported Qwen4 shape (needs 2 to 8 hyper-connection streams, a low rank in blocks of 32 up to 4096, 1 to 16 indexer heads of 32 to 256 in blocks of 32, one compress ratio of 2 to 254 that divides top_k, n-grams of 2 to 8 with at most 32 PLE heads, PLE conv kernel 4, one PLE layer that is a DeltaNet layer)", 10, 0
%endif

; ============================================================================
; what the load jumps to and unwinds to: in .data, in front of every buffer that a file's numbers are written into
section .data align=8
g_tpl_seen:     dq 0                    ; 0, or whom the file's chat template is shown to (rdi = text, rsi = bytes)
ld_op_read:     dq 0                    ; LD_OPS_*
ld_op_alloc:    dq 0
ld_op_free:     dq 0
ld_view:        dq 0                    ; void *view(rdi offset, rsi bytes): the file's bytes
                                        ; in place, until the next call (0 bytes: no more), or
                                        ; 0. Set by a platform that has them (Linux); 0: tensors
                                        ; come through read and the window
gg_sp:          dq 0                    ; stack pointer gg_fail unwinds to

section .bss
alignb 16
gg_fbuf:        resd MODEL_MAX_K        ; one row as float32
gg_ibuf:        resb GG_Q8_SCRATCH(MODEL_MAX_K) ; for one row on its way to Q8_0 (gg_to_q8)
gg_msg:         resb 256
gg_name:        resb 64
alignb 8
%ifndef GG_TOK_ONLY
%endif
ld_size:        resq 1                  ; the file's size
gg_base:        resq 1                  ; the first bytes of the file, and how many
gg_mlen:        resq 1

gg_zero_start:                          ; zeroed by gguf_load
gg_hdr:         resb 256                ; the .asmbin header being built
gg_tab:         resb MODEL_MAX_LAYERS * GG_DESC ; Qwen3.5 layer table
gg_end:         resq 1                  ; end of the bytes at gg_base
gg_pos:         resq 1                  ; cursor
gg_recp:        resq 1                  ; the gate's record of the next tensor
gg_kv_left:     resq 1                  ; the keys, while general.architecture is read ahead of them; where they begin
gg_kv_at:       resq 1
gg_arch_at:     resq 1                  ; and that key's address, 0: there is none
gg_err:         resq 1
gg_have:        resq 1                  ; bit i: key i of gg_keys was seen
gg_kidx:        resq 1
gg_kseen:       resq 8                  ; bit i: key i of gg_keys was read, whatever family it belongs to
gg_pfx:         resq 1                  ; bit 0: a qwen3.* key was read, 1 qwen35.*, 2 llama.*, 3 qwen2.*, 4 granite.*, 5 phi3.*
gg_fam:         resq 1                  ; its entry in gg_families
gg_arch:        resq 1                  ; 1 qwen3, 2 qwen35, 3 llama, 4 qwen2, 5 granite, 6 phi3
gg_pre:         resq 1                  ; tokenizer.ggml.pre: 1 llama-bpe, 2 qwen2 / deepseek-r1-qwen, 3 other,
                                        ; 4 smollm / refact, 5 gpt-4o, 6 dbrx, 7 granite-docling,
                                        ; 8 tekken / pixtral, 9 inkling2
gg_gscale:      resq 4                  ; granite: embedding, residual, attention, logit scale (f32 bits)
gg_g_emb:       resd 1                  ; gg_granite: es / rs, as, 1 / ls (f32 bits), else 0
gg_g_att:       resd 1
gg_g_logit:     resd 1
                resd 1
gg_p3:          resq 3                  ; phi3: rope.dimension_count, attn_factor (f32 bits), original_context_length; 0: absent
gg_yarn:        resq 3                  ; qwen3: 1 rope.scaling.type yarn, factor (f32 bits), original_context_length
gg_tplf2:       resd 2                  ; HDR_FLAG2_* of the chat template
global g_tpl_calls, g_tpl_seen, g_tpl_form
g_tpl_calls:    resq 1                  ; 1: calls are Qwen3-Coder-Next's, 2: Qwen3-Coder-30B's (READY says so)
gg_tplk:        resq 1                  ; the chat template's kind (gg_tpl_sniff), 0: none known
gg_tpl_on:      resd 1                  ; gg_tpl_compile
gg_x_bias:      resq 1                  ; image offsets of the gg_walk_ext items, 0: none
gg_x_ropeff:    resq 1
gg_x_ropel:     resq 1
gg_x_lm:        resq 1
gg_x_whole:     resq 1
gg_x_spm:       resq 1                  ; the SentencePiece tables (gg_spm_post)
gg_spm:         resq 1                  ; 1: tokenizer.ggml.model llama (SentencePiece), 0: gpt2
gg_sc_off:      resq 1                  ; SentencePiece scores: address of the first, count
gg_sc_n:        resq 1
gg_bos:         resq 1                  ; tokenizer.ggml.bos_token_id, add_bos_token,
gg_addbos:      resq 1                  ; add_space_prefix (as read; gg_have says which were)
gg_addsp:       resq 1
gg_tok_txt:     resq 1                  ; bytes of the token texts in the file
gg_tplh:        resq 1                  ; FNV-1a of the chat template
gg_val:         resq 10                 ; values of keys 1..9 (u32, or float bits)
gg_q35:         resq 7                  ; values of keys 16..22
gg_tok_off:     resq 1                  ; tokens: address of the first string's length
gg_tok_n:       resq 1
gg_tt_off:      resq 1                  ; token types
gg_tt_n:        resq 1
gg_mg_off:      resq 1                  ; merges
gg_mg_n:        resq 1
gg_nt:          resq 1                  ; tensors
gg_spec:        resq 9                  ; 1 + id of the first token with each text of gg_spec_texts
gg_limit:       resq 1                  ; 1 + id of the last token that is not an UNUSED entry
gg_tokbytes:    resq 1                  ; bytes of the token texts in the image
gg_q4:          resq 1                  ; GQ_* groups kept as Q4_K
gg_q4pl:        resq 1                  ; GQ_* groups Q4_K in some layers only (HDR_FLAG_Q4_PL)
gg_pldef:       resq 1                  ; bytes of a gg_q4pl group's slots still to skip (PLFLUSH)
gg_wpos:        resq 1                  ; layout position
gg_rt:          resq 1                  ; the engine type of the matrix MR_ROWS lays out
gg_rt2:         resq 1                  ; and its second tensor's (LAY_Q35: gate | up)
%ifdef QWEN35
gg_lt_cur:      resq 1                  ; the layer's q35_lt entry (gg_walk35)
gg_run_t:       resd 1                  ; W_proj: weight type of the last run, -1 none
gg_run_rows:    resd 1                  ; W_proj: rows so far
alignb 8
gg_moe:         resq 1                  ; 1: general.architecture qwen35moe (gg_arch 2)
gg_next:        resq 1                  ; 1: general.architecture qwen3next (gg_moe 1, gg_arch 2)
gg_q3m:         resq 1                  ; 1: general.architecture qwen3moe (gg_moe 1, gg_arch 2):
                                        ; Qwen3 attention in every layer, no shared expert
gg_q4x:         resq 1                  ; 1: general.architecture qwen4exp (gg_moe 1, gg_arch 2)
g_q4k:          resq Q4K_SIZE           ; qwen4exp: its own keys (Q4K_*, constants.inc)
q4_lt:          resb MODEL_MAX_LAYERS * Q4L_STRIDE ; per layer what qwen4.inc reads (Q4L_*)
alignb 8
g_q4g:          resq 4                  ; output_hc_norm, _down, _up; the weight types of
                                        ; down, up (bytes 24, 25)
g_q4rec:        resb MODEL_MAX_LAYERS + 1 ; attention.recurrent_layers
g_q4cr:         resb MODEL_MAX_LAYERS + 1 ; attention.compress_ratios
alignb 8
gg_moev:        resq 4                  ; its expert_count, expert_used_count,
                                        ; expert_feed_forward_length, expert_shared_feed_forward_length
gg_moehave:     resq 1                  ; bit i: value i of gg_moev was read
gg_d2:          resq 1                  ; gg_tensor: the third dimension wanted (0: none)
%else
gg_d2:          resq 1
gg_muse:        resq 1                  ; 1: general.architecture muse-glimmer (gg_arch GA_GEMMA4)
gg_lmt:         resd 1                  ; engine type of the LM head's rows (gg_walk_lm)
                resd 1
gg_muls:        resq 1                  ; its logit_scale (f32 bits), 0: not read
gg_gm_nff:      resq 1                  ; gemma4: entries of gg_gm_ffa (0: feed_forward_length was one number)
gg_gm_ffa:      resd MODEL_MAX_LAYERS   ; feed_forward_length per layer
gg_gm_s:        resq 1                  ; layers with a KV cache of their own (the rest read layer S - 2 / S - 1)
gg_gm_kva:      resq 1                  ; a layer's KV place: sliding layers' KV heads (rows of their width)
gg_x_ple:       resq 1                  ; image offsets of per_layer_token_embd, per_layer_model_proj,
gg_x_plep:      resq 1                  ; per_layer_proj_norm (E2B / E4B)
gg_x_plen:      resq 1
gg_gm:          resq GG_NGM             ; gemma4: values of keys 93..106 (u32, or float bits)
gg_gmhave:      resq 1                  ; bit i: value i of gg_gm was read
gg_gm4:         resq 1                  ; 1: tokenizer.ggml.model gemma4 (merges over SentencePiece texts)
gg_gm_nkvh:     resq 1                  ; entries of gg_gm_kvh (0: head_count_kv was one number)
gg_gm_nswa:     resq 1                  ; entries of gg_gm_swa
gg_gm_stride:   resq 1                  ; gg_walk_gm: bytes of the largest layer
gg_x_gmff:      resq 1                  ; image offset of rope_freqs.weight (the global layers' divisors)
gg_gm_cur:      resq 1                  ; gg_gm_layer: the layer's gg_gm_lt entry, head width, KV rows
gg_gm_hd:       resq 1
gg_gm_kvd:      resq 1
gg_nm_dry:      resq 1                  ; NM_DRY: the caller's gg_dry
gg_nm_in:       resq 1                  ; and 1 while it keeps a place empty
gg_nemo:        resq 1                  ; 1: nemotron_h, 2: nemotron_h_moe (gg_arch GA_GRANITEH)
gg_nm_mtp:      resd 1                  ; 1: the last of them is the guessing layer (gg_nm_guess)
                resd 1
gg_nmlayers:    resq 1                  ; nemotron: the engine's layers (a mixer, its FFN block)
gg_nm_dummy:    resb 6 * TN_SIZE        ; gg_nm_remap: the first FFN block's attn_norm, up, down; a copy
gg_nm_map:      resb 2 * MODEL_MAX_LAYERS + 2 ; per engine layer the file layers of its mixer and FFN (0xFF: none)
gg_ghexp:       resq 1                  ; granitehybrid: expert_count (0: a dense FFN)
gg_ghx:         resq 6                  ; granitehybrid: expert_used_count, expert_feed_forward_length,
                                        ; expert_shared_feed_forward_length, expert_weights_norm,
                                        ; expert_weights_scale (f32 bits)
gg_ghrope:      resq 1                  ; granitehybrid: rope.scaling.finetuned (1: RoPE)
gg_gh_eps:      resq 1                  ; granitehybrid: the file's RMSNorm epsilon (f32 bits)
gg_gh_ext:      resq 1                  ; granitehybrid: bytes of a Mamba-2 layer's own tensors
gg_gh_lt:       resb MODEL_MAX_LAYERS * GHL_SZ ; its Mamba-2 layers (image offsets until gg_publish)
gg_gm_kvh:      resb MODEL_MAX_LAYERS + 1 ; KV heads per layer
gg_gm_swa:      resb MODEL_MAX_LAYERS + 1 ; 1: a sliding-window layer
alignb 8
gg_gm_lt:       resb MODEL_MAX_LAYERS * GM_LT_SZ ; the layers' tensors (image offsets until gg_publish)
gg_go:          resq GG_NGO             ; gpt-oss: values of keys 116..125 (u32, or float bits)
gg_gohave:      resq 1                  ; bit i: value i of gg_go was read
gg_x_golm:      resq 1                  ; image offset of output.weight (0: none)
gg_go_cur:      resq 1                  ; gg_go_layer: the layer's gg_go_lt entry
alignb 8
gg_go_lt:       resb MODEL_MAX_LAYERS * GO_LT_SZ ; the layers' tensors (image offsets until gg_publish)
gg_ds:          resq 1                  ; 1: general.architecture deepseek41 (gg_arch GA_GPTOSS)
gg_dshave:      resq 1                  ; bit i: key KEY_DS_QLORA + i was read
gg_x_dsmap:     resq 1                  ; image offset of the token map
gg_ds_lt:       resq DS_MAX_L * DSL_N   ; the layers' tensors (image offsets until gg_ds_publish)
global g_dsk
g_dsk:          resq mr_own             ; the values of its keys (ds_rules.inc), and widths made of them
global g_ds_lt
g_ds_lt:        resq 1                  ; gg_ds_lt, for deepseek.inc
gg_ik:          resq GG_NIK             ; inkling2_loop: values of its own keys (u32, or float bits)
gg_ikhave:      resq 1                  ; bit i: value i of gg_ik was read
gg_ik_nv:       resq 1                  ; the layers that run, the loop's once per pass
gg_x_iken:      resq 1                  ; image offsets of token_embd_norm, output_res_query, output.weight
gg_x_ikoq:      resq 1
gg_x_iklm:      resq 1
gg_ik_lt:       resb MODEL_MAX_LAYERS * IK_LT_SZ ; the layers' tensors (image offsets until gg_publish)
%endif
gg_qh_t:        resd 1                  ; gg_e_qhalf: weight type
gg_img:         resq 1
gg_imgsz:       resq 1
gg_tmp:         resq 1                  ; working memory: hash, pointer per token
gg_tmpsz:       resq 1
gg_hash:        resq 1
gg_ptrs:        resq 1
gg_mbp:         resq 1
gg_dry:         resq 1
gg_win:         resq 1                  ; the window (gg_src), what it holds: offset in the
gg_wat:         resq 1                  ; file, bytes
gg_wlen:        resq 1
gg_wof:         resq 1                  ; and whose they are: a tensor record's address
gg_tens:        resb TN_COUNT * TN_SIZE
%if SPLIT
gg_own_m:       resd 1                  ; GG_OWN: rows of the product the next tensors are part of, 0: none
gg_own_r:       resd 1                  ;   and those of them that are done
%endif
g_gg_fill:      resq 1                  ; bytes of the image's pages that pass 2 writes to (gg_fills),
g_gg_fill2m:    resq 1                  ; and in pages of 2 MiB; where what is counted ends
gg_fill_to:     resq 1
gg_fill2m_to:   resq 1
gg_badval:      resq 1                  ; gg_fail_key: the key is there, its value is refused
gg_sizing:      resq 1                  ; gg_walk_gm: 1 while it lays a layer out to see its size
g_gg_work:      resq 1                  ; what comes beside the image (gg_beside)
g_gg_kvn:       resq 1
g_gg_hd:        resq 1                  ; the head width
g_gg_kv1:       resq 1
g_gg_row:       resq 1
g_gg_st:        resq 1
g_gg_sb:        resq 1
g_gg_lay:       resq 1
gg_zero_end:
g_tpl_form:     resq 1                  ; --chat-form, 0: none (gg_form); set before gguf_load, so not in what that zeroes
g_any_weights:  resd 1                  ; --any-weights: gg_look looks at nothing (set before gguf_load, so not in what that zeroes)

section .bss
alignb 8
%if SPLIT
g_gg_part:      resq 2                  ; --split: this machine, machines (0: whole); main.asm
%endif
%if MTP_ON
g_gg_mtpw:      resd 1                  ; 1: the guessing layer is wanted (main.asm, before the file is read)
alignb 8
gg_trunk:       resq 1                  ; where the guessing layer's weights begin
g_gg_mtp:       resd 1                  ; 1: it is behind the trunk's layers (gg_mtp_is)
%endif
g_gg_mxg:       resd 1                  ; 1: the experts in groups of 16 rows (main.asm: AVX-512 VNNI)
g_gg_embt:      resd 1                  ; the embedding's and the LM head's compact type, 0: Q8_0 rows
g_gg_lmt:       resd 1
g_gg_cr:        resd 1                  ; 1: matrices in compact rows (main.asm: --fast-native with AVX-512 VNNI; gguf_cr.inc)
%if XG_ON
alignb 64
gg_gbuf:        resb MODEL_MAX_K + MODEL_MAX_K / 8 + 64 ; gg_rows: a row on its way into a group (K + K / 16, vector writes past it)
%endif
alignb 8
g_gg_q6:        resd 1                  ; 1: exact mode, --fast-native: Q6_K matrices keep their rows
g_gg_embq6:     resd 1                  ; ... the tied embedding / LM head is Q6_K rows
g_gg_lmq6:      resd 1                  ; ... the untied LM head is Q6_K rows
g_gg_q4any:     resd 1                  ; GQ_* groups Q4_K in some layer (gg_prescan)
g_gg_q6grp:     resd 1                  ; ... GQ_* groups with a Q6_K copy (gg_e_q6reg)
g_gg_qkvmix:    resd 1                  ; GQ_QKV: some layer's q|k|v is Q4_K, Q4_K, Q6_K (gg_e_qkvmix)
alignb 8
g_gg_q6r:       resq 4                  ; ... its bytes by group (gg_q6r)
g_gg_mixa:      resq 1                  ; gg_e_qkvmix: offset of its Q6_K rows
g_gg_mixr:      resq 1                  ; ... and its bytes
g_gg_ctab:      resq MODEL_MAX_LAYERS + 1 ; gg_copy_layout: per layer the offset of its part in the
gg_csize:       resq 1                  ; copy region, the region's bytes,
g_gg_cdelta:    resq 1                  ; ... its offset from the first layer
g_gg_coff:      resq 5                  ; ... offsets in a layer's part (QKV, mix, O, GU, DOWN)
gg_cbase:       resq 1                  ; ... the region's offset in the image
%if ARCH_GG
g_gh_on:        resq 1                  ; 1: a granitehybrid model (gg_publish; arch_reset clears it)
g_gh_lt:        resq 1                  ; its layers: GHL_SZ bytes each (constants.inc GHL_*)
g_nme_e:        resq 1                  ; nemotron_h_moe (nemoe.inc): experts (0: none), per token,
g_nme_k:        resq 1                  ; their width, 1: weights divided by their sum, then
g_nme_f:        resq 1                  ; times g_nme_scale (f32 bits)
g_nme_norm:     resq 1
g_nme_scale:    resq 1
g_gh_nssm:      resq 1                  ; Mamba-2 layers
g_gh_h:         resq 1                  ; H heads of P channels, state size N, G groups of B / C
g_gh_p:         resq 1
g_gh_n:         resq 1
g_gh_g:         resq 1
g_gh_inner:     resq 1                  ; H * P
g_gh_c:         resq 1                  ; conv channels: inner + 2 G N
g_gh_gsize:     resq 1                  ; inner / G: channels of a norm group
g_gh_eps:       resd 1                  ; f32 bits: the file's RMSNorm epsilon
g_gh_ready:     resd 1                  ; granite.inc gh_setup done for this model
%endif
