; ============================================================================
; opg.inc -- graph programs as NASM source: the macros that write a model
; family's graph program (the op runtime's TIEOPG1 format) into the current
; section, byte for byte, with nothing but NASM.
;
; A family source file:
;
;       %include "opg.inc"
;       family qwen3 1
;       ...                     (the statements below, one per line)
;       endfamily
;
; assembles alone to the program's bytes (nasm -f bin -o qwen3.opb qwen3.asm),
; or is included where a runtime carries it (prog_qwen3: %include
; "qwen3.asm", after an align 8). Comments are NASM's (';').
;
; Statements (a program starts with family and ends with endfamily):
;
;   family NAME ID          arch NAME|"NAME"...     tokenizer dense|qwen35
;   weights pack|gguf       flags N (llm_info)      shortname "Name"
;   scratch E               (the largest K of a matmul input)
;   context cap=E per_pos=E reserve=E [cache=E]
;                           (a context of MAXSEQ positions takes per_pos bytes for
;                           each, and cache, which may use L, per-layer tensors
;                           and MAXSEQ, in each layer)
;   requires E              (the program serves a file of its arch only when
;                           E, over the file's metadata, is not 0: picked
;                           before a program of the same arch listed after it)
;   u32 NAME = E            f32 NAME = E            (scalars, in order)
;   visits count=E layer=E  (a loop runs over so many visits, V, each of the layer
;                           that E over V gives: a layer may come more than once.
;                           for's L, the weights and the expressions go by the
;                           layer, the states by the visit)
;   check E                 (the file is refused unless E, over the scalars, is
;                           not 0: what the program's kernels and buffers take)
;   tensor NAME "gguf name" [optional] [types T...] shape k=E [m=E]
;   ltensor NAME "blk.%d.name" [optional] [types T...] shape k=E [m=E]
;                           (per layer. shape: the weights of a row and the
;                           rows, 1 when not given, that the model's keys give;
;                           a file with another shape is refused before any of
;                           it is read. Every tensor has one)
;                           (types: the GGUF types the program and its pack
;                           rows serve, f32 f16 bf16 q4_0 q5_0 q5_1 q8_0 q4_k q5_k q6_k iq4_nl
;                           iq4_xs mxfp4 nvfp4, and in a weights gguf program q3_k iq3_s, which
;                           its rows read as Q6_K (recode.inc);
;                           none: any; another type: the file is not served.
;                           T... test T...: those after test have only rows that no
;                           card has run (PM_FTEST, PM_XTEST), so the file is not
;                           served without TIE_FAST=t or TIE_EXACT=t)
;   act NAME E [rows]       (f32, E elements; rows: x MAX_CHUNK)
;   view NAME = ACT + E     (E elements into ACT's first row)
;   state NAME E [when E] [zero]  (per layer, E bytes, which may differ by layer;
;                           zero: zeroed at reset)
;   rope NAME static|angles theta=E dims=E
;   rope NAME logscale theta=E dims=E   (a value a position: 1, and past position
;                           dims 1 + theta ln((pos + 1) / dims))
;   graph forward|head ... end
;      for L in E ... end       if E ... [else ...] end
;      OPNAME key=value ...     (embed norm matmul rope_kv attention swiglu
;                               argmax last_row conv_l2 delta gated_norm
;                               ffn_glu moe_route moe_glu gate_add hc_pre
;                               hc_act hc_mix hc_add ple_rows ple_mix scale
;                               qsa_index norm_add norm_mul softcap geglu
;                               add_bias sgate conv_ssm ssm_scan ssm_norm relu2
;                               addto hc_cat norm_mix lane res_mix res_ctl conv_res heads
;                               attn_rel ple_in ple_gate steer;
;                               the keys below)
;
;   rope_kv's and attention's kvof=E, written before kcache: the caches are those of layer
;   E - 1 (0: the layer's own). In the head graph after a chunk both stand at the chunk's last
;   position.
;
;   attention's window=E: a sliding window, the positions a row sees, its
;   own among them (0: all). An expression, so any layers may have one:
;   window=(L % 2) ? 0 : win
;
; Expressions: integers, floats, scalar names, L (the layer), V (the visit: L
; without a visits statement), B (the graph's
; rows), WTS (weight bytes), MAXSEQ, CHUNK (1 in a prompt chunk's graph,
; 0 in a decode step's), EXACT (1 in exact mode, else 0), DRAFT (1 while the
; buffers are made for a run that drafts tokens, and while its draft block is
; recorded, else 0), STEER (where the engine steers and the layer has directions, the sum of: 1 for
; the stream after the layer, 2 for what the FFN adds to it, 4 for what the attention does; else 0), meta(@key) / meta_or(@key, E) and
; metaf / metaf_or for f32 values ('@' is "<general.architecture>."; a BOOL
; array of at most 64 entries is its bits, entry i as bit i),
; count(key) (the entries of an array of the metadata; a key that is not the
; architecture's in quotes: count("tokenizer.ggml.tokens")), ends(key, key) (the
; largest sum of two such arrays' entries of one index; 2^63 when an entry of
; the second is 0 or the arrays are not of one length),
; metamax(@key) / metasum(@key) (a per-layer key's largest value and its sum; of a key with one
; value for all layers that value, for both),
; serves(OP) (1 when the pack has a row for OP in this run's mode on this GPU, whatever the
; shapes, else 0: a graph can take one op for several where a kernel for them all has run),
; has(T), rows(T), cols(T), typeof(T) (the file's GGML type; Metal alone), f32(E), u32(E),
; sqrt(E), min/max(E, E), fdiv64(A, B, C) (f32: A / (B C) in binary64,
; rounded once), ring(W) (the rows a cache needs that is read through a sliding
; window of W positions: W - 1 and a prompt chunk's, up to a power of two;
; MAXSEQ where that is less, or W is 0), + - * / % << >> == != < <= > >= && || ! and
; c ? a : b. Float arithmetic is used when either side is f32. A weight is
; NAME, NAME[L] (a per-layer tensor) and NAME|OTHER (OTHER when NAME is
; absent). An op's value runs to the next key=. Write % with a space after
; it: NASM reads %1, %name and the like as its own.
;
; Format (little-endian): the magic 'TIEOPG1',0, then 35 dwords: version (1),
; family id, tokenizer, weight layout, then count / offset pairs of the
; string table (offsets into the string data, then the NUL-terminated
; strings), the expression table (offsets into the expression data, then
; the byte codes), scalars (expression, is f32), tensors (name string, per
; layer, optional), tensor references (tensor, fallback or -1), activations
; (expression, 0 / 1 rows / 2 view, base or -1), states (expression, when
; expression or -1, zero), RoPE tables (kind 1 static / 2 angles, theta and
; dims expressions), architectures (strings); the forward and head code's
; offsets and lengths; the context's cap, per-position and reserve
; expressions, flags, the short name's string, the scratch expression (or
; -1), and the offset of the tensors' type masks. The header takes 160
; bytes; every section starts 8-aligned, and the program ends so.
; Expressions are RPN byte codes, each ending in 0 (listed below).
; Graph code is records: op (1, op id, a word of field count, then per
; field: OPA offset word, kind byte, 0, value dword: an expression,
; activation, state, RoPE table or tensor reference), for (2, 0, 0, count
; expression, body length, body), if (3, 0, 0, condition, then and else
; lengths, bodies). Weight fields come first (w, w1, w2), the others in
; source order. Strings, expressions and tensor references are numbered in
; the order the source first uses them (an expression's operands before it;
; a state's when before its size; last, the family's name as the short name
; when there is no shortname, then the architectures), and strings and
; tensor references once each.
;
; Everything is computed by the preprocessor: the macros keep the program in
; numbered single-line macros and write it at endfamily as db / dd lines of
; constants (no labels), so the bytes do not depend on where they land.
; ============================================================================

%ifndef OPG_INC_ENGINE
%define OPG_INC_ENGINE

%assign OPG_P 0                         ; programs begun (names are per program)
%assign OPG_INFAM 0                     ; in family ... endfamily
%assign OPG_CG 0                        ; the graph being written (1 forward, 2 head)
%define OPG_LS ''                       ; the statement being read

; ---- field keys: OPG_KO_<op>_<key> offset, OPG_KK_<op>_<key> kind (op ''
; for every op's keys). Kinds: 1 u32 expression, 2 f32 expression, 3 W0,
; 4 W1, 5 W2 (weights), 6 a tensor in AUX, 7 activation, 8 state, 9 RoPE
%define OPG_KO__w       8
%define OPG_KK__w       3
%define OPG_KO__w1      272
%define OPG_KK__w1      4
%define OPG_KO__w2      288
%define OPG_KK__w2      5
%define OPG_KO__m       20
%define OPG_KK__m       1
%define OPG_KO__k       24
%define OPG_KK__k       1
%define OPG_KO__add     28
%define OPG_KK__add     1
%define OPG_KO__ldy     44
%define OPG_KK__ldy     1
; exact mode's rows of a product on Metal, which reads the file in place: 1 (the call says it), + 2 the Q6_K matrices as their
; Q8_0 rows, + 4 the Q4_K ones; none: Qwen3's rule (gpu/metal/prog.s xcv_flag)
%define OPG_KO_matmul_xcv 160
%define OPG_KK_matmul_xcv 1
%define OPG_KO_embed_xcv 160          ; (1: a Q4_K row as the file's values, not as its Q8_0 row)
%define OPG_KK_embed_xcv 1
; the call's rows, when they are not the graph's (after the weights)
%define OPG_KO__rows    300
%define OPG_KK__rows    1
%define OPG_KO__in      32
%define OPG_KK__in      7
%define OPG_KO__in2     36
%define OPG_KK__in2     7
%define OPG_KO__out     40
%define OPG_KK__out     7
%define OPG_KO__a3      208
%define OPG_KK__a3      7
%define OPG_KO__a4      212
%define OPG_KK__a4      7
%define OPG_KO__a5      216
%define OPG_KK__a5      7
%define OPG_KO__a6      220
%define OPG_KK__a6      7
%define OPG_KO__a7      224
%define OPG_KK__a7      7
; rope_kv and attention (AUX = 48)
%macro OPG_ATTKEYS 1
 %define OPG_KO_%1_qnorm        48
 %define OPG_KK_%1_qnorm        6
 %define OPG_KO_%1_knorm        56
 %define OPG_KK_%1_knorm        6
 %define OPG_KO_%1_kcache       64
 %define OPG_KK_%1_kcache       8
 %define OPG_KO_%1_vcache       72
 %define OPG_KK_%1_vcache       8
 %define OPG_KO_%1_cos          80
 %define OPG_KK_%1_cos          9
 %define OPG_KO_%1_sin          88
 %define OPG_KK_%1_sin          9
 %define OPG_KO_%1_nh           96
 %define OPG_KK_%1_nh           1
 %define OPG_KO_%1_nkv          100
 %define OPG_KK_%1_nkv          1
 %define OPG_KO_%1_hdim         104
 %define OPG_KK_%1_hdim         1
 %define OPG_KO_%1_kvstride     108
 %define OPG_KK_%1_kvstride     1
 %define OPG_KO_%1_scale        112
 %define OPG_KK_%1_scale        2
 %define OPG_KO_%1_eps          116
 %define OPG_KK_%1_eps          2
 %define OPG_KO_%1_flags        120
 %define OPG_KK_%1_flags        1
 %define OPG_KO_%1_rot          124
 %define OPG_KK_%1_rot          1
 %define OPG_KO_%1_maxseq       152
 %define OPG_KK_%1_maxseq       1
 %define OPG_KO_%1_bq           128
 %define OPG_KK_%1_bq           6
 %define OPG_KO_%1_bk           136
 %define OPG_KK_%1_bk           6
 %define OPG_KO_%1_bv           144
 %define OPG_KK_%1_bv           6
 %define OPG_KO_%1_kpool        156
 %define OPG_KK_%1_kpool        1
 %define OPG_KO_%1_window       160
 %define OPG_KK_%1_window       1
 %define OPG_KO_%1_sink         168
 %define OPG_KK_%1_sink         6
 %define OPG_KO_%1_kvof         164
 %define OPG_KK_%1_kvof         1
%endmacro
OPG_ATTKEYS rope_kv
OPG_ATTKEYS attention
%define OPG_KO_norm_weight      48
%define OPG_KK_norm_weight      6
%define OPG_KO_norm_eps         56
%define OPG_KK_norm_eps         2
%define OPG_KO_norm_flags       60
%define OPG_KK_norm_flags       1
%macro OPG_DELTAKEYS 1
 %define OPG_KO_%1_state        48
 %define OPG_KK_%1_state        8
 %define OPG_KO_%1_nqk          56
 %define OPG_KK_%1_nqk          1
 %define OPG_KO_%1_nv           60
 %define OPG_KK_%1_nv           1
 %define OPG_KO_%1_dk           64
 %define OPG_KK_%1_dk           1
 %define OPG_KO_%1_dv           68
 %define OPG_KK_%1_dv           1
%endmacro
OPG_DELTAKEYS conv_l2
OPG_DELTAKEYS delta
%define OPG_KO_conv_l2_eps      72
%define OPG_KK_conv_l2_eps      2
%define OPG_KO_scale_c          48
%define OPG_KK_scale_c          2
%define OPG_KO_softcap_c        48
%define OPG_KK_softcap_c        2
%define OPG_KO_norm_add_weight  48
%define OPG_KK_norm_add_weight  6
%define OPG_KO_norm_add_eps     56
%define OPG_KK_norm_add_eps     2
%define OPG_KO_norm_add_scale   64
%define OPG_KK_norm_add_scale   6
%define OPG_KO_steer_scale      64
%define OPG_KK_steer_scale      6
%define OPG_KO_steer_place      72
%define OPG_KK_steer_place      1
%define OPG_KO_steer_copies     76
%define OPG_KK_steer_copies     1
%define OPG_KO_norm_mul_weight  48
%define OPG_KK_norm_mul_weight  6
%define OPG_KO_norm_mul_eps     56
%define OPG_KK_norm_mul_eps     2
%define OPG_KO_norm_mul_c       64
%define OPG_KK_norm_mul_c       2
%define OPG_KO_norm_mix_weight 48
%define OPG_KK_norm_mix_weight 6
%define OPG_KO_norm_mix_eps    56
%define OPG_KK_norm_mix_eps    2
%define OPG_KO_norm_mix_c      60
%define OPG_KK_norm_mix_c      2
%define OPG_KO_norm_mix_scale  64
%define OPG_KK_norm_mix_scale  6
%define OPG_KO_norm_mix_wa     72
%define OPG_KK_norm_mix_wa     6
%define OPG_KO_norm_mix_wb     80
%define OPG_KK_norm_mix_wb     6
%define OPG_KO_norm_mix_wf     88
%define OPG_KK_norm_mix_wf     6
%define OPG_KO_norm_mix_wr     96
%define OPG_KK_norm_mix_wr     6
%define OPG_KO_norm_mix_we     104
%define OPG_KK_norm_mix_we     6
%define OPG_KO_gated_norm_eps   56
%define OPG_KK_gated_norm_eps   2
%define OPG_KO_gated_norm_hdim  60
%define OPG_KK_gated_norm_hdim  1
%define OPG_KO_moe_route_used   48
%define OPG_KK_moe_route_used   1
%define OPG_KO_moe_route_flags  52
%define OPG_KK_moe_route_flags  1
%define OPG_KO_moe_route_bias   64
%define OPG_KK_moe_route_bias   6
%define OPG_KO_moe_glu_bg       64
%define OPG_KK_moe_glu_bg       6
%define OPG_KO_moe_glu_bu       72
%define OPG_KK_moe_glu_bu       6
%define OPG_KO_moe_glu_bd       80
%define OPG_KK_moe_glu_bd       6
%define OPG_KO_moe_glu_flags    52
%define OPG_KK_moe_glu_flags    1
%define OPG_KO_moe_glu_act      88
%define OPG_KK_moe_glu_act      1
%define OPG_KO_moe_glu_ds       96
%define OPG_KK_moe_glu_ds       6
%define OPG_KO_moe_glu_sum      104
%define OPG_KK_moe_glu_sum      1
%define OPG_KO_moe_route_scale  92
%define OPG_KK_moe_route_scale  2
%define OPG_KO_moe_route_ds     96
%define OPG_KK_moe_route_ds     6
%define OPG_KO_moe_glu_gs       112
%define OPG_KK_moe_glu_gs       6
%define OPG_KO_moe_glu_beta     120
%define OPG_KK_moe_glu_beta     2
%define OPG_KO_moe_glu_beta2    124
%define OPG_KK_moe_glu_beta2    2
%define OPG_KO_moe_glu_used     48
%define OPG_KK_moe_glu_used     1
%define OPG_KO_moe_glu_nexp     56
%define OPG_KK_moe_glu_nexp     1
%define OPG_KO_gated_norm_flags 64
%define OPG_KK_gated_norm_flags 1
%macro OPG_HCKEYS 1
 %define OPG_KO_%1_hc           48
 %define OPG_KK_%1_hc           1
 %define OPG_KO_%1_eps          52
 %define OPG_KK_%1_eps          2
 %define OPG_KO_%1_flags        56
 %define OPG_KK_%1_flags        1
%endmacro
OPG_HCKEYS hc_pre
OPG_HCKEYS hc_act
OPG_HCKEYS hc_mix
OPG_HCKEYS hc_add
OPG_HCKEYS hc_cat
%define OPG_KO_hc_add_col       60
%define OPG_KK_hc_add_col       1
%define OPG_KO_hc_act_ldx       64
%define OPG_KK_hc_act_ldx       1
%define OPG_KO_hc_add_ldx       64
%define OPG_KK_hc_add_ldx       1
%define OPG_KO_conv_l2_ldx      76
%define OPG_KK_conv_l2_ldx      1
%define OPG_KO_gated_norm_ldz   68
%define OPG_KK_gated_norm_ldz   1
%define OPG_KO_ple_rows_state   48
%define OPG_KK_ple_rows_state   8
%define OPG_KO_ple_rows_n       56
%define OPG_KK_ple_rows_n       1
%define OPG_KO_ple_rows_per     60
%define OPG_KK_ple_rows_per     1
%define OPG_KO_ple_rows_eos     64
%define OPG_KK_ple_rows_eos     1
%define OPG_KO_ple_mix_conv     48
%define OPG_KK_ple_mix_conv     6
%define OPG_KO_ple_mix_state    56
%define OPG_KK_ple_mix_state    8
%define OPG_KO_ple_mix_hc       64
%define OPG_KK_ple_mix_hc       1
%define OPG_KO_ple_mix_eps      68
%define OPG_KK_ple_mix_eps      2
%define OPG_KO_ple_mix_n        72
%define OPG_KK_ple_mix_n        1
%define OPG_KO_ple_mix_kern     76
%define OPG_KK_ple_mix_kern     1
%define OPG_KO_conv_ssm_state   48
%define OPG_KK_conv_ssm_state   8
%define OPG_KO_conv_ssm_ldx     56
%define OPG_KK_conv_ssm_ldx     1
%define OPG_KO_conv_ssm_col     60
%define OPG_KK_conv_ssm_col     1
%define OPG_KO_ssm_scan_state   48
%define OPG_KK_ssm_scan_state   8
%define OPG_KO_ssm_scan_nh      56
%define OPG_KK_ssm_scan_nh      1
%define OPG_KO_ssm_scan_hdim    60
%define OPG_KK_ssm_scan_hdim    1
%define OPG_KO_ssm_scan_n       64
%define OPG_KK_ssm_scan_n       1
%define OPG_KO_ssm_scan_groups  68
%define OPG_KK_ssm_scan_groups  1
%define OPG_KO_ssm_scan_ldz     72
%define OPG_KK_ssm_scan_ldz     1
%define OPG_KO_ssm_scan_col     76
%define OPG_KK_ssm_scan_col     1
%define OPG_KO_ssm_norm_weight  48
%define OPG_KK_ssm_norm_weight  6
%define OPG_KO_ssm_norm_eps     56
%define OPG_KK_ssm_norm_eps     2
%define OPG_KO_ssm_norm_hdim    60
%define OPG_KK_ssm_norm_hdim    1
%define OPG_KO_ssm_norm_ldx     64
%define OPG_KK_ssm_norm_ldx     1
%define OPG_KO_res_mix_n 48
%define OPG_KK_res_mix_n 1
%define OPG_KO_res_mix_first 52
%define OPG_KK_res_mix_first 1
%define OPG_KO_res_mix_slots 56
%define OPG_KK_res_mix_slots 1
%define OPG_KO_res_mix_eps 60
%define OPG_KK_res_mix_eps 2
%define OPG_KO_res_ctl_eps 48
%define OPG_KK_res_ctl_eps 2
%define OPG_KO_conv_res_state 48
%define OPG_KK_conv_res_state 8
%define OPG_KO_conv_res_c 56
%define OPG_KK_conv_res_c 2
%define OPG_KO_conv_res_hdim 60
%define OPG_KK_conv_res_hdim 1
%define OPG_KO_heads_scale 48
%define OPG_KK_heads_scale 6
%define OPG_KO_heads_tau 56
%define OPG_KK_heads_tau 9
%define OPG_KO_heads_cache 64
%define OPG_KK_heads_cache 8
%define OPG_KO_heads_nh 72
%define OPG_KK_heads_nh 1
%define OPG_KO_heads_hdim 76
%define OPG_KK_heads_hdim 1
%define OPG_KO_heads_ring 80
%define OPG_KK_heads_ring 1
%define OPG_KO_heads_max 84
%define OPG_KK_heads_max 2
%define OPG_KO_heads_eps 88
%define OPG_KK_heads_eps 2
%define OPG_KO_ple_in_weight 48
%define OPG_KK_ple_in_weight 6
%define OPG_KO_ple_in_eps 56
%define OPG_KK_ple_in_eps 2
%define OPG_KO_ple_in_c 60
%define OPG_KK_ple_in_c 2
%define OPG_KO_ple_in_c2 64
%define OPG_KK_ple_in_c2 2
%define OPG_KO_ple_in_n 68
%define OPG_KK_ple_in_n 1
%define OPG_KO_ple_gate_col 48
%define OPG_KK_ple_gate_col 1
%define OPG_KO_ple_gate_ldx 52
%define OPG_KK_ple_gate_ldx 1
%define OPG_KO_attn_rel_kcache 64
%define OPG_KK_attn_rel_kcache 8
%define OPG_KO_attn_rel_vcache 72
%define OPG_KK_attn_rel_vcache 8
%define OPG_KO_attn_rel_nh 96
%define OPG_KK_attn_rel_nh 1
%define OPG_KO_attn_rel_nkv 100
%define OPG_KK_attn_rel_nkv 1
%define OPG_KO_attn_rel_hdim 104
%define OPG_KK_attn_rel_hdim 1
%define OPG_KO_attn_rel_kvstride 108
%define OPG_KK_attn_rel_kvstride 1
%define OPG_KO_attn_rel_scale 112
%define OPG_KK_attn_rel_scale 2
%define OPG_KO_attn_rel_window 160
%define OPG_KK_attn_rel_window 1
%define OPG_KO_attn_rel_ring 164
%define OPG_KK_attn_rel_ring 1
%define OPG_KO_qsa_index_raw    48
%define OPG_KK_qsa_index_raw    8
%define OPG_KO_qsa_index_pool   56
%define OPG_KK_qsa_index_pool   8
%define OPG_KO_qsa_index_nh     64
%define OPG_KK_qsa_index_nh     1
%define OPG_KO_qsa_index_hd     68
%define OPG_KK_qsa_index_hd     1
%define OPG_KO_qsa_index_top    72
%define OPG_KK_qsa_index_top    1
%define OPG_KO_qsa_index_kpool  76
%define OPG_KK_qsa_index_kpool  1
%define OPG_KO_qsa_index_eps    80
%define OPG_KK_qsa_index_eps    2
%define OPG_KO_qsa_index_rot    84
%define OPG_KK_qsa_index_rot    1
%define OPG_KO_qsa_index_theta  88
%define OPG_KK_qsa_index_theta  2

; GGUF tensor types (types T...)
%define OPG_GT_f32      0
%define OPG_GT_f16      1
%define OPG_GT_q4_0     2
%define OPG_GT_q4_1     3
%define OPG_GT_q5_0     6
%define OPG_GT_q5_1     7
%define OPG_GT_q8_0     8
%define OPG_GT_q4_k     12
%define OPG_GT_q5_k     13
%define OPG_GT_q6_k     14
%define OPG_GT_bf16     30
%define OPG_GT_q2_k     10
%define OPG_GT_q3_k     11
%define OPG_GT_iq3_s    21
%define OPG_GT_iq4_nl   20
%define OPG_GT_iq4_xs   23
%define OPG_GT_mxfp4    31              ; (type 39, in the masks' bit 31: no file has a type 31)
%define OPG_GT_nvfp4    5               ; (type 40, in bit 5: ggml took type 5 back)

; expression byte codes (the runtime's evaluator)
; END 0, U32 1 (+ dword), F32 2 (+ dword), META 3 (+ string), META_OR 4
; (+ string; the default below it), SCALAR 5, LAYER 6, ROWS 7, COLS 8, HAS 9
; (+ tensor reference), BROWS 10, WTS 11, MAXSEQ 12, EXACT 13, CHUNK 14, COUNT 15 (+ string); ADD 0x10 SUB
; MUL DIV MOD EQ NE LT LE GT GE LAND LOR NOT SEL MIN MAX(0x20) SHL SHR(0x22) RING(0x23);
; ENDS 0x26 (+ string, string); DRAFT 0x27; SERVES 0x28 (+ op id); VISIT 0x29; TYPEOF 0x2a (+ tensor reference); STEER 0x2b;
; FADD 0x30 FSUB FMUL FDIV U2F F2U FSQRT FLT FGT(0x38) FDIV64(0x39: c b a ->
; (float)(a / (b c)) in binary64, rounded once); METAMAX 0x24 METASUM 0x25 (+ string)

%define OPG_ISD(c) ((c) >= '0' && (c) <= '9')
%define OPG_ISW(c) (((c) >= 'a' && (c) <= 'z') || ((c) >= 'A' && (c) <= 'Z') || OPG_ISD(c) || (c) == '_')
%define OPG_ISX(c) (OPG_ISD(c) || ((c) >= 'a' && (c) <= 'f') || ((c) >= 'A' && (c) <= 'F'))
%define OPG_ISK(c) (OPG_ISW(c) || (c) == '.')
%define OPG_NOTQ(c) ((c) != '"' && (c) != 0)

%macro OPG_ERR 1
 %strcat OPG_EM 'opg: ', %1, ': ', OPG_LS
 %error OPG_EM
%endmacro

; ---- the lexer: OPG_LS -> tokens 1 .. OPG_TN: OPG_TT_i type (1 integer,
; 2 float, 3 word, 4 @key, 5 "string", 6 punctuation; 0 past the end) and
; OPG_TV_i value (the integer; the float's binary32 bits; the text as a
; string; the punctuation as a character constant, '<=' for two)

%macro OPG_CHAR 1                       ; OPG_CH = OPG_LS's character %1 (from 1), 0 past its end
 %assign OPG_CI %1
 %if OPG_CI > OPG_LL
  %assign OPG_CH 0
 %else
  %substr OPG_C OPG_LS OPG_CI
  %assign OPG_CH OPG_C
 %endif
%endmacro

%macro OPG_SCAN 2                       ; OPG_K = the first index from %1 whose character is not %2
 %assign OPG_K %1
 %rep OPG_LL + 1
  OPG_CHAR OPG_K
  %if %2(OPG_CH)
   %assign OPG_K OPG_K + 1
  %else
   %exitrep
  %endif
 %endrep
%endmacro

%macro OPG_TOK 2                        ; a token: type, value
 %assign OPG_TN OPG_TN + 1
 %assign OPG_TT_%[OPG_TN] %1
 %xdefine OPG_TV_%[OPG_TN] %2
%endmacro

%macro OPG_F32BITS 0                    ; OPG_D (binary64 bits, positive) -> OPG_FV (binary32, nearest even)
 %assign OPG_FE (OPG_D >> 52) & 0x7ff
 %assign OPG_FM OPG_D & 0xfffffffffffff
 %if OPG_FE == 0 && OPG_FM == 0
  %assign OPG_FV 0
 %else
  %assign OPG_FE OPG_FE - 1023 + 127
  %assign OPG_FM OPG_FM | (1 << 52)
  %assign OPG_FQ OPG_FM >> 29
  %assign OPG_FR OPG_FM & 0x1fffffff
  %if (OPG_FR > 0x10000000) || ((OPG_FR == 0x10000000) && ((OPG_FQ & 1) == 1))
   %assign OPG_FQ OPG_FQ + 1
  %endif
  %if OPG_FQ == 0x1000000
   %assign OPG_FQ OPG_FQ >> 1
   %assign OPG_FE OPG_FE + 1
  %endif
  %if OPG_FE < 1 || OPG_FE > 254
   OPG_ERR 'float outside f32 normal numbers'
   %assign OPG_FE 0
  %endif
  %assign OPG_FV (OPG_FE << 23) | (OPG_FQ & 0x7fffff)
 %endif
%endmacro

%macro OPG_LEXNUM 0                     ; a number at OPG_I
 %assign OPG_J OPG_I
 %assign OPG_NK 1                       ; 1 integer, 2 float
 %assign OPG_NE 0                       ; a float's exponent without a '.': its index
 OPG_CHAR OPG_I + 2
 %if OPG_C0 == '0' && (OPG_C1 == 'x' || OPG_C1 == 'X') && OPG_ISX(OPG_CH)
  OPG_SCAN OPG_I + 2, OPG_ISX
 %else
  OPG_SCAN OPG_I, OPG_ISD
  OPG_CHAR OPG_K
  %if OPG_CH == '.'
   %assign OPG_NK 2
   OPG_SCAN OPG_K + 1, OPG_ISD
  %endif
  OPG_CHAR OPG_K
  %if OPG_CH == 'e' || OPG_CH == 'E'
   %assign OPG_KE OPG_K
   OPG_CHAR OPG_KE + 1
   %assign OPG_E1 OPG_CH
   OPG_CHAR OPG_KE + 2
   %if OPG_ISD(OPG_E1)
    %if OPG_NK == 1
     %assign OPG_NE OPG_KE
    %endif
    %assign OPG_NK 2
    OPG_SCAN OPG_KE + 1, OPG_ISD
   %elif (OPG_E1 == '+' || OPG_E1 == '-') && OPG_ISD(OPG_CH)
    %if OPG_NK == 1
     %assign OPG_NE OPG_KE
    %endif
    %assign OPG_NK 2
    OPG_SCAN OPG_KE + 2, OPG_ISD
   %endif
  %endif
 %endif
 %if OPG_NE                             ; 1e5: NASM's floats want 1.e5
  %substr OPG_SUB OPG_LS OPG_J, OPG_NE - OPG_J
  %substr OPG_SUB2 OPG_LS OPG_NE, OPG_K - OPG_NE
  %strcat OPG_SUB OPG_SUB, '.', OPG_SUB2
 %else
  %substr OPG_SUB OPG_LS OPG_J, OPG_K - OPG_J
  %substr OPG_SUB2 OPG_LS OPG_K - 1
  %if OPG_SUB2 == '.'                   ; 1. is 1.0 to NASM
   %strcat OPG_SUB OPG_SUB, '0'
  %endif
 %endif
 %deftok OPG_NT OPG_SUB
 %if OPG_NK == 1
  %assign OPG_NV OPG_NT
 %else
  %assign OPG_D __?float64?__(OPG_NT)
  OPG_F32BITS
  %assign OPG_NV OPG_FV
 %endif
 OPG_TOK OPG_NK, OPG_NV
 %assign OPG_I OPG_K
%endmacro

%macro OPG_LEX 0
 %strlen OPG_LL OPG_LS
 %assign OPG_TN 0
 %assign OPG_I 1
 %rep OPG_LL                            ; (each pass takes a character or more)
  %if OPG_I <= OPG_LL
  OPG_CHAR OPG_I
  %assign OPG_C0 OPG_CH
  OPG_CHAR OPG_I + 1
  %assign OPG_C1 OPG_CH
  %assign OPG_PC OPG_C0 + OPG_C1 * 256
  %if OPG_C0 == ' ' || OPG_C0 == 9
   %assign OPG_I OPG_I + 1
  %elif OPG_ISD(OPG_C0)
   OPG_LEXNUM
  %elif OPG_C0 == '@'
   OPG_SCAN OPG_I + 1, OPG_ISK
   %if OPG_K == OPG_I + 1
    OPG_ERR 'a name after @'
    %assign OPG_K OPG_K + 1
   %endif
   %substr OPG_SUB OPG_LS OPG_I, OPG_K - OPG_I
   OPG_TOK 4, OPG_SUB
   %assign OPG_I OPG_K
  %elif OPG_ISW(OPG_C0)
   OPG_SCAN OPG_I, OPG_ISW
   %substr OPG_SUB OPG_LS OPG_I, OPG_K - OPG_I
   OPG_TOK 3, OPG_SUB
   %assign OPG_I OPG_K
  %elif OPG_C0 == '"'
   OPG_SCAN OPG_I + 1, OPG_NOTQ
   %if OPG_CH != '"'
    OPG_ERR 'unterminated string'
   %endif
   %substr OPG_SUB OPG_LS OPG_I + 1, OPG_K - OPG_I - 1
   OPG_TOK 5, OPG_SUB
   %assign OPG_I OPG_K + 1
  %elif OPG_PC == '==' || OPG_PC == '!=' || OPG_PC == '<=' || OPG_PC == '>=' || OPG_PC == '<<' || OPG_PC == '>>' || OPG_PC == '&&' || OPG_PC == '||'
   OPG_TOK 6, OPG_PC
   %assign OPG_I OPG_I + 2
  %elif OPG_C0 == '+' || OPG_C0 == '-' || OPG_C0 == '*' || OPG_C0 == '/' || OPG_C0 == 37 || OPG_C0 == '(' || OPG_C0 == ')' || OPG_C0 == '<' || OPG_C0 == '>' || OPG_C0 == '!' || OPG_C0 == '?' || OPG_C0 == ':' || OPG_C0 == ',' || OPG_C0 == '|' || OPG_C0 == '[' || OPG_C0 == ']' || OPG_C0 == '='
   OPG_TOK 6, OPG_C0
   %assign OPG_I OPG_I + 1
  %else
   OPG_ERR 'bad character'
   %assign OPG_I OPG_I + 1
  %endif
  %endif
 %endrep
 %assign OPG_K OPG_TN + 1
 %rep 4
  %assign OPG_TT_%[OPG_K] 0
  %assign OPG_TV_%[OPG_K] 0
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

%macro OPG_STMT 1+                      ; a statement's text -> tokens
 %defstr OPG_LS %1
 OPG_LEX
 %assign OPG_END_ OPG_TN + 1
%endmacro

%macro OPG_ISP 2                        ; OPG_R = token %1 is the punctuation %2 (and before OPG_END_)
 %assign OPG_R 0
 %assign OPG_RX %1
 %if OPG_RX < OPG_END_
  %if OPG_TT_%[OPG_RX] == 6
   %if OPG_TV_%[OPG_RX] == %2
    %assign OPG_R 1
   %endif
  %endif
 %endif
%endmacro

%macro OPG_NEEDP 3                      ; token %1 must be the punctuation %2 (%3: its text)
 OPG_ISP %1, %2
 %if !OPG_R
  OPG_ERR %3
 %endif
%endmacro

%macro OPG_ISKW 2                       ; OPG_R = token %1 is the word %2 (and before OPG_END_)
 %assign OPG_R 0
 %assign OPG_RX %1
 %if OPG_RX < OPG_END_
  %if OPG_TT_%[OPG_RX] == 3
   %deftok OPG_RW OPG_TV_%[OPG_RX]
   %ifidn OPG_RW, %2
    %assign OPG_R 1
   %endif
  %endif
 %endif
%endmacro

%macro OPG_WORD 1                       ; token %1 must be a word: OPG_W (as a token)
 %assign OPG_RX %1
 %if OPG_RX >= OPG_END_
  OPG_ERR 'a name expected'
  %define OPG_W OPG_none_
 %elif OPG_TT_%[OPG_RX] != 3
  OPG_ERR 'a name expected'
  %define OPG_W OPG_none_
 %else
  %deftok OPG_W OPG_TV_%[OPG_RX]
 %endif
%endmacro

; ---- the program's tables

%macro OPG_INTERN 0                     ; the string OPG_SV -> OPG_SID (a new one at the end)
 %assign OPG_SID -1
 %assign OPG_IK 0
 %rep OPG_SN
  %ifidn OPG_S_%[OPG_IK], OPG_SV
   %assign OPG_SID OPG_IK
   %exitrep
  %else
   %assign OPG_IK OPG_IK + 1
  %endif
 %endrep
 %if OPG_SID < 0
  %xdefine OPG_S_%[OPG_SN] OPG_SV
  %strlen OPG_SL_%[OPG_SN] OPG_SV
  %assign OPG_SID OPG_SN
  %assign OPG_SN OPG_SN + 1
 %endif
%endmacro

%macro OPG_EB 1                         ; a byte to OPG_CB (OPG_CBN bytes)
 %assign OPG_BV (%1) & 0xff
 %if OPG_CBN
  %xdefine OPG_CB OPG_CB, OPG_BV
 %else
  %xdefine OPG_CB OPG_BV
 %endif
 %assign OPG_CBN OPG_CBN + 1
%endmacro

%macro OPG_EI 1                         ; a dword to OPG_CB
 %assign OPG_IV (%1) & 0xffffffff
 OPG_EB OPG_IV
 OPG_EB OPG_IV >> 8
 OPG_EB OPG_IV >> 16
 OPG_EB OPG_IV >> 24
%endmacro

%macro OPG_TREF 2                       ; tensor reference (%1, fallback %2 or -1) -> OPG_TRID
 %assign OPG_RT %1
 %assign OPG_RF1 (%2) + 1
 %ifdef OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1]
  %assign OPG_TRID OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1]
 %else
  %assign OPG_N%[OPG_P]_tr_%[OPG_RT]_%[OPG_RF1] OPG_TRC
  %assign OPG_TRT_%[OPG_TRC] OPG_RT
  %assign OPG_TRF_%[OPG_TRC] OPG_RF1 - 1
  %assign OPG_TRID OPG_TRC
  %assign OPG_TRC OPG_TRC + 1
 %endif
%endmacro

%macro OPG_TENSOR_ 1                    ; the tensor named by token %1 -> OPG_TNID
 OPG_WORD %1
 %ifdef OPG_N%[OPG_P]_tn_%[OPG_W]
  %assign OPG_TNID OPG_N%[OPG_P]_tn_%[OPG_W]
 %else
  OPG_ERR 'unknown tensor'
  %assign OPG_TNID 0
 %endif
%endmacro

%macro OPG_TREFP 1                      ; a weight at token %1: NAME, NAME[L], NAME|OTHER -> OPG_TRID, OPG_TRNX (the token after it)
 %assign OPG_TRNX %1
 OPG_TENSOR_ OPG_TRNX
 %assign OPG_TRA OPG_TNID
 %assign OPG_TRB -1
 %assign OPG_TRNX OPG_TRNX + 1
 OPG_ISP OPG_TRNX, '['
 %if OPG_R
  OPG_ISKW OPG_TRNX + 1, L
  %if !OPG_R
   OPG_ERR 'expected L in [ ]'
  %endif
  OPG_NEEDP OPG_TRNX + 2, ']', 'expected ]'
  %assign OPG_TRNX OPG_TRNX + 3
 %endif
 OPG_ISP OPG_TRNX, '|'
 %if OPG_R
  OPG_TENSOR_ OPG_TRNX + 1
  %assign OPG_TRB OPG_TNID
  %assign OPG_TRNX OPG_TRNX + 2
 %endif
 OPG_TREF OPG_TRA, OPG_TRB
%endmacro

; ---- expressions: shunting-yard over tokens, the byte code in the order of
; a recursive descent (operands, then the operator; c ? a : b as c a b SEL)

%macro OPG_VPUSH 1                      ; a value's type (1: f32)
 %assign OPG_VSN OPG_VSN + 1
 %assign OPG_VS_%[OPG_VSN] %1
%endmacro

%macro OPG_VPOP 0                       ; -> OPG_VT
 %if OPG_VSN > 0
  %assign OPG_VT OPG_VS_%[OPG_VSN]
  %assign OPG_VSN OPG_VSN - 1
 %else
  %assign OPG_VT 0                      ; (after an error)
 %endif
%endmacro

%macro OPG_OPUSH 3                      ; an operator: kind (1 binary, 2 !, 3 '(', 4 function, 5 '?', 6 ':'), value, aux
 %assign OPG_OSN OPG_OSN + 1
 %assign OPG_OK_%[OPG_OSN] %1
 %assign OPG_OV_%[OPG_OSN] %2
 %assign OPG_OA_%[OPG_OSN] %3
%endmacro

%macro OPG_PREC 1                       ; a binary operator's precedence -> OPG_PR (0: not one)
 %assign OPG_PX %1
 %assign OPG_PR 0
 %if OPG_PX == '||'
  %assign OPG_PR 1
 %elif OPG_PX == '&&'
  %assign OPG_PR 2
 %elif OPG_PX == '==' || OPG_PX == '!='
  %assign OPG_PR 3
 %elif OPG_PX == '<' || OPG_PX == '<=' || OPG_PX == '>' || OPG_PX == '>='
  %assign OPG_PR 4
 %elif OPG_PX == '<<' || OPG_PX == '>>'
  %assign OPG_PR 5
 %elif OPG_PX == '+' || OPG_PX == '-'
  %assign OPG_PR 6
 %elif OPG_PX == '*' || OPG_PX == '/' || OPG_PX == 37
  %assign OPG_PR 7
 %endif
%endmacro

%macro OPG_XBIN 1                       ; emit binary operator %1 on the top two values
 %assign OPG_BOP %1
 OPG_VPOP
 %assign OPG_BR OPG_VT
 OPG_VPOP
 %assign OPG_BL OPG_VT
 %assign OPG_BC 0
 %assign OPG_BRES 0
 %if OPG_BL || OPG_BR
  %if OPG_BOP == '+'
   %assign OPG_BC 0x30
   %assign OPG_BRES 1
  %elif OPG_BOP == '-'
   %assign OPG_BC 0x31
   %assign OPG_BRES 1
  %elif OPG_BOP == '*'
   %assign OPG_BC 0x32
   %assign OPG_BRES 1
  %elif OPG_BOP == '/'
   %assign OPG_BC 0x33
   %assign OPG_BRES 1
  %elif OPG_BOP == '<'
   %assign OPG_BC 0x37
  %elif OPG_BOP == '>'
   %assign OPG_BC 0x38
  %else
   OPG_ERR 'operator on floats'
  %endif
 %else
  %if OPG_BOP == '+'
   %assign OPG_BC 0x10
  %elif OPG_BOP == '-'
   %assign OPG_BC 0x11
  %elif OPG_BOP == '*'
   %assign OPG_BC 0x12
  %elif OPG_BOP == '/'
   %assign OPG_BC 0x13
  %elif OPG_BOP == 37
   %assign OPG_BC 0x14
  %elif OPG_BOP == '=='
   %assign OPG_BC 0x15
  %elif OPG_BOP == '!='
   %assign OPG_BC 0x16
  %elif OPG_BOP == '<'
   %assign OPG_BC 0x17
  %elif OPG_BOP == '<='
   %assign OPG_BC 0x18
  %elif OPG_BOP == '>'
   %assign OPG_BC 0x19
  %elif OPG_BOP == '>='
   %assign OPG_BC 0x1a
  %elif OPG_BOP == '&&'
   %assign OPG_BC 0x1b
  %elif OPG_BOP == '||'
   %assign OPG_BC 0x1c
  %elif OPG_BOP == '<<'
   %assign OPG_BC 0x21
  %elif OPG_BOP == '>>'
   %assign OPG_BC 0x22
  %endif
 %endif
 OPG_EB OPG_BC
 OPG_VPUSH OPG_BRES
%endmacro

%macro OPG_XSEL 0                       ; c a b -> SEL
 OPG_VPOP
 %assign OPG_SB OPG_VT
 OPG_VPOP
 %assign OPG_SA OPG_VT
 OPG_VPOP
 OPG_EB 0x1e
 OPG_VPUSH OPG_SA || OPG_SB
%endmacro

%macro OPG_XRED 2                       ; pop binary operators of precedence >= %1 and !; with %2, finished ternaries too
 %assign OPG_RP %1
 %assign OPG_XGO 1
 %rep OPG_OSN + 1
  %if OPG_OSN == 0
   %assign OPG_XGO 0
  %else
   %assign OPG_OKT OPG_OK_%[OPG_OSN]
   %assign OPG_OVT OPG_OV_%[OPG_OSN]
   %assign OPG_PR 0
   %if OPG_OKT == 1
    OPG_PREC OPG_OVT
   %endif
  %endif
  %if !OPG_XGO
  %elif OPG_OKT == 1 && OPG_PR >= OPG_RP
   %assign OPG_OSN OPG_OSN - 1
   OPG_XBIN OPG_OVT
  %elif OPG_OKT == 2
   %assign OPG_OSN OPG_OSN - 1
   OPG_VPOP
   OPG_EB 0x1d
   OPG_VPUSH 0
  %elif OPG_OKT == 6 && %2
   %assign OPG_OSN OPG_OSN - 1
   OPG_XSEL
  %else
   %assign OPG_XGO 0
  %endif
  %if !OPG_XGO
   %exitrep
  %endif
 %endrep
%endmacro

%macro OPG_XKEY 1                       ; token %1 is meta's key: OPG_SV
 %assign OPG_RX %1
 %if OPG_RX >= OPG_END_
  OPG_ERR 'a key expected'
  %define OPG_SV 'none'
 %elif OPG_TT_%[OPG_RX] < 3 || OPG_TT_%[OPG_RX] > 5
  OPG_ERR 'a key expected'
  %define OPG_SV 'none'
 %else
  %xdefine OPG_SV OPG_TV_%[OPG_RX]
 %endif
%endmacro

%macro OPG_XWORD 0                      ; a name where an operand goes
 %deftok OPG_W OPG_V
 %assign OPG_XO 0
 %ifidn OPG_W, L
  %if OPG_XL != 1
   OPG_ERR 'L outside a layer loop'
  %endif
  OPG_EB 6
  OPG_VPUSH 0
 %elifidn OPG_W, V
  %if !OPG_XL
   OPG_ERR 'V outside a layer loop'
  %endif
  OPG_EB 0x29
  OPG_VPUSH 0
 %elifidn OPG_W, B
  OPG_EB 10
  OPG_VPUSH 0
 %elifidn OPG_W, WTS
  OPG_EB 11
  OPG_VPUSH 0
 %elifidn OPG_W, MAXSEQ
  OPG_EB 12
  OPG_VPUSH 0
 %elifidn OPG_W, EXACT
  OPG_EB 13
  OPG_VPUSH 0
 %elifidn OPG_W, CHUNK
  OPG_EB 14
  OPG_VPUSH 0
 %elifidn OPG_W, DRAFT
  OPG_EB 0x27
  OPG_VPUSH 0
 %elifidn OPG_W, STEER
  %if !OPG_XL
   OPG_ERR 'STEER outside a layer loop'
  %endif
  OPG_EB 0x2b
  OPG_VPUSH 0
 %elifidn OPG_W, meta
  OPG_XMETA 0
 %elifidn OPG_W, metaf
  OPG_XMETA 1
 %elifidn OPG_W, count
  OPG_XMETA 0, 15
 %elifidn OPG_W, ends
  OPG_XENDS
 %elifidn OPG_W, metamax
  OPG_XMETA 0, 0x24
 %elifidn OPG_W, metasum
  OPG_XMETA 0, 0x25
 %elifidn OPG_W, meta_or
  OPG_XFUN 1
 %elifidn OPG_W, metaf_or
  OPG_XFUN 2
 %elifidn OPG_W, serves
  OPG_XSERVES
 %elifidn OPG_W, has
  OPG_XTENS 9
 %elifidn OPG_W, rows
  OPG_XTENS 7
 %elifidn OPG_W, cols
  OPG_XTENS 8
 %elifidn OPG_W, typeof
  OPG_XTENS 0x2A
 %elifidn OPG_W, f32
  OPG_XFUN 3
 %elifidn OPG_W, u32
  OPG_XFUN 4
 %elifidn OPG_W, sqrt
  OPG_XFUN 5
 %elifidn OPG_W, min
  OPG_XFUN 6
 %elifidn OPG_W, max
  OPG_XFUN 7
 %elifidn OPG_W, fdiv64
  OPG_XFUN 8
 %elifidn OPG_W, ring
  OPG_XFUN 9
 %elifdef OPG_N%[OPG_P]_sc_%[OPG_W]
  OPG_EB 5
  OPG_EI OPG_N%[OPG_P]_sc_%[OPG_W]
  OPG_VPUSH OPG_N%[OPG_P]_sf_%[OPG_W]
 %else
  OPG_ERR 'unknown name'
  OPG_VPUSH 0
 %endif
%endmacro

%macro OPG_XMETA 1-2 3                  ; meta(@key) (%1: metaf); count, metamax, metasum(key) (%2: the byte code)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_XKEY OPG_X + 2
 OPG_NEEDP OPG_X + 3, ')', 'expected )'
 %assign OPG_X OPG_X + 3
 OPG_INTERN
 OPG_EB %2
 OPG_EI OPG_SID
 OPG_VPUSH %1
%endmacro

%macro OPG_XENDS 0                      ; ends(key, key)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_NEEDP OPG_X + 3, ',', 'expected ,'
 OPG_NEEDP OPG_X + 5, ')', 'expected )'
 OPG_EB 0x26
 OPG_XKEY OPG_X + 2
 OPG_INTERN
 OPG_EI OPG_SID
 OPG_XKEY OPG_X + 4
 OPG_INTERN
 OPG_EI OPG_SID
 %assign OPG_X OPG_X + 5
 OPG_VPUSH 0
%endmacro

; types that Metal's pack has kernels for beside those of sm86's: 'types q4_k metal_too(q5_k)'
%ifdef METAL
 %define metal_too(x) x
%else
 %define metal_too(x)
%endif

%define OPG_ID_norm_mix 39              ; (the ops that serves(op) can ask for)
%define OPG_ID_lane 40                  ; (... a row that no call takes: this file's branches ran side by side on such a card)
%macro OPG_XSERVES 0                    ; serves(op)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_NEEDP OPG_X + 3, ')', 'expected )'
 %assign OPG_I_ OPG_X + 2
 %if OPG_TT_%[OPG_I_] == 3
  %deftok OPG_SW OPG_TV_%[OPG_I_]
 %else
  %define OPG_SW none
 %endif
 OPG_EB 0x28
 %ifdef OPG_ID_%[OPG_SW]
  OPG_EI OPG_ID_%[OPG_SW]
 %else
  OPG_ERR 'an op expected'
 %endif
 %assign OPG_X OPG_X + 3
 OPG_VPUSH 0
%endmacro

%macro OPG_XTENS 1                      ; has / rows / cols (tensor)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 OPG_TREFP OPG_X + 2
 OPG_NEEDP OPG_TRNX, ')', 'expected )'
 %assign OPG_X OPG_TRNX
 OPG_EB %1
 OPG_EI OPG_TRID
 OPG_VPUSH 0
%endmacro

%macro OPG_XFUN 1                       ; a function's frame: 1 meta_or 2 metaf_or (aux: the key's token) 3 f32 4 u32 5 sqrt 6 min 7 max 8 fdiv64 9 ring (aux: arguments)
 OPG_NEEDP OPG_X + 1, '(', 'expected ('
 %if %1 <= 2
  OPG_XKEY OPG_X + 2
  OPG_NEEDP OPG_X + 3, ',', 'expected ,'
  OPG_OPUSH 4, %1, OPG_X + 2
  %assign OPG_X OPG_X + 3
 %else
  OPG_OPUSH 4, %1, 1
  %assign OPG_X OPG_X + 1
 %endif
 %assign OPG_XO 1
%endmacro

%macro OPG_XENDF 0                      ; ')' of the function frame on top
 %assign OPG_FID_ OPG_OV_%[OPG_OSN]
 %assign OPG_FAX OPG_OA_%[OPG_OSN]
 %assign OPG_OSN OPG_OSN - 1
 %if OPG_FID_ <= 2
  OPG_VPOP
  %xdefine OPG_SV OPG_TV_%[OPG_FAX]
  OPG_INTERN
  OPG_EB 4
  OPG_EI OPG_SID
  OPG_VPUSH OPG_FID_ == 2
 %elif OPG_FID_ == 3
  OPG_VPOP
  %if !OPG_VT
   OPG_EB 0x34
  %endif
  OPG_VPUSH 1
 %elif OPG_FID_ == 4
  OPG_VPOP
  %if OPG_VT
   OPG_EB 0x35
  %endif
  OPG_VPUSH 0
 %elif OPG_FID_ == 5
  OPG_VPOP
  %if !OPG_VT
   OPG_EB 0x34
  %endif
  OPG_EB 0x36
  OPG_VPUSH 1
 %elif OPG_FID_ == 8
  %if OPG_FAX != 3
   OPG_ERR 'fdiv64 takes three arguments'
  %endif
  OPG_VPOP
  %assign OPG_SB OPG_VT
  OPG_VPOP
  %assign OPG_SA OPG_VT
  OPG_VPOP
  %if !OPG_VT || !OPG_SA || !OPG_SB
   OPG_ERR 'fdiv64 on f32 values'
  %endif
  OPG_EB 0x39
  OPG_VPUSH 1
 %elif OPG_FID_ == 9
  OPG_VPOP
  %if OPG_VT || OPG_FAX != 1
   OPG_ERR 'ring takes one integer'
  %endif
  OPG_EB 0x23
  OPG_VPUSH 0
 %else
  %if OPG_FAX != 2
   OPG_ERR 'min / max take two arguments'
  %endif
  OPG_VPOP
  %assign OPG_SB OPG_VT
  OPG_VPOP
  %if OPG_VT || OPG_SB
   OPG_ERR 'min / max on floats'
  %endif
  %if OPG_FID_ == 6
   OPG_EB 0x1f
  %else
   OPG_EB 0x20
  %endif
  OPG_VPUSH 0
 %endif
%endmacro

%macro OPG_XOPND 0                      ; token OPG_X where an operand goes
 %if OPG_Y == 1
  OPG_EB 1
  OPG_EI OPG_V
  OPG_VPUSH 0
  %assign OPG_XO 0
 %elif OPG_Y == 2
  OPG_EB 2
  OPG_EI OPG_V
  OPG_VPUSH 1
  %assign OPG_XO 0
 %elif OPG_Y == 3
  OPG_XWORD
 %elif OPG_Y == 6
  %if OPG_V == '('
   OPG_OPUSH 3, 0, 0
  %elif OPG_V == '!'
   OPG_OPUSH 2, 0, 0
  %elif OPG_V == '-'
   OPG_ERR 'no unary minus: write (0 - x)'
  %else
   OPG_ERR 'an operand expected'
  %endif
 %else
  OPG_ERR 'an operand expected'
 %endif
%endmacro

%macro OPG_XOPER 0                      ; token OPG_X where an operator goes
 %assign OPG_XO 1
 %if OPG_Y != 6
  OPG_ERR 'trailing tokens'
 %else
  %assign OPG_INOP OPG_V
  OPG_PREC OPG_INOP
  %if OPG_PR
   OPG_XRED OPG_PR, 0
   OPG_OPUSH 1, OPG_INOP, 0
  %elif OPG_INOP == '?'
   OPG_XRED 1, 0
   OPG_OPUSH 5, 0, 0
  %elif OPG_INOP == ':'
   OPG_XRED 1, 1
   %if OPG_OSN == 0
    OPG_ERR ': without ?'
   %elif OPG_OK_%[OPG_OSN] != 5
    OPG_ERR ': without ?'
   %else
    %assign OPG_OK_%[OPG_OSN] 6
   %endif
  %elif OPG_INOP == ','
   OPG_XRED 1, 1
   %assign OPG_R 0
   %if OPG_OSN
    %if OPG_OK_%[OPG_OSN] == 4 && OPG_OV_%[OPG_OSN] >= 6 && OPG_OA_%[OPG_OSN] == 1
     %assign OPG_OA_%[OPG_OSN] 2
     %assign OPG_R 1
    %elif OPG_OK_%[OPG_OSN] == 4 && OPG_OV_%[OPG_OSN] == 8 && OPG_OA_%[OPG_OSN] == 2
     %assign OPG_OA_%[OPG_OSN] 3
     %assign OPG_R 1
    %endif
   %endif
   %if !OPG_R
    OPG_ERR 'unexpected ,'
   %endif
  %elif OPG_INOP == ')'
   OPG_XRED 1, 1
   %assign OPG_XO 0
   %if OPG_OSN == 0
    OPG_ERR 'unbalanced )'
   %elif OPG_OK_%[OPG_OSN] == 3
    %assign OPG_OSN OPG_OSN - 1
   %elif OPG_OK_%[OPG_OSN] == 4
    OPG_XENDF
   %else
    OPG_ERR 'expected :'
   %endif
  %else
   OPG_ERR 'trailing tokens'
  %endif
 %endif
%endmacro

; OPG_EXPR first, end, layer: tokens [first, end) -> a new expression
; OPG_EID (OPG_EF: it is f32); layer: L allowed
%macro OPG_EXPR 3
 %assign OPG_X %1
 %assign OPG_XE %2
 %assign OPG_XL %3
 %assign OPG_XSAVE OPG_END_
 %assign OPG_END_ OPG_XE
 %assign OPG_CBN 0
 %assign OPG_VSN 0
 %assign OPG_OSN 0
 %assign OPG_XO 1
 %if OPG_X >= OPG_XE
  OPG_ERR 'an expression expected'
 %endif
 %rep OPG_XE - OPG_X                    ; (each pass takes a token or more)
  %if OPG_X < OPG_XE
  %assign OPG_Y OPG_TT_%[OPG_X]
  %xdefine OPG_V OPG_TV_%[OPG_X]
  %if OPG_XO
   OPG_XOPND
  %else
   OPG_XOPER
  %endif
  %assign OPG_X OPG_X + 1
  %endif
 %endrep
 %if OPG_XO
  OPG_ERR 'unexpected end of expression'
 %endif
 OPG_XRED 1, 1
 %if OPG_OSN
  OPG_ERR 'unbalanced expression'
 %endif
 %if OPG_VSN != 1
  OPG_ERR 'bad expression'
  %assign OPG_VS_1 0
 %endif
 %assign OPG_EF OPG_VS_1
 OPG_EB 0
 %xdefine OPG_EX_%[OPG_EXC] OPG_CB
 %assign OPG_EXL_%[OPG_EXC] OPG_CBN
 %assign OPG_EID OPG_EXC
 %assign OPG_EXC OPG_EXC + 1
 %assign OPG_END_ OPG_XSAVE
%endmacro

; ---- statements

%macro OPG_KVP 1                        ; tokens from %1 on as key=value pairs: OPG_KVN, OPG_KVK_i (key), OPG_KVA_i / OPG_KVB_i (the value's tokens)
 %assign OPG_KVN 0
 %assign OPG_Q %1
 %rep OPG_TN                            ; (each pass takes two tokens or more)
  %if OPG_Q <= OPG_TN
  OPG_WORD OPG_Q
  OPG_NEEDP OPG_Q + 1, '=', 'expected key=value'
  %assign OPG_KVN OPG_KVN + 1
  %xdefine OPG_KVK_%[OPG_KVN] OPG_TV_%[OPG_Q]
  %assign OPG_Q OPG_Q + 2
  %assign OPG_KVA_%[OPG_KVN] OPG_Q
  %assign OPG_DEP 0
  %rep OPG_TN
   %assign OPG_R 0
   %if OPG_Q > OPG_TN
    %assign OPG_R 1
   %elif OPG_TT_%[OPG_Q] == 6
    %if OPG_TV_%[OPG_Q] == '('
     %assign OPG_DEP OPG_DEP + 1
    %elif OPG_TV_%[OPG_Q] == ')'
     %assign OPG_DEP OPG_DEP - 1
    %endif
   %elif OPG_TT_%[OPG_Q] == 3 && OPG_DEP == 0
    OPG_ISP OPG_Q + 1, '='              ; the next key
   %endif
   %if OPG_R
    %exitrep
   %else
    %assign OPG_Q OPG_Q + 1
   %endif
  %endrep
  %assign OPG_KVB_%[OPG_KVN] OPG_Q
  %if OPG_Q == OPG_KVA_%[OPG_KVN]
   OPG_ERR 'a value expected'
  %endif
  %endif
 %endrep
%endmacro

%macro OPG_KVEXPR 2                     ; compile the value of key %1 (layer: %2) -> OPG_EID
 %assign OPG_KVI 0
 %assign OPG_K 1
 %rep OPG_KVN
  %deftok OPG_RW OPG_KVK_%[OPG_K]
  %ifidn OPG_RW, %1
   %assign OPG_KVI OPG_K
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
 %if OPG_KVI
  OPG_EXPR OPG_KVA_%[OPG_KVI], OPG_KVB_%[OPG_KVI], %2
 %else
  OPG_ERR 'a key is missing'
  %assign OPG_EID 0
 %endif
%endmacro

%macro OPG_OUTSIDE 0
 %if !OPG_INFAM
  OPG_ERR 'outside family ... endfamily'
 %elif OPG_CG
  OPG_ERR 'not an op'
 %endif
%endmacro

%macro OPG_INSIDE 0                     ; OPG_R = in a graph (else an error)
 %assign OPG_R OPG_INFAM && OPG_CG
 %if !OPG_R
  OPG_ERR 'outside a graph'
 %endif
%endmacro

%macro OPG_LAST 1                       ; nothing after token %1
 %if (%1) <= OPG_TN
  OPG_ERR 'trailing tokens'
 %endif
%endmacro

%macro OPG_FAMILY 0
 %assign OPG_P OPG_P + 1
 %assign OPG_INFAM 1
 %assign OPG_SN 0
 %assign OPG_EXC 0
 %assign OPG_SCN 0
 %assign OPG_TEC 0
 %assign OPG_TRC 0
 %assign OPG_ACC 0
 %assign OPG_STC 0
 %assign OPG_ROC 0
 %assign OPG_RXN 0
 %assign OPG_TXN 0
 %assign OPG_REQ -1
 %assign OPG_CHK -1
 %assign OPG_SHN 0
 %assign OPG_CTXL -1
 %assign OPG_VISN -1
 %assign OPG_VISL -1
 %assign OPG_TSN 0
 %assign OPG_ARC 0
 %assign OPG_TOKZ 0
 %assign OPG_LAY 0
 %assign OPG_FLAGS 0
 %assign OPG_SHORT -1
 %assign OPG_SCRATCH 0xffffffff
 %assign OPG_CTX 0
 %assign OPG_CG 0
 %assign OPG_BSN 0
 %assign OPG_GD1 0
 %assign OPG_GD2 0
 %assign OPG_GN1 0
 %assign OPG_GN2 0
 %assign OPG_GL1 0
 %assign OPG_GL2 0
 OPG_WORD 1
 %xdefine OPG_FAMN OPG_TV_1
 %assign OPG_FAMID 0
 %if OPG_TT_2 == 1
  %assign OPG_FAMID OPG_TV_2
 %else
  OPG_ERR 'family NAME ID'
 %endif
 OPG_LAST 3
%endmacro

%macro OPG_ARCH 0
 OPG_OUTSIDE
 %assign OPG_K 1
 %rep OPG_TN
  %if OPG_TT_%[OPG_K] == 3 || OPG_TT_%[OPG_K] == 5
   %xdefine OPG_AR_%[OPG_ARC] OPG_TV_%[OPG_K]
   %assign OPG_ARC OPG_ARC + 1
  %else
   OPG_ERR 'arch NAME...'
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

%macro OPG_CHOICE 3                     ; OPG_R = 1 + the index of token 1 among the words %1 %2, else an error %3
 %assign OPG_R 0
 OPG_ISKW 1, %1
 %if OPG_R
  %assign OPG_R 1
 %else
  OPG_ISKW 1, %2
  %if OPG_R
   %assign OPG_R 2
  %else
   OPG_ERR %3
  %endif
 %endif
 OPG_LAST 2
%endmacro

%macro OPG_SCALAR 1                     ; u32 / f32 (%1: f32)
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_SCW OPG_W
 OPG_NEEDP 2, '=', 'expected ='
 OPG_EXPR 3, OPG_TN + 1, 0
 %if OPG_EF != %1
  OPG_ERR 'the expression is of the other type (u32 / f32)'
 %endif
 %assign OPG_N%[OPG_P]_sc_%[OPG_SCW] OPG_SCN
 %assign OPG_N%[OPG_P]_sf_%[OPG_SCW] %1
 %assign OPG_SCE_%[OPG_SCN] OPG_EID
 %assign OPG_SCF_%[OPG_SCN] %1
 %assign OPG_SCN OPG_SCN + 1
%endmacro

%macro OPG_TENSOR 1                     ; tensor / ltensor (%1: per layer)
 OPG_OUTSIDE
 OPG_WORD 1
 %assign OPG_N%[OPG_P]_tn_%[OPG_W] OPG_TEC
 %if OPG_TT_2 != 5
  OPG_ERR 'expected "gguf name"'
  %define OPG_SV 'none'
 %else
  %xdefine OPG_SV OPG_TV_2
 %endif
 OPG_INTERN
 OPG_SHAPE %1
 %assign OPG_TEN_%[OPG_TEC] OPG_SID
 %assign OPG_TEL_%[OPG_TEC] %1
 %assign OPG_TEO_%[OPG_TEC] 0
 %assign OPG_TEM_%[OPG_TEC] 0
 %assign OPG_TET_%[OPG_TEC] 0
 %assign OPG_TST 0
 %assign OPG_K 3
 OPG_ISKW OPG_K, optional
 %if OPG_R
  %assign OPG_TEO_%[OPG_TEC] 1
  %assign OPG_K OPG_K + 1
 %endif
 OPG_ISKW OPG_K, types
 %if OPG_R
  %assign OPG_K OPG_K + 1
  %if OPG_K > OPG_TN
   OPG_ERR 'types T...'
  %endif
  %rep OPG_TN
   %if OPG_K <= OPG_TN
    OPG_ISKW OPG_K, perm
    %if OPG_R
     %exitrep
    %endif
    OPG_WORD OPG_K
    OPG_ISKW OPG_K, test
    %if OPG_R
     %assign OPG_TST 1
     %assign OPG_TSN 1
    %elifdef OPG_GT_%[OPG_W]
     %assign OPG_TEM_%[OPG_TEC] OPG_TEM_%[OPG_TEC] | (1 << OPG_GT_%[OPG_W])
     %assign OPG_TET_%[OPG_TEC] OPG_TET_%[OPG_TEC] | (OPG_TST << OPG_GT_%[OPG_W])
    %else
     OPG_ERR 'unknown type'
    %endif
    %assign OPG_K OPG_K + 1
   %endif
  %endrep
 %endif
%ifdef METAL                            ; (Metal's kernels take every type of these wherever they take one like it: metal.inc, WT_*)
 %if OPG_TEM_%[OPG_TEC] & (1 << OPG_GT_q4_k)
  %assign OPG_TEM_%[OPG_TEC] OPG_TEM_%[OPG_TEC] | (1 << OPG_GT_q5_k) | (1 << OPG_GT_q6_k) | (1 << OPG_GT_q8_0)
 %endif
 %if OPG_TEM_%[OPG_TEC] & ((1 << OPG_GT_q4_k) | (1 << OPG_GT_q5_0))
  %assign OPG_TEM_%[OPG_TEC] OPG_TEM_%[OPG_TEC] | (1 << OPG_GT_q4_0) | (1 << OPG_GT_q5_0) | (1 << OPG_GT_q5_1) | (1 << OPG_GT_q3_k)
  %assign OPG_TEM_%[OPG_TEC] OPG_TEM_%[OPG_TEC] | (1 << OPG_GT_iq4_nl) | (1 << OPG_GT_iq3_s) | (1 << OPG_GT_iq4_xs) | (1 << OPG_GT_f16) | (1 << OPG_GT_bf16) | (1 << OPG_GT_q4_1) | (1 << OPG_GT_q2_k)
 %endif
%endif
 ; perm pairs hd=E | perm partial hd=E rot=E rows=E: the rows' order on the
  ; device (OPG_TXK_i 1 / 2, its expressions; prog.asm plan_perm). perm experts
  ; (3): a stack of experts, for which a pack may have layouts of its own
  ; (WT_EXPERTS; prog.asm place). perm pad to=E: rows of zeros up to a multiple
  ; of E (4; plan_pad). perm floats (5): a BF16 matrix's rows as f32
 %assign OPG_TXK_%[OPG_TEC] 0
 %assign OPG_TXA_%[OPG_TEC] 0xffffffff
 %assign OPG_TXB_%[OPG_TEC] 0xffffffff
 %assign OPG_TXC_%[OPG_TEC] 0xffffffff
 OPG_ISKW OPG_K, perm
 %if OPG_R
  OPG_ISKW OPG_K + 1, pairs
  %if OPG_R
   %assign OPG_TXK_%[OPG_TEC] 1
  %else
   OPG_ISKW OPG_K + 1, partial
   %if OPG_R
    %assign OPG_TXK_%[OPG_TEC] 2
   %else
    OPG_ISKW OPG_K + 1, experts
    %if OPG_R
     %assign OPG_TXK_%[OPG_TEC] 3
    %else
     OPG_ISKW OPG_K + 1, pad
     %if OPG_R
      %assign OPG_TXK_%[OPG_TEC] 4
     %else
      OPG_ISKW OPG_K + 1, floats
      %if OPG_R
       %assign OPG_TXK_%[OPG_TEC] 5
      %else
       OPG_ERR 'perm pairs|partial|pad key=E...|experts|floats'
      %endif
     %endif
    %endif
   %endif
  %endif
  %if OPG_TXK_%[OPG_TEC] != 3 && OPG_TXK_%[OPG_TEC] != 5
   OPG_KVP OPG_K + 2
   %if OPG_TXK_%[OPG_TEC] == 4
    OPG_KVEXPR to, 0
   %else
    OPG_KVEXPR hd, 0
   %endif
   %assign OPG_TXA_%[OPG_TEC] OPG_EID
  %endif
  %if OPG_TXK_%[OPG_TEC] == 2
   OPG_KVEXPR rot, 0
   %assign OPG_TXB_%[OPG_TEC] OPG_EID
   OPG_KVEXPR rows, 0
   %assign OPG_TXC_%[OPG_TEC] OPG_EID
  %endif
  %assign OPG_TXN OPG_TXN + 1
  %if OPG_TXK_%[OPG_TEC] == 3 || OPG_TXK_%[OPG_TEC] == 5
   %assign OPG_K OPG_K + 2
  %else
   %assign OPG_K OPG_TN + 1
  %endif
 %endif
 OPG_LAST OPG_K
 %assign OPG_TEC OPG_TEC + 1
%endmacro

%macro OPG_SHAPE 1                      ; a tensor's shape k=E [m=E], the end of its statement, which it takes
 %assign OPG_SHSID OPG_SID              ; off: OPG_SHK_i, OPG_SHM_i, its expressions (none: -1). %1: L allowed
 %assign OPG_SHK_%[OPG_TEC] 0xffffffff
 %assign OPG_SHM_%[OPG_TEC] 0xffffffff
 %assign OPG_SHX 0
 %assign OPG_Q 3
 %rep OPG_TN
  OPG_ISKW OPG_Q, shape
  %if OPG_R
   %assign OPG_SHX OPG_Q
   %exitrep
  %endif
  %assign OPG_Q OPG_Q + 1
 %endrep
 %if OPG_SHX
  OPG_KVP OPG_SHX + 1
  OPG_KVEXPR k, %1
  %assign OPG_SHK_%[OPG_TEC] OPG_EID
  OPG_KVHAS m
  %if OPG_KVI
   OPG_KVEXPR m, %1
   %assign OPG_SHM_%[OPG_TEC] OPG_EID
  %endif
  %assign OPG_SHN OPG_SHN + 1
  %assign OPG_TN OPG_SHX - 1
  %assign OPG_END_ OPG_SHX
 %endif
 %assign OPG_SID OPG_SHSID
%endmacro

%macro OPG_KVHAS 1                      ; OPG_KVI = the index of key %1 among OPG_KVK_i (0: absent)
 %assign OPG_KVI 0
 %assign OPG_K 1
 %rep OPG_KVN
  %deftok OPG_RW OPG_KVK_%[OPG_K]
  %ifidn OPG_RW, %1
   %assign OPG_KVI OPG_K
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

%macro OPG_ACT 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_ACW OPG_W
 %assign OPG_ACR_%[OPG_ACC] 0
 %assign OPG_K OPG_TN + 1
 %if OPG_TN >= 3
  OPG_ISKW OPG_TN, rows
  %if OPG_R
   %assign OPG_ACR_%[OPG_ACC] 1
   %assign OPG_K OPG_TN
  %endif
 %endif
 OPG_EXPR 2, OPG_K, 0
 %assign OPG_N%[OPG_P]_ac_%[OPG_ACW] OPG_ACC
 %assign OPG_ACE_%[OPG_ACC] OPG_EID
 %assign OPG_ACB_%[OPG_ACC] 0xffffffff
 %assign OPG_ACC OPG_ACC + 1
%endmacro

%macro OPG_ACTID 1                      ; the activation named by token %1 -> OPG_ACID
 OPG_WORD %1
 %ifdef OPG_N%[OPG_P]_ac_%[OPG_W]
  %assign OPG_ACID OPG_N%[OPG_P]_ac_%[OPG_W]
 %else
  OPG_ERR 'unknown activation'
  %assign OPG_ACID 0
 %endif
%endmacro

%macro OPG_VIEW 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_ACW OPG_W
 OPG_NEEDP 2, '=', 'expected ='
 OPG_ACTID 3
 OPG_NEEDP 4, '+', 'expected +'
 OPG_EXPR 5, OPG_TN + 1, 0
 %assign OPG_N%[OPG_P]_ac_%[OPG_ACW] OPG_ACC
 %assign OPG_ACE_%[OPG_ACC] OPG_EID
 %assign OPG_ACR_%[OPG_ACC] 2
 %assign OPG_ACB_%[OPG_ACC] OPG_ACID
 %assign OPG_ACC OPG_ACC + 1
%endmacro

%macro OPG_STATE 0
 OPG_OUTSIDE
 OPG_WORD 1
 %xdefine OPG_STW_ OPG_W
 %assign OPG_STZ_%[OPG_STC] 0
 %assign OPG_K OPG_TN + 1               ; the end of the size (or when) expression
 %if OPG_TN >= 3
  OPG_ISKW OPG_TN, zero
  %if OPG_R
   %assign OPG_STZ_%[OPG_STC] 1
   %assign OPG_K OPG_TN
  %endif
 %endif
 %assign OPG_WH 0
 %assign OPG_Q 3
 %rep OPG_TN
  %if OPG_Q < OPG_K && !OPG_WH
   OPG_ISKW OPG_Q, when
   %if OPG_R
    %assign OPG_WH OPG_Q
   %endif
   %assign OPG_Q OPG_Q + 1
  %endif
 %endrep
 %if OPG_WH
  OPG_EXPR OPG_WH + 1, OPG_K, 1
  %assign OPG_STW_%[OPG_STC] OPG_EID
  OPG_EXPR 2, OPG_WH, 1
 %else
  %assign OPG_STW_%[OPG_STC] 0xffffffff
  OPG_EXPR 2, OPG_K, 1
 %endif
 %assign OPG_N%[OPG_P]_st_%[OPG_STW_] OPG_STC
 %assign OPG_STE_%[OPG_STC] OPG_EID
 %assign OPG_STC OPG_STC + 1
%endmacro

%macro OPG_ROPE 0
 OPG_OUTSIDE
 OPG_WORD 1
 %assign OPG_N%[OPG_P]_ro_%[OPG_W] OPG_ROC
 %assign OPG_ROK_%[OPG_ROC] 0
 OPG_ISKW 2, static
 %if OPG_R
  %assign OPG_ROK_%[OPG_ROC] 1
 %endif
 OPG_ISKW 2, angles
 %if OPG_R
  %assign OPG_ROK_%[OPG_ROC] 2
 %endif
 OPG_ISKW 2, logscale
 %if OPG_R
  %assign OPG_ROK_%[OPG_ROC] 3
 %endif
 %if OPG_ROK_%[OPG_ROC] == 0
  OPG_ERR 'rope NAME static|angles|logscale'
 %endif
 OPG_KVP 3
 OPG_KVEXPR theta, 0
 %assign OPG_ROT_%[OPG_ROC] OPG_EID
 OPG_KVEXPR dims, 0
 %assign OPG_ROD_%[OPG_ROC] OPG_EID
 ; optional: rot=E (rotary dims: cos 1, sin 0 past rot / 2; 0: a layer without RoPE), freqs=T (the
 ; inverse frequencies divided by T's f32 values), factor=E (cos and sin
 ; times E): OPG_ROX / OPG_ROF / OPG_ROA, -1 when not given
 %assign OPG_ROX_%[OPG_ROC] 0xffffffff
 %assign OPG_ROF_%[OPG_ROC] 0xffffffff
 %assign OPG_ROA_%[OPG_ROC] 0xffffffff
 OPG_KVHAS rot
 %if OPG_KVI
  OPG_KVEXPR rot, 0
  %assign OPG_ROX_%[OPG_ROC] OPG_EID
  %assign OPG_RXN OPG_RXN + 1
 %endif
 OPG_KVHAS freqs
 %if OPG_KVI
  %assign OPG_XSAVE2 OPG_END_
  %assign OPG_END_ OPG_KVB_%[OPG_KVI]
  OPG_TREFP OPG_KVA_%[OPG_KVI]
  %assign OPG_END_ OPG_XSAVE2
  %if OPG_TRNX < OPG_KVB_%[OPG_KVI]
   OPG_ERR 'trailing tokens in a value'
  %endif
  %assign OPG_ROF_%[OPG_ROC] OPG_TRID
  %assign OPG_RXN OPG_RXN + 1
 %endif
 OPG_KVHAS factor
 %if OPG_KVI
  OPG_KVEXPR factor, 0
  %if OPG_EF != 1
   OPG_ERR 'factor is f32'
  %endif
  %assign OPG_ROA_%[OPG_ROC] OPG_EID
  %assign OPG_RXN OPG_RXN + 1
 %endif
 %assign OPG_ROC OPG_ROC + 1
%endmacro

%macro OPG_CONTEXT 0
 OPG_OUTSIDE
 OPG_KVP 1
 OPG_KVEXPR cap, 0
 %assign OPG_CTX0 OPG_EID
 OPG_KVEXPR per_pos, 0
 %assign OPG_CTX1 OPG_EID
 OPG_KVEXPR reserve, 0
 %assign OPG_CTX2 OPG_EID
 OPG_KVHAS cache
 %if OPG_KVI
  OPG_KVEXPR cache, 1
  %assign OPG_CTXL OPG_EID
 %endif
 %assign OPG_CTX 1
%endmacro

%macro OPG_VISITS 0
 OPG_OUTSIDE
 %if OPG_VISN >= 0
  OPG_ERR 'a second visits'
 %endif
 OPG_KVP 1
 OPG_KVEXPR count, 0
 %assign OPG_VISN OPG_EID
 OPG_KVEXPR layer, 2
 %assign OPG_VISL OPG_EID
%endmacro

; ---- graphs: chunks OPG_G<g>_<n> (byte lists) of graph g (1 forward,
; 2 head), OPG_GL<g> bytes; a block's header chunk is filled at its end

%macro OPG_CHUNK 0                      ; OPG_CB as the current graph's next chunk
 %xdefine OPG_G%[OPG_CG]_%[OPG_GN%[OPG_CG]] OPG_CB
 %assign OPG_GN%[OPG_CG] OPG_GN%[OPG_CG] + 1
 %assign OPG_GL%[OPG_CG] OPG_GL%[OPG_CG] + OPG_CBN
%endmacro

%macro OPG_BLOCK 3                      ; open a block: kind (1 for, 2 if), expression, header bytes
 %assign OPG_BSN OPG_BSN + 1
 %assign OPG_BK_%[OPG_BSN] %1
 %assign OPG_BE_%[OPG_BSN] %2
 %assign OPG_BH_%[OPG_BSN] OPG_GN%[OPG_CG]
 %assign OPG_GN%[OPG_CG] OPG_GN%[OPG_CG] + 1
 %assign OPG_GL%[OPG_CG] OPG_GL%[OPG_CG] + %3
 %assign OPG_BB_%[OPG_BSN] OPG_GL%[OPG_CG]
 %assign OPG_BT_%[OPG_BSN] 0
%endmacro

%macro OPG_GRAPH 0
 OPG_OUTSIDE
 OPG_CHOICE forward, head, 'graph forward|head'
 %if OPG_GD%[OPG_R]
  OPG_ERR 'a second graph of that name'
 %endif
 %assign OPG_CG OPG_R
 %assign OPG_BSN 0
%endmacro

%macro OPG_FOR 0
 OPG_INSIDE
 %if OPG_R
 OPG_ISKW 1, L
 %assign OPG_K OPG_R
 OPG_ISKW 2, in
 %if !OPG_K || !OPG_R
  OPG_ERR 'for L in E'
 %endif
 OPG_EXPR 3, OPG_TN + 1, 0
 OPG_BLOCK 1, OPG_EID, 12
 %endif
%endmacro

%macro OPG_IF 0
 OPG_INSIDE
 %if OPG_R
  OPG_EXPR 1, OPG_TN + 1, 1
  OPG_BLOCK 2, OPG_EID, 16
 %endif
%endmacro

%macro OPG_ELSE 0
 OPG_INSIDE
 %if !OPG_R
 %elif OPG_BSN == 0
  OPG_ERR 'else without if'
 %elif OPG_BK_%[OPG_BSN] != 2
  OPG_ERR 'else without if'
 %else
  %assign OPG_BK_%[OPG_BSN] 3
  %assign OPG_BT_%[OPG_BSN] OPG_GL%[OPG_CG] - OPG_BB_%[OPG_BSN]
  %assign OPG_BB_%[OPG_BSN] OPG_GL%[OPG_CG]
 %endif
%endmacro

%macro OPG_END 0
 %if !OPG_INFAM || !OPG_CG
  OPG_ERR 'end outside a graph'
 %elif OPG_BSN == 0
  %assign OPG_GD%[OPG_CG] 1
  %assign OPG_CG 0
 %else
  %assign OPG_CBN 0
  %assign OPG_BLEN OPG_GL%[OPG_CG] - OPG_BB_%[OPG_BSN]
  %if OPG_BK_%[OPG_BSN] == 1
   OPG_EI 2
   OPG_EI OPG_BE_%[OPG_BSN]
   OPG_EI OPG_BLEN
  %else
   OPG_EI 3
   OPG_EI OPG_BE_%[OPG_BSN]
   %if OPG_BK_%[OPG_BSN] == 2
    OPG_EI OPG_BLEN
    OPG_EI 0
   %else
    OPG_EI OPG_BT_%[OPG_BSN]
    OPG_EI OPG_BLEN
   %endif
  %endif
  %xdefine OPG_G%[OPG_CG]_%[OPG_BH_%[OPG_BSN]] OPG_CB
  %assign OPG_BSN OPG_BSN - 1
 %endif
%endmacro

%macro OPG_OP 2                         ; an op call: its name (the keys), its id
 OPG_INSIDE
 %if OPG_R
  OPG_OP_ %1, %2
 %endif
%endmacro

%macro OPG_OP_ 2
 OPG_KVP 1
 %assign OPG_FN 0
 %assign OPG_KV 1
 %rep OPG_KVN
  %deftok OPG_FK OPG_KVK_%[OPG_KV]
  %ifdef OPG_KO_%1_%[OPG_FK]
   %assign OPG_FOFF OPG_KO_%1_%[OPG_FK]
   %assign OPG_FKIND OPG_KK_%1_%[OPG_FK]
  %elifdef OPG_KO__%[OPG_FK]
   %assign OPG_FOFF OPG_KO__%[OPG_FK]
   %assign OPG_FKIND OPG_KK__%[OPG_FK]
  %else
   OPG_ERR 'the op has no such field'
   %assign OPG_FOFF 0
   %assign OPG_FKIND 1
  %endif
  %assign OPG_FA OPG_KVA_%[OPG_KV]
  %assign OPG_FB OPG_KVB_%[OPG_KV]
  %if OPG_FKIND >= 3 && OPG_FKIND <= 6
   %assign OPG_XSAVE2 OPG_END_
   %assign OPG_END_ OPG_FB
   OPG_TREFP OPG_FA
   %assign OPG_END_ OPG_XSAVE2
   OPG_LAST2 OPG_TRNX
   %assign OPG_FVAL OPG_TRID
  %elif OPG_FKIND == 7
   OPG_ACTID OPG_FA
   OPG_LAST2 OPG_FA + 1
   %assign OPG_FVAL OPG_ACID
  %elif OPG_FKIND == 8
   OPG_WORD OPG_FA
   %ifdef OPG_N%[OPG_P]_st_%[OPG_W]
    %assign OPG_FVAL OPG_N%[OPG_P]_st_%[OPG_W]
   %else
    OPG_ERR 'unknown state'
    %assign OPG_FVAL 0
   %endif
  %elif OPG_FKIND == 9
   OPG_WORD OPG_FA
   OPG_LAST2 OPG_FA + 1
   %ifdef OPG_N%[OPG_P]_ro_%[OPG_W]
    %assign OPG_FVAL OPG_N%[OPG_P]_ro_%[OPG_W]
   %else
    OPG_ERR 'unknown rope table'
    %assign OPG_FVAL 0
   %endif
   %ifidn OPG_FK, sin
    %assign OPG_FVAL OPG_FVAL | 0x80000000
   %endif
  %else
   OPG_EXPR OPG_FA, OPG_FB, 1
   %if OPG_EF != OPG_FKIND - 1
    OPG_ERR 'the value is of the other type (u32 / f32)'
   %endif
   %assign OPG_FVAL OPG_EID
  %endif
  %assign OPG_FN OPG_FN + 1
  %assign OPG_FO_%[OPG_FN] OPG_FOFF
  %assign OPG_FT_%[OPG_FN] OPG_FKIND
  %assign OPG_FV_%[OPG_FN] OPG_FVAL
  %assign OPG_KV OPG_KV + 1
 %endrep
 %assign OPG_CBN 0
 OPG_EB 1
 OPG_EB %2
 OPG_EB OPG_FN
 OPG_EB OPG_FN >> 8
 OPG_OPFIELDS 3
 OPG_OPFIELDS 4
 OPG_OPFIELDS 5
 OPG_OPFIELDS 0
 OPG_CHUNK
%endmacro

%macro OPG_LAST2 1                      ; nothing after token %1 in the value (before OPG_FB)
 %if (%1) < OPG_FB
  OPG_ERR 'trailing tokens in a value'
 %endif
%endmacro

%macro OPG_OPFIELDS 1                   ; the fields of kind %1 (0: every kind but the weights'), in order
 %assign OPG_K 1
 %rep OPG_FN
  %if OPG_FT_%[OPG_K] == %1 || (%1 == 0 && (OPG_FT_%[OPG_K] < 3 || OPG_FT_%[OPG_K] > 5))
   OPG_EB OPG_FO_%[OPG_K]
   OPG_EB OPG_FO_%[OPG_K] >> 8
   OPG_EB OPG_FT_%[OPG_K]
   OPG_EB 0
   OPG_EI OPG_FV_%[OPG_K]
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
%endmacro

; ---- endfamily: the layout, then the bytes

%macro OPG_SEC 2                        ; a section of %2 bytes, 8-aligned -> its offset in OPG_O%1
 %assign OPG_O (OPG_O + 7) & ~7
 %assign OPG_O%1 OPG_O
 %assign OPG_O OPG_O + (%2)
%endmacro

%macro OPG_PADTO 1                      ; zeros up to offset %1
 %if (%1) > OPG_EMT
  times (%1) - OPG_EMT db 0
 %endif
 %assign OPG_EMT %1
%endmacro

%macro OPG_ENDFAMILY 0
 %if !OPG_INFAM
  OPG_ERR 'endfamily without family'
 %elif OPG_CG
  OPG_ERR 'a graph is not closed'
 %elif !OPG_GD1 || !OPG_GD2
  OPG_ERR 'graph forward and graph head are needed'
 %elif !OPG_CTX
  OPG_ERR 'no context statement'
 %endif
 %assign OPG_INFAM 0
 %if OPG_SHORT < 0                      ; the short name: the family's, if not given
  %xdefine OPG_SV OPG_FAMN
  OPG_INTERN
  %assign OPG_SHORT OPG_SID
 %endif
 %assign OPG_K 0                        ; architectures: strings too
 %rep OPG_ARC
  %xdefine OPG_SV OPG_AR_%[OPG_K]
  OPG_INTERN
  %assign OPG_ARS_%[OPG_K] OPG_SID
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_SDN 0                      ; string offsets
 %assign OPG_K 0
 %rep OPG_SN
  %assign OPG_SO_%[OPG_K] OPG_SDN
  %assign OPG_SDN OPG_SDN + OPG_SL_%[OPG_K] + 1
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_XDN 0                      ; expression offsets
 %assign OPG_K 0
 %rep OPG_EXC
  %assign OPG_XO_%[OPG_K] OPG_XDN
  %assign OPG_XDN OPG_XDN + OPG_EXL_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_O 160
 OPG_SEC STAB, 4 * OPG_SN
 OPG_SEC SDAT, OPG_SDN
 OPG_SEC XTAB, 4 * OPG_EXC
 OPG_SEC XDAT, OPG_XDN
 OPG_SEC SC, 8 * OPG_SCN
 OPG_SEC TE, 12 * OPG_TEC
 OPG_SEC TR, 8 * OPG_TRC
 OPG_SEC AC, 12 * OPG_ACC
 OPG_SEC ST, 12 * OPG_STC
 OPG_SEC RO, 12 * OPG_ROC
 OPG_SEC AR, 4 * OPG_ARC
 OPG_SEC TM, 4 * OPG_TEC
 ; the extensions (only when a program has one; the header's dword at 148
 ; is 0 otherwise): a count of offsets, then the RoPE tables' extras (rot,
 ; freqs, factor) and the tensors' row orders (kind, hd, rot, rows); a count
 ; of 3: then the requirement's expression; of 7: that (-1: none), the
 ; tensors' types under test (masks, as TM's; 0: none), the context's cache
 ; expression (-1: none), the check's (-1: none) and the tensors' shapes
 ; (weights per row, rows or -1); of 9: then the visits' count and layer
 %assign OPG_OEXT 0
 %assign OPG_ORX 0
 %assign OPG_OTX 0
 %assign OPG_OTT 0
 %assign OPG_OSH 0
 %if OPG_SHN != OPG_TEC
  OPG_ERR 'a tensor without shape k=E'
 %endif
 %if OPG_RXN || OPG_TXN || OPG_REQ >= 0 || OPG_SHN || OPG_CHK >= 0 || OPG_CTXL >= 0
  %if OPG_SHN || OPG_CHK >= 0 || OPG_CTXL >= 0
   OPG_SEC EXT, 32 + 8 * (OPG_VISN >= 0)
   %if OPG_TSN
    OPG_SEC TT, 4 * OPG_TEC
   %endif
  %else
   OPG_SEC EXT, 12 + 4 * (OPG_REQ >= 0)
  %endif
  %if OPG_RXN
   OPG_SEC RX, 12 * OPG_ROC
  %endif
  %if OPG_TXN
   OPG_SEC TX, 16 * OPG_TEC
  %endif
  %if OPG_SHN
   OPG_SEC SH, 8 * OPG_TEC
  %endif
 %endif
 OPG_SEC GF, OPG_GL1
 OPG_SEC GH, OPG_GL2
 OPG_SEC END, 0

 db 'TIEOPG1', 0
 dd 1, OPG_FAMID, OPG_TOKZ, OPG_LAY
 dd OPG_SN, OPG_OSTAB, OPG_OSDAT, OPG_EXC, OPG_OXTAB, OPG_OXDAT
 dd OPG_SCN, OPG_OSC, OPG_TEC, OPG_OTE, OPG_TRC, OPG_OTR
 dd OPG_ACC, OPG_OAC, OPG_STC, OPG_OST, OPG_ROC, OPG_ORO, OPG_ARC, OPG_OAR
 dd OPG_OGF, OPG_GL1, OPG_OGH, OPG_GL2
 dd OPG_CTX0, OPG_CTX1, OPG_CTX2, OPG_FLAGS, OPG_SHORT, OPG_SCRATCH, OPG_OTM
 dd OPG_OEXT
 %assign OPG_EMT 152

 OPG_PADTO OPG_OSTAB
 %assign OPG_K 0
 %rep OPG_SN
  dd OPG_SO_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * OPG_SN
 OPG_PADTO OPG_OSDAT
 %assign OPG_K 0
 %rep OPG_SN
  db OPG_S_%[OPG_K], 0
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_SDN
 OPG_PADTO OPG_OXTAB
 %assign OPG_K 0
 %rep OPG_EXC
  dd OPG_XO_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * OPG_EXC
 OPG_PADTO OPG_OXDAT
 %assign OPG_K 0
 %rep OPG_EXC
  db OPG_EX_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_XDN
 OPG_PADTO OPG_OSC
 OPG_ROWS OPG_SCN, OPG_SCE, OPG_SCF
 OPG_PADTO OPG_OTE
 OPG_ROWS OPG_TEC, OPG_TEN, OPG_TEL, OPG_TEO
 OPG_PADTO OPG_OTR
 OPG_ROWS OPG_TRC, OPG_TRT, OPG_TRF
 OPG_PADTO OPG_OAC
 OPG_ROWS OPG_ACC, OPG_ACE, OPG_ACR, OPG_ACB
 OPG_PADTO OPG_OST
 OPG_ROWS OPG_STC, OPG_STE, OPG_STW, OPG_STZ
 OPG_PADTO OPG_ORO
 OPG_ROWS OPG_ROC, OPG_ROK, OPG_ROT, OPG_ROD
 OPG_PADTO OPG_OAR
 OPG_ROWS OPG_ARC, OPG_ARS
 OPG_PADTO OPG_OTM
 OPG_ROWS OPG_TEC, OPG_TEM
 %if OPG_OEXT
  OPG_PADTO OPG_OEXT
  %if OPG_SHN || OPG_CHK >= 0 || OPG_CTXL >= 0
   dd 7 + 2 * (OPG_VISN >= 0), OPG_ORX, OPG_OTX, OPG_REQ & 0xffffffff, OPG_OTT, OPG_CTXL & 0xffffffff, OPG_CHK & 0xffffffff, OPG_OSH
   %assign OPG_EMT OPG_EMT + 32
   %if OPG_VISN >= 0
    dd OPG_VISN, OPG_VISL
    %assign OPG_EMT OPG_EMT + 8
   %endif
   %if OPG_TSN
    OPG_PADTO OPG_OTT
    OPG_ROWS OPG_TEC, OPG_TET
   %endif
  %elif OPG_REQ >= 0
   dd 3, OPG_ORX, OPG_OTX, OPG_REQ
   %assign OPG_EMT OPG_EMT + 16
  %else
   dd 2, OPG_ORX, OPG_OTX
   %assign OPG_EMT OPG_EMT + 12
  %endif
  %if OPG_ORX
   OPG_PADTO OPG_ORX
   OPG_ROWS OPG_ROC, OPG_ROX, OPG_ROF, OPG_ROA
  %endif
  %if OPG_OTX
   OPG_PADTO OPG_OTX
   %assign OPG_K 0
   %rep OPG_TEC
    dd OPG_TXK_%[OPG_K], OPG_TXA_%[OPG_K], OPG_TXB_%[OPG_K], OPG_TXC_%[OPG_K]
    %assign OPG_K OPG_K + 1
   %endrep
   %assign OPG_EMT OPG_EMT + 16 * OPG_TEC
  %endif
  %if OPG_OSH
   OPG_PADTO OPG_OSH
   OPG_ROWS OPG_TEC, OPG_SHK, OPG_SHM
  %endif
 %endif
 OPG_PADTO OPG_OGF
 OPG_CODE 1
 OPG_PADTO OPG_OGH
 OPG_CODE 2
 OPG_PADTO OPG_OEND
%endmacro

%macro OPG_ROWS 2-4                     ; count, then the dword arrays of a row
 %assign OPG_K 0
 %rep %1
  %if %0 == 2
   dd %{2}_%[OPG_K]
  %elif %0 == 3
   dd %{2}_%[OPG_K], %{3}_%[OPG_K]
  %else
   dd %{2}_%[OPG_K], %{3}_%[OPG_K], %{4}_%[OPG_K]
  %endif
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + 4 * (%0 - 1) * (%1)
%endmacro

%macro OPG_CODE 1                       ; graph %1's chunks
 %assign OPG_K 0
 %rep OPG_GN%1
  db OPG_G%1_%[OPG_K]
  %assign OPG_K OPG_K + 1
 %endrep
 %assign OPG_EMT OPG_EMT + OPG_GL%1
%endmacro

%macro endfamily 0
 %define OPG_LS 'endfamily'
 OPG_ENDFAMILY
 %undef OPG_INC_STMTS
 %unmacro family 1+
 %unmacro arch 1+
 %unmacro tokenizer 1+
 %unmacro weights 1+
 %unmacro flags 1+
 %unmacro shortname 1+
 %unmacro scratch 1+
 %unmacro context 1+
 %unmacro requires 1+
 %unmacro check 1+
 %unmacro visits 1+
 %unmacro u32 1+
 %unmacro f32 1+
 %unmacro tensor 1+
 %unmacro ltensor 1+
 %unmacro act 1+
 %unmacro view 1+
 %unmacro state 1+
 %unmacro rope 1+
 %unmacro graph 1+
 %unmacro for 1+
 %unmacro if 1+
 %unmacro else 0
 %unmacro end 0
 %unmacro embed 1+
 %unmacro norm 1+
 %unmacro matmul 1+
 %unmacro rope_kv 1+
 %unmacro attention 1+
 %unmacro swiglu 1+
 %unmacro argmax 1+
 %unmacro last_row 1+
 %unmacro conv_l2 1+
 %unmacro delta 1+
 %unmacro gated_norm 1+
 %unmacro ffn_glu 1+
 %unmacro moe_route 1+
 %unmacro moe_glu 1+
 %unmacro gate_add 1+
 %unmacro hc_pre 1+
 %unmacro hc_act 1+
 %unmacro hc_mix 1+
 %unmacro hc_add 1+
 %unmacro ple_rows 1+
 %unmacro ple_mix 1+
 %unmacro scale 1+
 %unmacro qsa_index 1+
 %unmacro hc_cat 1+
 %unmacro conv_ssm 1+
 %unmacro ssm_scan 1+
 %unmacro ssm_norm 1+
 %unmacro relu2 1+
 %unmacro lane 1+
 %unmacro addto 1+
 %unmacro steer 1+
 %unmacro norm_add 1+
 %unmacro norm_mul 1+
 %unmacro norm_mix 1+
 %unmacro softcap 1+
 %unmacro geglu 1+
 %unmacro add_bias 1+
 %unmacro sgate 1+
 %unmacro res_mix 1+
 %unmacro res_ctl 1+
 %unmacro conv_res 1+
 %unmacro heads 1+
 %unmacro attn_rel 1+
 %unmacro ple_in 1+
 %unmacro ple_gate 1+
%endmacro

%endif ; OPG_INC_ENGINE

; ---- the statements (defined again by each include; endfamily removes them)
%ifndef OPG_INC_STMTS
%define OPG_INC_STMTS
%macro family 1+
 OPG_STMT %1
 OPG_FAMILY
%endmacro
%macro arch 1+
 OPG_STMT %1
 OPG_ARCH
%endmacro
%macro tokenizer 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_CHOICE dense, qwen35, 'tokenizer dense|qwen35'
 %assign OPG_TOKZ OPG_R
%endmacro
%macro weights 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_CHOICE pack, gguf, 'weights pack|gguf'
 %assign OPG_LAY OPG_R - 1
%endmacro
%macro flags 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_TT_1 == 1
  %assign OPG_FLAGS OPG_TV_1
 %else
  OPG_ERR 'flags N'
 %endif
 OPG_LAST 2
%endmacro
%macro shortname 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_TT_1 == 5
  %xdefine OPG_SV OPG_TV_1
 %else
  OPG_ERR 'shortname "Name"'
  %define OPG_SV 'none'
 %endif
 OPG_LAST 2
 OPG_INTERN
 %assign OPG_SHORT OPG_SID
%endmacro
%macro scratch 1+
 OPG_STMT %1
 OPG_OUTSIDE
 OPG_EXPR 1, OPG_TN + 1, 0
 %assign OPG_SCRATCH OPG_EID
%endmacro
%macro context 1+
 OPG_STMT %1
 OPG_CONTEXT
%endmacro
%macro requires 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_REQ >= 0
  OPG_ERR 'a second requires'
 %endif
 OPG_EXPR 1, OPG_TN + 1, 0
 %assign OPG_REQ OPG_EID
%endmacro
%macro check 1+
 OPG_STMT %1
 OPG_OUTSIDE
 %if OPG_CHK >= 0
  OPG_ERR 'a second check'
 %endif
 OPG_EXPR 1, OPG_TN + 1, 0
 %assign OPG_CHK OPG_EID
%endmacro
%macro visits 1+
 OPG_STMT %1
 OPG_VISITS
%endmacro
%macro u32 1+
 OPG_STMT %1
 OPG_SCALAR 0
%endmacro
%macro f32 1+
 OPG_STMT %1
 OPG_SCALAR 1
%endmacro
%macro tensor 1+
 OPG_STMT %1
 OPG_TENSOR 0
%endmacro
%macro ltensor 1+
 OPG_STMT %1
 OPG_TENSOR 1
%endmacro
%macro act 1+
 OPG_STMT %1
 OPG_ACT
%endmacro
%macro view 1+
 OPG_STMT %1
 OPG_VIEW
%endmacro
%macro state 1+
 OPG_STMT %1
 OPG_STATE
%endmacro
%macro rope 1+
 OPG_STMT %1
 OPG_ROPE
%endmacro
%macro graph 1+
 OPG_STMT %1
 OPG_GRAPH
%endmacro
%macro for 1+
 OPG_STMT %1
 OPG_FOR
%endmacro
%macro if 1+
 OPG_STMT %1
 OPG_IF
%endmacro
%macro else 0
 %define OPG_LS 'else'
 OPG_ELSE
%endmacro
%macro end 0
 %define OPG_LS 'end'
 OPG_END
%endmacro
%macro embed 1+
 OPG_STMT %1
 OPG_OP embed, 1
%endmacro
%macro norm 1+
 OPG_STMT %1
 OPG_OP norm, 2
%endmacro
%macro matmul 1+
 OPG_STMT %1
 OPG_OP matmul, 3
%endmacro
%macro rope_kv 1+
 OPG_STMT %1
 OPG_OP rope_kv, 4
%endmacro
%macro attention 1+
 OPG_STMT %1
 OPG_OP attention, 5
%endmacro
%macro swiglu 1+
 OPG_STMT %1
 OPG_OP swiglu, 6
%endmacro
%macro argmax 1+
 OPG_STMT %1
 OPG_OP argmax, 7
%endmacro
%macro last_row 1+
 OPG_STMT %1
 OPG_OP last_row, 8
%endmacro
%macro conv_l2 1+
 OPG_STMT %1
 OPG_OP conv_l2, 10
%endmacro
%macro delta 1+
 OPG_STMT %1
 OPG_OP delta, 11
%endmacro
%macro gated_norm 1+
 OPG_STMT %1
 OPG_OP gated_norm, 12
%endmacro
%macro ffn_glu 1+
 OPG_STMT %1
 OPG_OP ffn_glu, 13
%endmacro
%macro moe_route 1+
 OPG_STMT %1
 OPG_OP moe_route, 14
%endmacro
%macro moe_glu 1+
 OPG_STMT %1
 OPG_OP moe_glu, 15
%endmacro
%macro gate_add 1+
 OPG_STMT %1
 OPG_OP gate_add, 16
%endmacro
%macro hc_pre 1+
 OPG_STMT %1
 OPG_OP hc_pre, 20
%endmacro
%macro hc_act 1+
 OPG_STMT %1
 OPG_OP hc_act, 21
%endmacro
%macro hc_mix 1+
 OPG_STMT %1
 OPG_OP hc_mix, 22
%endmacro
%macro hc_add 1+
 OPG_STMT %1
 OPG_OP hc_add, 23
%endmacro
%macro ple_rows 1+
 OPG_STMT %1
 OPG_OP ple_rows, 24
%endmacro
%macro ple_mix 1+
 OPG_STMT %1
 OPG_OP ple_mix, 25
%endmacro
%macro scale 1+
 OPG_STMT %1
 OPG_OP scale, 17
%endmacro
%macro norm_add 1+
 OPG_STMT %1
 OPG_OP norm_add, 18
%endmacro
%macro norm_mul 1+
 OPG_STMT %1
 OPG_OP norm_mul, 29
%endmacro
%macro norm_mix 1+
 OPG_STMT %1
 OPG_OP norm_mix, 39
%endmacro
%macro softcap 1+
 OPG_STMT %1
 OPG_OP softcap, 19
%endmacro
%macro geglu 1+
 OPG_STMT %1
 OPG_OP geglu, 27
%endmacro
%macro add_bias 1+
 OPG_STMT %1
 OPG_OP add_bias, 28
%endmacro
%macro hc_cat 1+
 OPG_STMT %1
 OPG_OP hc_cat, 38
%endmacro
%macro sgate 1+
 OPG_STMT %1
 OPG_OP sgate, 30
%endmacro
%macro res_mix 1+
 OPG_STMT %1
 OPG_OP res_mix, 31
%endmacro
%macro res_ctl 1+
 OPG_STMT %1
 OPG_OP res_ctl, 41
%endmacro
%macro conv_res 1+
 OPG_STMT %1
 OPG_OP conv_res, 42
%endmacro
%macro heads 1+
 OPG_STMT %1
 OPG_OP heads, 43
%endmacro
%macro attn_rel 1+
 OPG_STMT %1
 OPG_OP attn_rel, 44
%endmacro
%macro ple_in 1+
 OPG_STMT %1
 OPG_OP ple_in, 45
%endmacro
%macro ple_gate 1+
 OPG_STMT %1
 OPG_OP ple_gate, 46
%endmacro
%macro qsa_index 1+
 OPG_STMT %1
 OPG_OP qsa_index, 26
%endmacro
%macro conv_ssm 1+
 OPG_STMT %1
 OPG_OP conv_ssm, 32
%endmacro
%macro ssm_scan 1+
 OPG_STMT %1
 OPG_OP ssm_scan, 33
%endmacro
%macro ssm_norm 1+
 OPG_STMT %1
 OPG_OP ssm_norm, 34
%endmacro
%macro addto 1+
 OPG_STMT %1
 OPG_OP addto, 36
%endmacro
%macro steer 1+
 OPG_STMT %1
 OPG_OP steer, 47
%endmacro
%macro lane 1+
 OPG_STMT %1
 OPG_OP lane, 40
%endmacro
%macro relu2 1+
 OPG_STMT %1
 OPG_OP relu2, 35
%endmacro
%endif ; OPG_INC_STMTS
