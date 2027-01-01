SM_NOTE The small model that guesses for a Gemma 4 model (gemma_mtp.inc), in a file of its own, mtp-NAME.gguf, named with --mtp: when that
SM_NOTE file belongs to this model, and what it has to have.  shared/gemma_mtp.inc, aarch64/gemma_mtp.inc and Go
SM_NOTE (server/internal/modelgate/layer.go) read these lines, so that all of them refuse the same files with the same words.  Every line is
SM_NOTE a macro call that either assembler reads.  No quotes and no semicolons in a note.
SM_NOTE The file has been through the gate (model_gate.asm) before any of this is asked.

SM_NOTE ---- general.architecture of the model, and of the file ----
SM_ARCH MODEL, "gemma4"
SM_ARCH FILE,  "gemma4-assistant"

SM_NOTE ---- keys that both say (FAMILY.KEY), each behind its own family, with the same value: the small model reads the keys and values
SM_NOTE that the big one keeps, so it has its heads, its windows and its positions ----
SM_SAME "attention.key_length"
SM_SAME "attention.value_length"
SM_SAME "attention.key_length_swa"
SM_SAME "attention.value_length_swa"
SM_SAME "attention.sliding_window"
SM_SAME "attention.layer_norm_rms_epsilon"
SM_SAME "rope.freq_base"
SM_SAME "rope.freq_base_swa"
SM_SAME "rope.dimension_count"
SM_SAME "rope.dimension_count_swa"

SM_NOTE ---- its own numbers (FAMILY.KEY of the file), each from STEP up to MOST and a multiple of STEP: layers, its width, that of its
SM_NOTE feed-forward layer, heads (no more than the big model has), the width of the big model, that of a head in a global layer and in a
SM_NOTE sliding one ----
SM_NUM SM_LAYERS,  8
SM_NUM SM_S_N,     0
SM_NUM SM_S_D,     1
SM_NUM SM_S_F,     2
SM_NUM SM_S_H,     3
SM_NUM SM_S_W,     4
SM_NUM SM_S_HG,    5
SM_NUM SM_S_HS,    6
SM_NUM SM_SIZES,   7
SM_SIZE "block_count",              N,  1,  8
SM_SIZE "embedding_length",         D,  32, 8192
SM_SIZE "feed_forward_length",      F,  32, 32768
SM_SIZE "attention.head_count",     H,  1,  64
SM_SIZE "embedding_length_out",     W,  32, 16384
SM_SIZE "attention.key_length",     HG, 32, 1024
SM_SIZE "attention.key_length_swa", HS, 32, 1024
SM_NOTE and what each layer of both has, one value or one for each layer: whether it slides, its heads of keys and values.  A layer of the
SM_NOTE small model reads the last one of its kind in the big model, and has to have as many of these heads ----
SM_KEY PATTERN, "attention.sliding_window_pattern"
SM_KEY KVS,     "attention.head_count_kv"
SM_KEY HEADS,   "attention.head_count"
SM_KEY COUNT,   "block_count"

SM_NOTE ---- its tokens: it chooses among the first FIRST of the vocabulary, the common ones, and MARKS from MARK on: single letters and
SM_NOTE signs, which Gemma has behind all the longer ones.  A vocabulary that ends before that: among all ----
SM_NUM SM_FIRST,   98304
SM_NUM SM_MARK,    236736
SM_NUM SM_MARKS,   4096

SM_NOTE ---- numbers of a tensor: ONE, the width D, the feed-forward width F, all heads Q, a head HD, the width of the big model W, twice that
SM_NOTE W2, the vocabulary V, half a global head HG ----
SM_NUM SM_D_ONE,   0
SM_NUM SM_D_D,     1
SM_NUM SM_D_F,     2
SM_NUM SM_D_Q,     3
SM_NUM SM_D_HD,    4
SM_NUM SM_D_W,     5
SM_NUM SM_D_W2,    6
SM_NUM SM_D_V,     7
SM_NUM SM_D_HG,    8
SM_NUM SM_DIMS,    9
SM_NOTE kinds: a VECtor of F32, a MATrix of any type that the engine reads, one that lies right BEHind the one before, the matrix of the
SM_NOTE TOKens, of which only the rows above are taken, the DIVisors of the positions, which have to be those of the big model
SM_NUM SM_K_VEC,   0
SM_NUM SM_K_MAT,   1
SM_NUM SM_K_BEH,   2
SM_NUM SM_K_TOK,   3
SM_NUM SM_K_DIV,   4

SM_NOTE ---- its tensors: name, values of a row, rows, where the engine keeps its place, kind.  Those of each layer, behind blk.N. ----
SM_TOP "nextn.pre_projection.weight",  W2,  D,   PRE,  MAT
SM_TOP "nextn.post_projection.weight", D,   W,   POST, MAT
SM_TOP "output_norm.weight",           D,   ONE, ON,   VEC
SM_TOP "token_embd.weight",            D,   V,   EMB,  TOK
SM_TOP "rope_freqs.weight",            HG,  ONE, DIV,  DIV
SM_LAY "attn_norm.weight",             D,   ONE, AN,   VEC
SM_LAY "attn_q_norm.weight",           HD,  ONE, QN,   VEC
SM_LAY "ffn_norm.weight",              D,   ONE, FN,   VEC
SM_LAY "post_attention_norm.weight",   D,   ONE, PA,   VEC
SM_LAY "post_ffw_norm.weight",         D,   ONE, PF,   VEC
SM_LAY "layer_output_scale.weight",    ONE, ONE, OS,   VEC
SM_LAY "attn_q.weight",                D,   Q,   WQ,   MAT
SM_LAY "attn_output.weight",           Q,   D,   WO,   MAT
SM_LAY "ffn_gate.weight",              D,   F,   WG,   MAT
SM_LAY "ffn_up.weight",                D,   F,   WU,   BEH
SM_LAY "ffn_down.weight",              F,   D,   WD,   MAT

SM_NOTE ---- what is said behind "error: the guessing layer's file (--mtp) " ----
SM_SAY WIDTH,  "is for a Gemma 4 model of another size: embedding_length_out is not this model's embedding_length"
SM_SAY HEADS,  "is not this model's: its attention heads do not go with the keys and values that this model keeps"
SM_SAY KEY,    "lacks a key, or says something there that this engine cannot run: "
SM_SAY TENSOR, "lacks a tensor, or has it in another shape or type: "
