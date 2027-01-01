; ============================================================================
; runtime/ops/families/qwen3moe.asm - Qwen3 mixture of experts (GGUF qwen3moe:
; Qwen3-30B-A3B, Qwen3-235B-A22B) as a graph program: Qwen3 attention in every
; layer (q / k norms, RoPE on the whole head, no output gate) and in every
; layer a mixture of experts (softmax router, the top k renormalized, no shared
; expert). The macros of runtime/ops/opg.inc write it as the op runtime's
; program bytes (docs/GPU-OPS.md). The FFN is the MoE ops of qwen35moe.asm:
; moe_route, then moe_glu adding the experts' sum to x (add=1: the sum in
; ascending expert id first, then x + it, as the CPU engines add it).
; The numerics family is Qwen3.5's (2: its GGUF-block rows); the attention
; is the dense program's (qwen3.asm: q | k | v in one row, static RoPE
; tables), which the sm86 pack runs on the multi-arch engine's kernels.
; The tokenizer is upstream qwen35's (GGUF gpt2 BPE): the dense one reads
; only the dense architectures' files and would leave a qwen3moe file
; without text (the vocabulary alone).
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

family qwen3moe 2
arch qwen3moe
tokenizer qwen35
weights gguf
flags 3
shortname "Qwen3 MoE"

u32 dim     = meta(@embedding_length)
u32 nlayer  = meta(@block_count) - meta_or(@nextn_predict_layers, 0) ; (as the CPU engines read it)
u32 nh      = meta(@attention.head_count)
u32 nkv     = meta_or(@attention.head_count_kv, nh)
u32 hd      = meta_or(@attention.key_length, dim / nh)
f32 eps     = metaf(@attention.layer_norm_rms_epsilon)
f32 theta   = metaf_or(@rope.freq_base, 1000000.0)
u32 nexp    = meta(@expert_count)
u32 nused   = meta(@expert_used_count)
u32 eff     = meta(@expert_feed_forward_length)
u32 qd      = nh * hd
u32 kvd     = nkv * hd
u32 qkvd    = qd + 2 * kvd
f32 scale   = 1.0 / sqrt(hd)
scratch max(max(dim, qd), eff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb     = 2 + 2 * EXACT

; FP16 KV, as many positions as fit beside the weights and 512 MiB
context cap=min(meta_or(@context_length,4096),65536) per_pos=nlayer*kvd*2*kvb+hd*4 reserve=WTS+536870912-hd*262144

tensor  emb       "token_embd.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
tensor  out_norm  "output_norm.weight"  types f32  shape k=dim
tensor  head      "output.weight" optional  types q4_k q5_k q6_k q8_0  shape k=dim m=rows(emb)
ltensor attn_norm "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ffn_norm  "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor wq        "blk.%d.attn_q.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=qd
ltensor wk        "blk.%d.attn_k.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=kvd
ltensor wv        "blk.%d.attn_v.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=kvd
ltensor q_norm    "blk.%d.attn_q_norm.weight"  types f32  shape k=hd
ltensor k_norm    "blk.%d.attn_k_norm.weight"  types f32  shape k=hd
ltensor wo        "blk.%d.attn_output.weight"  types q4_k q5_k q6_k q8_0  shape k=qd m=dim
ltensor wrouter   "blk.%d.ffn_gate_inp.weight"  types f32  shape k=dim m=nexp
ltensor wge       "blk.%d.ffn_gate_exps.weight"  types q4_k q5_k q6_k q8_0 perm experts  shape k=dim m=nexp * eff
ltensor wue       "blk.%d.ffn_up_exps.weight"  types q4_k q5_k q6_k q8_0 perm experts  shape k=dim m=nexp * eff
ltensor wde       "blk.%d.ffn_down_exps.weight"  types q4_k q5_k q6_k q8_0 perm experts  shape k=eff m=nexp * dim

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && dim <= 32768 && hd <= 256 && \
      qd <= 32768 && nused > 0 && nused <= 16 && nused <= nexp && nexp <= 512 && eff > 0 && eff <= 32768

u32 vocab   = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows              ; q | k | v (q and k normed and turned in place)
act og     max(dim, qd) rows      ; attention output; the head's norm
act rt     2 * nused rows         ; routes: expert ids | weights
act eh     nused * eff rows       ; the experts' silu(gate) * up
%ifdef METAL                      ; (gate | up stand there first in exact mode)
act ed     nused * max(2 * eff, dim) rows ; a chunk's experts' rows, by slot
act mp     2 * nused + 4 rows     ; a prompt's expert map (entries by expert, tiles)
%else
act ed     nused * dim rows       ; a chunk's experts' outputs, by slot
%endif
act gu     2 * eff rows           ; scratch (argmax)
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb
state vc   nkv * MAXSEQ * hd * kvb
rope  ra   static theta=theta dims=hd

graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=attn_norm[L] eps=eps k=dim
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
    rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=3
    attention in=qkv out=og qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=3 k=qd
    into_x 3, xn, matmul w=wo[L] in=og
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim
    moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
    into_x 2, og, moe_glu in=xn in2=rt a3=eh a4=ed metal_too(a5=mp) w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp
    after_layer
  end
end

graph head
  norm in=x out=og weight=out_norm eps=eps k=dim flags=1
  matmul w=head|emb in=og out=logits
  argmax in=logits a3=gu m=vocab k=vocab
end

endfamily
