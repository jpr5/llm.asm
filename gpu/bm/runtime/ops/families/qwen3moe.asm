; ============================================================================
; runtime/ops/families/qwen3moe.asm - Qwen3 mixture of experts (GGUF qwen3moe:
; Qwen3-30B-A3B, Qwen3-235B-A22B) as a graph program: Qwen3 attention in every
; layer (q / k norms, RoPE on the whole head, no output gate) and in every
; layer a mixture of experts (softmax router, the top k renormalized, no shared
; expert). The macros of runtime/ops/opg.inc write it as the op runtime's
; program bytes (docs/GPU-OPS.md). The FFN is the MoE ops of qwen35moe.asm:
; moe_route, then moe_glu adding the experts' sum to x (add=1: the sum in
; ascending expert id first, then x + it, as the CPU engines add it).
; The numerics family is Qwen3.5's (2: its GGUF-block rows); the sm86 pack has
; no rows for the MoE ops yet, so programs.asm does not list it for NVIDIA.
; ============================================================================
%include "opg.inc"

family qwen3moe 2
arch qwen3moe
tokenizer dense
weights gguf
flags 3
shortname "Qwen3 MoE"

u32 dim     = meta(@embedding_length)
u32 nlayer  = meta(@block_count)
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
scratch max(max(dim, qd), eff)

; FP16 KV, as many positions as fit beside the weights and 512 MiB
context cap=min(meta_or(@context_length,4096),65536) per_pos=nlayer*kvd*4 reserve=WTS+536870912

tensor  emb       "token_embd.weight"  types q4_k q5_k q6_k q8_0
tensor  out_norm  "output_norm.weight"  types f32
tensor  head      "output.weight" optional  types q4_k q5_k q6_k q8_0
ltensor attn_norm "blk.%d.attn_norm.weight"  types f32
ltensor ffn_norm  "blk.%d.ffn_norm.weight"  types f32
ltensor wq        "blk.%d.attn_q.weight"  types q4_k q5_k q6_k q8_0
ltensor wk        "blk.%d.attn_k.weight"  types q4_k q5_k q6_k q8_0
ltensor wv        "blk.%d.attn_v.weight"  types q4_k q5_k q6_k q8_0
ltensor q_norm    "blk.%d.attn_q_norm.weight"  types f32
ltensor k_norm    "blk.%d.attn_k_norm.weight"  types f32
ltensor wo        "blk.%d.attn_output.weight"  types q4_k q5_k q6_k q8_0
ltensor wrouter   "blk.%d.ffn_gate_inp.weight"  types f32
ltensor wge       "blk.%d.ffn_gate_exps.weight"  types q4_k q5_k q6_k q8_0
ltensor wue       "blk.%d.ffn_up_exps.weight"  types q4_k q5_k q6_k q8_0
ltensor wde       "blk.%d.ffn_down_exps.weight"  types q4_k q5_k q6_k q8_0

u32 vocab   = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qd rows                ; q (before its norm and RoPE)
act q      qd rows
act k      kvd rows
act v      kvd rows
act og     qd rows                ; attention output; the head's norm
act rt     2 * nused rows         ; routes: expert ids | weights
act eh     nused * eff rows       ; the experts' silu(gate) * up
act gu     2 * eff rows           ; scratch (argmax)
act logits vocab

state kc   kvd * MAXSEQ * 2
state vc   kvd * MAXSEQ * 2
rope  ra   angles theta=theta dims=hd

graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=attn_norm[L] eps=eps k=dim
    matmul w=wq[L] in=xn out=qkv
    matmul w=wk[L] in=xn out=k
    matmul w=wv[L] in=xn out=v
    rope_kv in=qkv in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=hd eps=eps flags=3
    attention in=q in2=q a3=v out=og kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd flags=2
    matmul w=wo[L] in=og out=x add=1
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim
    moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
    moe_glu in=xn in2=rt out=x a3=eh w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused add=1
  end
end

graph head
  norm in=x out=og weight=out_norm eps=eps k=dim flags=1
  matmul w=head|emb in=og out=logits
  argmax in=logits a3=gu m=vocab k=vocab
end

endfamily
