; ============================================================================
; runtime/ops/families/qwen3.asm - Qwen3 dense as a graph program: RMSNorm,
; q/k norm, NeoX RoPE, GQA, SwiGLU, an untied or tied LM head. The macros of
; runtime/ops/opg.inc write it as the op runtime's program bytes
; (runtime/ops/README.md). Its prompt and decode launches are the dense
; engine's (kernels/sm86/dense, asm-llm-gpu --kv-fp16) on the sm86 pack.
; ============================================================================
%include "opg.inc"

family qwen3 1
arch qwen3
tokenizer dense
weights pack
flags 3
shortname "Qwen3"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta_or(@attention.head_count_kv, nh)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 ff     = meta(@feed_forward_length)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 theta  = metaf_or(@rope.freq_base, 10000.0)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = 1.0 / sqrt(hd)
scratch max(max(dim, qd), ff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

; the largest power of two up to min(the model's, 32768) whose KV fits
; beside the weights, the chunk buffers and 384 MiB (a host's context, as
; asm-llm-ops --max-seq, replaces it: size_context)
context cap=min(meta_or(@context_length,2048),32768) per_pos=nlayer*kvd*2*kvb+1024 reserve=WTS+(7*ff+dim+qd+2*kvd)*2048+402653184

; types: the matrices a pack may serve (sm86 lays out Q4_K, Q6_K and Q8_0;
; a file with another type is not served there: ops_probe, and the host
; runs the dense engine)
; device order: the embedding, each layer's tensors, the final norm, the head
tensor  emb      "token_embd.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor q_norm   "blk.%d.attn_q_norm.weight"  types f32  shape k=hd
ltensor k_norm   "blk.%d.attn_k_norm.weight"  types f32  shape k=hd
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor wq       "blk.%d.attn_q.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=kvd
ltensor wo       "blk.%d.attn_output.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=qd m=dim
ltensor wgate    "blk.%d.ffn_gate.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=ff
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=ff
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k metal_too(q5_k) q6_k q8_0  shape k=ff m=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q4_k metal_too(q5_k) q6_k q8_0  shape k=dim m=rows(emb)

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && dim <= 32768 && hd <= 256 && \
      qd <= 32768 && ff > 0 && ff <= 65536

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows
act att    qd rows
act gu     2 * ff rows
view up    = gu + ff
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb
state vc   nkv * MAXSEQ * hd * kvb
rope  rp   static theta=theta dims=hd

graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
    rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=3
    attention in=qkv out=att qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=3 k=qd
    matmul w=wo[L] in=att out=x add=1 m=dim k=qd
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    ; gate|up: one product, in a prompt chunk and in a decode step (one
    ; GEMV over both: a launch fewer per layer than the dense engine's two)
    matmul w=wgate[L] w1=wup[L] in=xn out=gu k=dim
    swiglu in=gu in2=up out=gu m=ff k=ff ldy=2*ff
    matmul w=wdown[L] in=gu out=x add=1 m=dim k=ff
  end
end

; the head runs on one row: after a prompt chunk, its last row
graph head
  if CHUNK
    last_row in=x out=x k=dim
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=head|emb in=xn out=logits m=vocab k=dim
  argmax in=logits m=vocab k=vocab
end

endfamily
