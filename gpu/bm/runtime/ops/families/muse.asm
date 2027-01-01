; ============================================================================
; runtime/ops/families/muse.asm - Meta's Muse Glimmer (GGUF muse-glimmer:
; Muse-Glimmer-1.5-30B, text) as a graph program (docs/EXACT.md "Muse
; Glimmer"; the CPU engines' shared/gemma.inc and aarch64/gemma.inc): the
; embedding through an RMSNorm without weights; layers of two kinds, as the
; file's sliding_window_pattern has them: a sliding window with RoPE on
; adjacent pairs, or every position and no RoPE; an RMSNorm per head on q and
; k; the attention's output times the sigmoid of a gate made from the layer's
; input; a norm with an epsilon of its own on the attention's and the
; feed-forward's output before each residual add; SwiGLU; an untied output
; matrix, whose logits are scaled and go through c tanh(z / c). Its matrix
; products are the dense family's (family id 1); its own kernels:
; kernels/sm86/muse_rows.inc.
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

family muse 1
arch "muse-glimmer"
tokenizer dense
weights pack
flags 0
shortname "Muse Glimmer"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta(@attention.head_count_kv)
u32 hd     = meta(@attention.key_length)
u32 win    = min(meta(@attention.sliding_window), 1 << 20)     ; (longer than any context: the kernels count with 32 bits and a sign)
; bit L: layer L has the window
u32 swa    = meta(@attention.sliding_window_pattern)
u32 ff     = meta(@feed_forward_length)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 epsp   = 0.00000001
f32 theta  = metaf_or(@rope.freq_base_swa, metaf(@rope.freq_base))      ; (only the layers with a window turn)
f32 lscale = metaf(@logit_scale)
f32 scap   = metaf_or(@final_logit_softcapping, 0.0)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = 1.0 / sqrt(hd)
scratch max(max(dim, qd), ff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,4096),32768) per_pos=hd*8 cache=2*kvd*kvb*(((swa >> L) % 2) ? ring(win) : MAXSEQ) reserve=WTS+(7*ff+3*dim+2*qd+qkvd)*2048+402653184

tensor  emb      "token_embd.weight"  types q4_k test q6_k q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor q_norm   "blk.%d.attn_q_norm.weight"  types f32  shape k=hd
ltensor k_norm   "blk.%d.attn_k_norm.weight"  types f32  shape k=hd
ltensor pa_norm  "blk.%d.post_attention_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor pf_norm  "blk.%d.post_ffw_norm.weight"  types f32  shape k=dim
ltensor wq       "blk.%d.attn_q.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=kvd
ltensor wg       "blk.%d.attn_gate.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=qd
ltensor wo       "blk.%d.attn_output.weight"  types q4_k test q5_k q6_k q8_0  shape k=qd m=dim
ltensor wgate    "blk.%d.ffn_gate.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=ff
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k test q5_k q6_k q8_0  shape k=dim m=ff
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k test q5_k q6_k q8_0  shape k=ff m=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight"  types q4_k test q6_k q8_0  shape k=dim m=rows(emb)

; what the kernels and the buffers below take; a bit of swa for each layer
check meta_or(@attention.value_length, hd) == hd && meta_or(@rope.dimension_count, hd) == hd && meta_or(@attention.key_length_swa, hd) == hd && \
      meta_or(@attention.value_length_swa, hd) == hd && meta_or(@rope.dimension_count_swa, hd) == hd && \
      meta_or(@attention.shared_kv_layers, 0) == 0 && meta_or(@embedding_length_per_layer_input, 0) == 0 && meta_or(@expert_count, 0) == 0 && \
      nh > 0 && nkv > 0 && nkv <= nh && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && hd <= 512 && qd <= 32768 && dim > 0 && dim <= 32768 && \
      ff > 0 && ff <= 65536 && win > 0 && nlayer <= 64 && count(@attention.sliding_window_pattern) == nlayer

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act y      dim rows
act qkv    qkvd rows
act g      qd rows
act att    qd rows
act gu     2 * ff rows
view up    = gu + ff
act logits vocab

; (a sliding layer's cache is a ring: opg.inc)
state kc   kvd * kvb * (((swa >> L) % 2) ? ring(win) : MAXSEQ)
state vc   kvd * kvb * (((swa >> L) % 2) ? ring(win) : MAXSEQ)
rope  rs   static theta=theta dims=hd
rope  r1   static theta=theta dims=hd rot=0

; the gate on the attention's output: an op of its own, or on Metal the attention's
%ifdef METAL
%define MU_GATE in2=g
%define MU_FLAGS 18
%else
%define MU_GATE
%define MU_FLAGS 2
%endif

graph forward
  embed w=emb out=y k=dim metal_too(xcv=1)
  norm_mul in=y out=x eps=eps c=1.0 k=dim m=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    ; (xcv=: exact mode's rows on Metal, which reads the file in place: docs/EXACT.md's table.  q, k, v and the gate are one
    ; matrix: Q4_K rows when all four are Q4_K, else Q8_0 rows)
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd metal_too(xcv=(typeof(wq[L]) == 12 && typeof(wk[L]) == 12 && typeof(wv[L]) == 12 && typeof(wg[L]) == 12) ? 1 : 7)
    matmul w=wg[L] in=xn out=g m=qd k=dim metal_too(xcv=(typeof(wq[L]) == 12 && typeof(wk[L]) == 12 && typeof(wv[L]) == 12 && typeof(wg[L]) == 12) ? 1 : 7)
    ; flags: q and k normed (1), adjacent pairs (32), FP16 KV (2, fast)
    if (swa >> L) % 2
      rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=rs sin=rs nh=nh nkv=nkv hdim=hd kvstride=ring(win)*hd*kvb scale=scale eps=eps flags=35 window=win
      attention in=qkv MU_GATE out=att kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=ring(win)*hd*kvb scale=scale eps=eps flags=MU_FLAGS k=qd window=win
    else
      rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=r1 sin=r1 nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=35
      attention in=qkv MU_GATE out=att kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=MU_FLAGS k=qd
    end
%ifndef METAL
    sgate in=att in2=g out=att m=qd k=qd
%endif
    matmul w=wo[L] in=att out=y m=dim k=qd metal_too(xcv=3)
    norm_into_x 3, xn, in=y weight=pa_norm[L] eps=epsp k=dim m=dim
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    matmul w=wgate[L] w1=wup[L] in=xn out=gu k=dim metal_too(xcv=(typeof(wgate[L]) == 12 && typeof(wup[L]) == 12) ? 1 : 7)
    swiglu in=gu in2=up out=gu m=ff k=ff ldy=2*ff
    matmul w=wdown[L] in=gu out=y m=dim k=ff metal_too(xcv=CHUNK ? 3 : 1)
    norm_into_x 2, xn, in=y weight=pf_norm[L] eps=epsp k=dim m=dim
    after_layer
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=head in=xn out=logits m=vocab k=dim
  scale in=logits out=logits c=lscale k=vocab
  if scap > 0.0
    softcap in=logits out=logits c=scap k=vocab
  end
  argmax in=logits m=vocab k=vocab
end

endfamily
