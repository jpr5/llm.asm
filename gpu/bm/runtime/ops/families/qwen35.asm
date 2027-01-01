; ============================================================================
; runtime/ops/families/qwen35.asm - Qwen3.5 / Qwen3.6 dense (the hybrid: Gated
; DeltaNet linear attention in three layers of four, gated full attention in
; the fourth) as a graph program. The macros of runtime/ops/opg.inc write it
; as the op runtime's program bytes (docs/GPU-OPS.md). Mixture-of-experts
; files and files with Q8_0 / F16 / BF16 projections need ops and rows not
; written yet (the "types" below): the GPU engine runs upstream's Qwen3.5
; engine for those (gpu/bm/engine.asm).
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"
%include "families/drafts35.inc"

family qwen35 2
arch qwen35
tokenizer qwen35
weights gguf
flags 1
shortname "Qwen3.5"

u32 dim     = meta(@embedding_length)
u32 nlayer  = meta(@block_count) - meta_or(@nextn_predict_layers, 0) ; (the MTP block after them: "if DRAFT" below)
u32 interval = meta_or(@full_attention_interval, 4)
u32 nh      = meta(@attention.head_count)
u32 nkv     = meta(@attention.head_count_kv)
u32 hd      = meta(@attention.key_length)
u32 rot     = meta(@rope.dimension_count)
f32 theta   = metaf(@rope.freq_base)
f32 eps     = metaf(@attention.layer_norm_rms_epsilon)
u32 hk      = meta(@ssm.group_count)
u32 hv      = meta(@ssm.time_step_rank)
u32 ff      = meta(@feed_forward_length)
u32 kd      = hk * 128
u32 vd      = hv * 128
u32 convd   = 2 * kd + vd
u32 qd      = nh * hd
u32 kvd     = nkv * hd
u32 nfull   = nlayer / interval
; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb     = 2 + 2 * EXACT
scratch max(max(dim, ff), max(vd, qd))

; 2048 .. 65536 positions of KV, as many as fit beside the weights and
; the engine's 610 MiB of activations, DeltaNet state and planar copies
context cap=min(meta_or(@context_length,65536),65536) per_pos=nfull*2*kvb*kvd+DRAFT*8*kvd reserve=WTS+639631360

; the types the sm86 rows serve; another becomes one of them while it is uploaded (recode.inc). After test: types that
; no card has run in these places (dense UD files, Q8_0 files)
tensor  emb       "token_embd.weight"  types q4_k q5_k q6_k test q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
tensor  out_norm  "output_norm.weight"  types f32  shape k=dim
tensor  head      "output.weight" optional  types q4_k q5_k q6_k test q8_0  shape k=dim m=rows(emb)
ltensor attn_norm "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor post_norm "blk.%d.post_attention_norm.weight"  types f32  shape k=dim
ltensor wqkv      "blk.%d.attn_qkv.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=dim m=convd
ltensor wz        "blk.%d.attn_gate.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=dim m=vd
ltensor walpha    "blk.%d.ssm_alpha.weight" optional  types f32 q8_0 q4_k q5_k q6_k  shape k=dim m=hv
ltensor wbeta     "blk.%d.ssm_beta.weight" optional  types f32 q8_0 q4_k q5_k q6_k  shape k=dim m=hv
ltensor conv      "blk.%d.ssm_conv1d.weight" optional  types f32  shape k=4 m=convd
ltensor ssm_a     "blk.%d.ssm_a" optional  types f32  shape k=hv
ltensor dt_bias   "blk.%d.ssm_dt.bias" optional  types f32  shape k=hv
ltensor ssm_norm  "blk.%d.ssm_norm.weight" optional  types f32  shape k=128
ltensor ssm_out   "blk.%d.ssm_out.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=vd m=dim
ltensor wq        "blk.%d.attn_q.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=dim m=2 * qd
ltensor wk        "blk.%d.attn_k.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=dim m=kvd
ltensor wv        "blk.%d.attn_v.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=dim m=kvd
ltensor q_norm    "blk.%d.attn_q_norm.weight" optional  types f32  shape k=hd
ltensor k_norm    "blk.%d.attn_k_norm.weight" optional  types f32  shape k=hd
ltensor wo        "blk.%d.attn_output.weight" optional  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=qd m=dim
ltensor wgate     "blk.%d.ffn_gate.weight"  types q4_k test q8_0 q5_k q6_k iq4_xs iq4_nl  shape k=dim m=ff
ltensor wup       "blk.%d.ffn_up.weight"  types q4_k test q8_0 q5_k q6_k iq4_xs iq4_nl  shape k=dim m=ff
ltensor wdown     "blk.%d.ffn_down.weight"  types q4_k q5_k q6_k test q8_0 iq4_xs iq4_nl  shape k=ff m=dim
DRAFT35_TENSORS

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd <= 256 && dim <= 32768 && qd <= 32768 && \
      ff > 0 && ff <= 65536 && rot > 0 && rot <= hd && rot % 2 == 0 && interval > 0 && hk > 0 && \
      hv % hk == 0 && hv > 0 && hv <= 64

u32 vocab   = rows(emb)
u32 dshort  = min(vocab, 98304)   ; DRAFT 2: the draft block chooses among the vocabulary's first rows

act x      dim rows                ; (the first: the runtime hands it to the draft block)
act xn     dim rows
act qkv    max(convd, 2 * qd) rows ; q|k|v (DeltaNet), q|gate per head (attention)
act z      vd rows
act a      hv rows
act b      hv rows
act q      max(kd, qd) rows
act k      max(kd, kvd) rows
act v      max(vd, kvd) rows
; the attention's scratch (a3): decode's striped form writes 32 records of hd +
; 8 floats a head and row, for up to 4 rows (not v: a decode step's is one row)
act asc    nh * 4 * 32 * (hd + 8)
act o      vd rows
act og     max(dim, max(vd, qd)) rows ; gated norm, attention output; the head's norm
act gu     2 * max(ff, hv) rows   ; gate | up; alpha | beta
act sw     ff rows                ; silu(gate) * up
act logits vocab
DRAFT35_ACTS

state cs   convd * 12 when L < nlayer && (L + 1) % interval != 0 zero
state ss   vd * 512 when L < nlayer && (L + 1) % interval != 0 zero
state kc   kvd * MAXSEQ * kvb when L < nlayer && (L + 1) % interval == 0
state vc   kvd * MAXSEQ * kvb when L < nlayer && (L + 1) % interval == 0
DRAFT35_STATES
rope  ra   angles theta=theta dims=rot

graph forward
  if DRAFT
    for L in nlayer + 1
      if L == nlayer
        DRAFT35_ATTENTION
        if !CHUNK
          ffn_glu w=wgate[L] w1=wup[L] in=xn out=sw a3=gu m=ff k=dim
          matmul w=wdown[L] in=sw out=x add=1
          DRAFT35_HEAD
        end
      end
    end
  else
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=attn_norm[L] eps=eps k=dim
    if (L + 1) % interval != 0
      matmul w=wqkv[L] in=xn out=qkv
      matmul w=wz[L] in=xn out=z
      matmul w=walpha[L] in=xn out=a a3=gu    ; gu: scratch where a pack may
                                              ; put alpha|beta for the delta
      matmul w=wbeta[L] in=xn out=b
      conv_l2 in=qkv out=q in2=k a3=v w=conv[L] state=cs nqk=hk nv=hv dk=128 dv=128 eps=eps m=convd
      delta in=q in2=k a3=v a4=a a5=b out=o w=ssm_a[L] w2=dt_bias[L] state=ss nqk=hk nv=hv dk=128 dv=128 m=vd
      gated_norm in=o in2=z out=og w=ssm_norm[L] eps=eps hdim=128 m=vd
      into_x 3, xn, matmul w=ssm_out[L] in=og
    else
      matmul w=wq[L] in=xn out=qkv
      matmul w=wk[L] in=xn out=k
      matmul w=wv[L] in=xn out=v
      rope_kv in=qkv in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=rot kvstride=MAXSEQ*hd*kvb eps=eps flags=27
      attention in=q in2=qkv a3=asc out=og kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb flags=26
      into_x 3, xn, matmul w=wo[L] in=og
    end
    norm in=x out=xn weight=post_norm[L] eps=eps k=dim
    ffn_glu w=wgate[L] w1=wup[L] in=xn out=sw a3=gu m=ff k=dim
    into_x 2, xn, matmul w=wdown[L] in=sw
    after_layer
  end
  end
end

graph head
  norm in=x out=og weight=out_norm eps=eps k=dim flags=1
  matmul w=head|emb in=og out=logits
  argmax in=logits a3=gu m=vocab k=vocab
end

endfamily
