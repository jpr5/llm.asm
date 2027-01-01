; ============================================================================
; runtime/ops/families/phi3.asm - Phi-4-mini (general.architecture phi3) as
; a graph program: RMSNorm, the fused attn_qkv (q | k | v rows) and ffn_up
; (gate | up rows), no q / k norm, RoPE on split halves of the first
; rope.dimension_count dims of each head (the rest as they are), the
; inverse frequencies divided by rope_factors_short.weight or, for a text
; past rope.scaling.original_context_length, by rope_factors_long.weight
; (LongRoPE: longrope.inc, which takes the table behind the one that a call
; names; without the long ones the context ends there) and cos / sin times
; rope.scaling.attn_factor, GQA, SwiGLU, a tied or untied LM head, as the
; CPU engines' gg_phi3, arch_qk_group .partial, arch_rope_freqs and
; arch_rope_cs do. The macros of runtime/ops/opg.inc write it as the op
; runtime's program bytes (docs/GPU-OPS.md). Its kernels are the dense
; family's (family id 1).
;
; Fast mode reorders the q and k rows of each head at upload (perm
; partial), so the dense kernels' RoPE on halves of the whole head, whose
; cos / sin are 1 / 0 past rot / 2, turns the first rot dims as the file's
; halves of rot (q k is the same dot product in another order); exact mode
; keeps the file's rows and asks for RoPE on the first rot dims (ATA_ROT:
; k_x_rope_r).
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

; the q / k rows as the file has them, with RoPE on the first rot values (xrot): exact mode, and Metal, which reads the file in place
%ifdef METAL
%define FILE_ORDER 1
%else
%define FILE_ORDER EXACT
%endif

family phi3 1
arch phi3
tokenizer dense
weights pack
flags 0
shortname "Phi3"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta_or(@attention.head_count_kv, nh)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 ff     = meta(@feed_forward_length)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 theta  = metaf_or(@rope.freq_base, 10000.0)
u32 rot    = meta_or(@rope.dimension_count, hd)
f32 af     = metaf_or(@rope.scaling.attn_factor, 1.0)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = 1.0 / sqrt(hd)
; the q / k rows' order on the device: reordered in fast mode, the file's in exact
u32 phd    = EXACT ? 0 : hd
; exact mode's RoPE on the first rot dims (0: the whole head)
u32 xrot   = FILE_ORDER ? (rot == hd ? 0 : rot) : 0
scratch max(max(dim, qd), ff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,2048),32768) per_pos=nlayer*kvd*2*kvb+1024 reserve=WTS+(7*ff+dim+qd+2*kvd)*2048+402653184

; (after test: a type that no card has run in these places, a Q8_0 file's)
tensor  emb      "token_embd.weight"  types q4_k q6_k test q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
tensor  rfs      "rope_factors_short.weight" optional  types f32  shape k=rot / 2
tensor  rfl      "rope_factors_long.weight" optional  types f32  shape k=rot / 2
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor wqkv     "blk.%d.attn_qkv.weight"  types q4_k q5_k q6_k test q8_0 perm partial hd=phd rot=rot rows=qd+kvd  shape k=dim m=qkvd
ltensor wo       "blk.%d.attn_output.weight"  types q4_k q5_k q6_k test q8_0  shape k=qd m=dim
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k q5_k q6_k test q8_0  shape k=dim m=2 * ff
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k q5_k q6_k test q8_0  shape k=ff m=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q4_k q6_k test q8_0  shape k=dim m=rows(emb)

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && dim <= 32768 && hd <= 256 && \
      qd <= 32768 && ff > 0 && ff <= 65536 && rot > 0 && rot <= hd && rot % 2 == 0 && \
      (has(rfs) || !has(rfl))         ; (the long factors alone: a short text would have none, and the CPU engines refuse the file)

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
rope  rp   static theta=theta dims=hd rot=rot freqs=rfs factor=af
rope  rl   static theta=theta dims=hd rot=rot freqs=rfl factor=af       ; (stands behind rp)

; qnorm / knorm: no q / k norm (flags), but the dense kernels read 128 floats
; there all the same (upstream's dense engine reserves a head of them): any
; f32 vector of the layer
graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    matmul w=wqkv[L] in=xn out=qkv k=dim ldy=qkvd metal_too(xcv=3)
    ; flags: FP16 KV (fast)
    rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps rot=xrot flags=2
    attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd
    into_x 3, xn, matmul w=wo[L] in=att m=dim k=qd metal_too(xcv=3)
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    matmul w=wup[L] in=xn out=gu k=dim metal_too(xcv=3)
    swiglu in=gu in2=up out=gu m=ff k=ff ldy=2*ff
    into_x 2, xn, matmul w=wdown[L] in=gu m=dim k=ff metal_too(xcv=3)
    after_layer
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=head|emb in=xn out=logits m=vocab k=dim
  argmax in=logits m=vocab k=vocab
end

endfamily
