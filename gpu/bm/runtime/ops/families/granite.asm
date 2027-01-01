; ============================================================================
; runtime/ops/families/granite.asm - IBM Granite 3.x and 4.1 / 4.2 dense
; (general.architecture granite) as a graph program: llama's layers (no q / k
; norm, RoPE on adjacent pairs) with Granite's four scales as the CPU
; engines run them (gguf.asm gg_granite): the residual stream y = x / rs
; throughout, so the embedding is scaled by es / rs, every RMSNorm's epsilon
; is eps / rs^2 and the residual adds are plain; the attention scores times
; the file's attention.scale; the logits times 1 / ls. Each derived scale is
; computed in binary64 and rounded once (fdiv64), as gg_granite does; the
; scales are OP_SCALE calls (fl(x c), the CPU's arch_emb / arch_logits). The
; macros of runtime/ops/opg.inc write it as the op runtime's program bytes
; (docs/GPU-OPS.md). Its kernels are the dense family's (family id 1).
;
; Fast mode turns the q and k rows of each head from the file's pair order
; into halves at upload (perm pairs), so the dense kernels' RoPE on halves
; rotates the pairs (and q k is the same dot product in another order);
; exact mode keeps the file's rows and asks for RoPE on pairs (ATF_PAIRS),
; whose steps are the CPU's (rope_pairs: fl(fl(a c) - fl(b s)),
; fl(fl(a s) + fl(b c))).
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

; the q / k rows as the file has them, with RoPE on its pairs (flags 34): exact mode, and Metal, which reads the file in place
%ifdef METAL
%define FILE_ORDER 1
%else
%define FILE_ORDER EXACT
%endif

family granite 1
arch granite
tokenizer dense
weights pack
flags 0
shortname "Granite"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta_or(@attention.head_count_kv, nh)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 ff     = meta(@feed_forward_length)
f32 rs     = metaf(@residual_scale)
f32 eps    = fdiv64(metaf(@attention.layer_norm_rms_epsilon), rs, rs)
f32 theta  = metaf_or(@rope.freq_base, 10000.0)
f32 escale = fdiv64(metaf(@embedding_scale), rs, 1.0)
f32 lscale = fdiv64(1.0, metaf(@logit_scale), 1.0)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = metaf(@attention.scale)
; the q / k rows' order on the device: halves in fast mode, the file's in exact
u32 phd    = EXACT ? 0 : hd
scratch max(max(dim, qd), ff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,2048),32768) per_pos=nlayer*kvd*2*kvb+1024 reserve=WTS+(7*ff+dim+qd+2*kvd)*2048+402653184

tensor  emb      "token_embd.weight"  types q4_k q6_k q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor wq       "blk.%d.attn_q.weight"  types q4_k q6_k q8_0 perm pairs hd=phd  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight"  types q4_k q6_k q8_0 perm pairs hd=phd  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight"  types q4_k q6_k q8_0  shape k=dim m=kvd
ltensor wo       "blk.%d.attn_output.weight"  types q4_k q6_k q8_0  shape k=qd m=dim
ltensor wgate    "blk.%d.ffn_gate.weight"  types q4_k q6_k q8_0  shape k=dim m=ff
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k q6_k q8_0  shape k=dim m=ff
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k q6_k q8_0  shape k=ff m=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q4_k q6_k q8_0  shape k=dim m=rows(emb)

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

; qnorm / knorm: no q / k norm (flags), but the dense kernels read 128 floats
; there all the same (upstream's dense engine reserves a head of them): any
; f32 vector of the layer
graph forward
  embed w=emb out=x k=dim
  scale in=x out=x c=escale k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
    ; flags: FP16 KV (fast); exact: RoPE on the file's pairs
    rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=FILE_ORDER ? 34 : 2
    attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd
    into_x 3, xn, matmul w=wo[L] in=att m=dim k=qd
    norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    matmul w=wgate[L] w1=wup[L] in=xn out=gu k=dim
    swiglu in=gu in2=up out=gu m=ff k=ff ldy=2*ff
    into_x 2, xn, matmul w=wdown[L] in=gu m=dim k=ff
    after_layer
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=head|emb in=xn out=logits m=vocab k=dim
  scale in=logits out=logits c=lscale k=vocab
  argmax in=logits m=vocab k=vocab
end

endfamily
