; ============================================================================
; runtime/ops/families/graniteh.asm - IBM Granite 4.0-H without experts
; (general.architecture granitehybrid: h-micro, h-1b, h-350m) as a graph
; program: a layer is a Mamba-2 mixer (docs/EXACT.md "Mamba-2") or attention
; without a position encoding, then the dense FFN. Granite's four scales as
; granite.asm has them (the residual stream y = x / rs); the mixer's own norm
; keeps the file's epsilon. ssm_in's rows are padded to a multiple of 64, and
; the dense kernels' RoPE turns by the angle 0 (nemotronh.asm).
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

family graniteh 1
arch granitehybrid
tokenizer dense
weights pack
flags 0
shortname "Granite"
requires meta(@ssm.conv_kernel) == 4 && meta_or(@rope.scaling.finetuned, 0) == 0 && meta_or(@expert_count, 0) == 0

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = metamax(@attention.head_count_kv)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 ff     = meta(@feed_forward_length)
f32 rs     = metaf(@residual_scale)
f32 feps   = metaf(@attention.layer_norm_rms_epsilon)
f32 eps    = fdiv64(metaf(@attention.layer_norm_rms_epsilon), rs, rs)
f32 escale = fdiv64(metaf(@embedding_scale), rs, 1.0)
f32 lscale = fdiv64(1.0, metaf(@logit_scale), 1.0)
f32 scale  = metaf(@attention.scale)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd

u32 inner  = meta(@ssm.inner_size)
u32 sn     = meta(@ssm.state_size)
u32 sg     = meta(@ssm.group_count)
u32 sh     = meta(@ssm.time_step_rank)
u32 sp     = inner / sh
u32 conv   = inner + 2 * sg * sn
; ssm_in's outputs: z, the conv's input [X | B | C], the steps, and the padding
u32 pw     = (inner + conv + sh + 63) / 64 * 64
u32 sbytes = sh * ((sp + 31) / 32) * sn * 128
scratch max(max(dim, qd), max(ff, inner))

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,2048),32768) per_pos=metasum(@attention.head_count_kv)*hd*2*kvb+8*hd reserve=WTS+(7*ff+3*dim+3*qkvd+2*pw+2*conv+4*inner)*2048+nlayer*(sbytes+12*conv)+402653184

tensor  emb      "token_embd.weight"  types q8_0 q4_k q6_k  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor ssm_in   "blk.%d.ssm_in.weight" optional  types q8_0 q4_k q5_k q6_k perm pad to=64  shape k=dim m=inner + conv + sh
ltensor taps     "blk.%d.ssm_conv1d.weight" optional  types f32  shape k=4 m=conv
ltensor cbias    "blk.%d.ssm_conv1d.bias" optional  types f32  shape k=conv
ltensor dtbias   "blk.%d.ssm_dt.bias" optional  types f32  shape k=sh
ltensor ssm_a    "blk.%d.ssm_a" optional  types f32  shape k=(cols(ssm_a[L]) == 1) ? 1 : sh m=(cols(ssm_a[L]) == 1) ? sh : 1
ltensor ssm_d    "blk.%d.ssm_d" optional  types f32  shape k=(cols(ssm_d[L]) == 1) ? 1 : sh m=(cols(ssm_d[L]) == 1) ? sh : 1
ltensor snorm    "blk.%d.ssm_norm.weight" optional  types f32  shape k=inner / sg m=sg
ltensor ssm_out  "blk.%d.ssm_out.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=inner m=dim
ltensor wq       "blk.%d.attn_q.weight" optional  types q8_0 q4_k q6_k  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight" optional  types q8_0 q4_k q6_k  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight" optional  types q8_0 q4_k q6_k  shape k=dim m=kvd
ltensor wo       "blk.%d.attn_output.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=qd m=dim
ltensor wgate    "blk.%d.ffn_gate.weight"  types q8_0 q4_k q6_k  shape k=dim m=ff
ltensor wup      "blk.%d.ffn_up.weight"  types q8_0 q4_k q6_k  shape k=dim m=ff
ltensor wdown    "blk.%d.ffn_down.weight"  types q8_0 q4_k q6_k  shape k=ff m=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q8_0 q4_k q6_k  shape k=dim m=rows(emb)

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && hd <= 256 && qd <= 32768 && dim <= 32768 && ff > 0 && \
      ff <= 65536 && inner > 0 && inner <= 32768 && sg > 0 && inner % sg == 0 && sh > 0 && inner % sh == 0 && sh % sg == 0 && \
      sn > 0 && sn <= 1024 && conv <= 65536

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows
act att    qd rows
act gu     2 * ff rows
view up    = gu + ff
act pr     pw rows                ; ssm_in's outputs
act cx     conv rows              ; the conv's [X | B | C]
act sy     inner rows             ; the heads' outputs
act sz     inner rows             ; gated and normed
act st     2 * sh rows            ; the steps and decays
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb when has(wq[L])
state vc   nkv * MAXSEQ * hd * kvb when has(wq[L])
state cs   conv * 12 when has(ssm_in[L]) zero
state ss   sbytes when has(ssm_in[L]) zero
rope  rp   static theta=1.0 dims=hd rot=0

graph forward
  embed w=emb out=x k=dim
  scale in=x out=x c=escale k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    if has(ssm_in[L])
      matmul w=ssm_in[L] in=xn out=pr k=dim
      conv_ssm w=taps[L] w1=cbias[L] in=pr out=cx state=cs ldx=pw col=inner m=conv
      ssm_scan w=ssm_a[L] w1=dtbias[L] w2=ssm_d[L] in=cx in2=pr out=sy a3=st state=ss nh=sh hdim=sp n=sn groups=sg ldz=pw col=inner+conv m=conv
      ssm_norm in=pr in2=sy out=sz weight=snorm[L] eps=feps hdim=inner/sg ldx=pw m=inner
      into_x 3, xn, matmul w=ssm_out[L] in=sz m=dim k=inner
    else
      matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
      rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=EXACT ? 34 : 2
      attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd
      into_x 3, xn, matmul w=wo[L] in=att m=dim k=qd
    end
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
