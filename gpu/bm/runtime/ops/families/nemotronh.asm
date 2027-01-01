; ============================================================================
; runtime/ops/families/nemotronh.asm - Nemotron 3 Nano's 4B and files of its
; shape (general.architecture nemotron_h) as a graph program: each layer is one
; block, a Mamba-2 mixer, attention without a position encoding, or up,
; relu(x)^2 and down (docs/EXACT.md "Mamba-2"). Which it is, the layer's
; tensors say. With NM_MOE (nemotronmoe.asm) nemotron_h_moe, whose FFN is a
; mixture of experts beside a shared one (docs/EXACT.md "Nemotron's experts").
;
; Its matrices with rows of the model's width (3136, no multiple of 256) are
; Q5_0 in a Q4_K_M file: the pack holds them as Q8_0 rows, as the CPU engines
; do. ssm_in's rows are padded to a multiple of 128 (the GEMMs' tile). The
; dense kernels rotate q and k: by the angle 0 here (rot=0). Its kernels are
; the dense family's (family id 1) and mamba_rows.inc's.
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

%ifdef NM_MOE
family nemotronmoe 1
arch nemotron_h_moe
%else
family nemotronh 1
arch nemotron_h
%endif
tokenizer dense
weights pack
flags 0
shortname "Nemotron"
%ifdef NM_MOE
; (files name no gating function: it is the sigmoid)
requires meta(@ssm.conv_kernel) == 4 && meta_or(@rope.scaling.finetuned, 0) == 0 && \
         meta_or(@expert_gating_func, 2) == 2 && meta(@expert_count) <= 256
%else
requires meta(@ssm.conv_kernel) == 4 && meta_or(@rope.scaling.finetuned, 0) == 0 && meta_or(@expert_count, 0) == 0
%endif

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count) - meta_or(@nextn_predict_layers, 0)     ; (a layer for drafts behind them, bartowski's 3.5 Lightning: not run, as on the CPUs)
u32 nh     = meta(@attention.head_count)
u32 nkv    = metamax(@attention.head_count_kv)
u32 hd     = meta_or(@attention.key_length, dim / nh)
%ifdef NM_MOE
u32 ff     = meta(@expert_shared_feed_forward_length)
u32 eff    = meta(@expert_feed_forward_length)
u32 nexp   = meta(@expert_count)
u32 nused  = meta(@expert_used_count)
u32 ews    = meta_or(@expert_weights_norm, 0) != 0
f32 ewsc   = metaf_or(@expert_weights_scale, 1.0)
; a slot of the experts' scratch: up's rows, then down's
u32 slot   = max(eff, dim)
u32 xres   = nused * slot + 2 * nused + dim
%else
u32 ff     = metamax(@feed_forward_length)
u32 xres   = 0
u32 eff    = 0
%endif
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 scale  = 1.0 / sqrt(hd)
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
u32 pw     = (inner + conv + sh + 127) / 128 * 128
u32 sbytes = sh * ((sp + 31) / 32) * sn * 128
scratch max(max(dim, qd), max(max(ff, eff), inner))

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,2048),32768) per_pos=metasum(@attention.head_count_kv)*hd*2*kvb+8*hd reserve=WTS+(xres+5*ff+3*dim+3*qkvd+2*pw+2*conv+4*inner)*2048+nlayer*(sbytes+12*conv)+402653184

tensor  emb      "token_embd.weight"  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ssm_in   "blk.%d.ssm_in.weight" optional  types q5_0 q5_1 q8_0 q4_k q5_k q6_k perm pad to=128  shape k=dim m=inner + conv + sh
ltensor taps     "blk.%d.ssm_conv1d.weight" optional  types f32  shape k=4 m=conv
ltensor cbias    "blk.%d.ssm_conv1d.bias" optional  types f32  shape k=conv
ltensor dtbias   "blk.%d.ssm_dt.bias" optional  types f32  shape k=sh
ltensor ssm_a    "blk.%d.ssm_a" optional  types f32  shape k=(cols(ssm_a[L]) == 1) ? 1 : sh m=(cols(ssm_a[L]) == 1) ? sh : 1
ltensor ssm_d    "blk.%d.ssm_d" optional  types f32  shape k=(cols(ssm_d[L]) == 1) ? 1 : sh m=(cols(ssm_d[L]) == 1) ? sh : 1
ltensor snorm    "blk.%d.ssm_norm.weight" optional  types f32  shape k=inner / sg m=sg
ltensor ssm_out  "blk.%d.ssm_out.weight" optional  types q5_0 q5_1 q8_0 q4_k q5_k q6_k  shape k=inner m=dim
ltensor wq       "blk.%d.attn_q.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=kvd
ltensor wo       "blk.%d.attn_output.weight" optional  types q5_0 q5_1 q8_0 q4_k q5_k q6_k  shape k=qd m=dim
ltensor wup      "blk.%d.ffn_up.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=ff
ltensor wdown    "blk.%d.ffn_down.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=ff m=dim
%ifdef NM_MOE
ltensor wrouter  "blk.%d.ffn_gate_inp.weight" optional  types f32  shape k=dim m=nexp
ltensor choice   "blk.%d.exp_probs_b.bias" optional  types f32  shape k=nexp
ltensor wue      "blk.%d.ffn_up_exps.weight" optional  types q4_0 q5_0 q5_1 q8_0  shape k=dim m=eff * nexp
ltensor wde      "blk.%d.ffn_down_exps.weight" optional  types q4_0 q5_0 q5_1 q8_0  shape k=eff m=dim * nexp
ltensor wus      "blk.%d.ffn_up_shexp.weight" optional  types q5_0 q5_1 q8_0 metal_too(q4_k q5_k q6_k)  shape k=dim m=ff
ltensor wds      "blk.%d.ffn_down_shexp.weight" optional  types q5_0 q5_1 q8_0 metal_too(q4_k q5_k q6_k)  shape k=ff m=dim
%endif
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q5_0 q5_1 q8_0 q4_k q6_k  shape k=dim m=rows(emb)

; what the kernels and the buffers below take
%ifdef NM_MOE
u32 xok    = nused > 0 && nused <= 16 && nused <= nexp && nexp <= 256 && eff > 0 && eff <= 32768
%else
u32 xok    = 1
%endif
check xok && nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && hd <= 256 && qd <= 32768 && dim <= 32768 && ff > 0 && \
      ff <= 65536 && inner > 0 && inner <= 32768 && sg > 0 && inner % sg == 0 && sh > 0 && inner % sh == 0 && sh % sg == 0 && \
      sn > 0 && sn <= 1024 && conv <= 65536

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows
act att    qd rows
act gu     ff rows
act pr     pw rows                ; ssm_in's outputs
act cx     conv rows              ; the conv's [X | B | C]
act sy     inner rows             ; the heads' outputs
act sz     inner rows             ; gated and normed
act st     2 * sh rows            ; the steps and decays
%ifdef NM_MOE
act rt     2 * nused rows         ; routes: expert ids | weights
act ed     nused * slot rows      ; a chunk's experts' rows, by slot
act eo     dim rows               ; the experts' sum
%ifdef METAL
act eh     nused * eff rows       ; the experts' relu(up)^2
act mp     2 * nused + 4 rows     ; a prompt's expert map (entries by expert, tiles)
%endif
%endif
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb when has(wq[L])
state vc   nkv * MAXSEQ * hd * kvb when has(wq[L])
state cs   conv * 12 when has(ssm_in[L]) zero
state ss   sbytes when has(ssm_in[L]) zero
rope  rp   static theta=1.0 dims=hd rot=0

; qnorm / knorm: no q / k norm (flags), but the dense kernels read 128 floats
; there all the same: any f32 vector of the layer
graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    if has(ssm_in[L])
      matmul w=ssm_in[L] in=xn out=pr k=dim metal_too(xcv=3)   ; (the mixer reads Q6_K rows as Q8_0 ones in every graph: docs/EXACT.md's table)
      conv_ssm w=taps[L] w1=cbias[L] in=pr out=cx state=cs ldx=pw col=inner m=conv
      ssm_scan w=ssm_a[L] w1=dtbias[L] w2=ssm_d[L] in=cx in2=pr out=sy a3=st state=ss nh=sh hdim=sp n=sn groups=sg ldz=pw col=inner+conv m=conv
      ssm_norm in=pr in2=sy out=sz weight=snorm[L] eps=eps hdim=inner/sg ldx=pw m=inner
      into_x 3, xn, matmul w=ssm_out[L] in=sz m=dim k=inner metal_too(xcv=3)
    else
      if has(wq[L])
        matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
        rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=EXACT ? 34 : 2
        attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd
        into_x 3, xn, matmul w=wo[L] in=att m=dim k=qd
      else
%ifdef NM_MOE
        moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=2+ews bias=choice[L] scale=ewsc
%ifdef METAL                                    ; (fast mode adds both sums to x where they are made)
%if STEERING
        if EXACT || STEER / 2 % 2
%else
        if EXACT
%endif
%elif STEERING
        if CHUNK || STEER / 2 % 2               ; (steered: the experts' sum has to be there on its own)
%else
        if CHUNK
%endif
          moe_glu in=xn in2=rt out=eo metal_too(a3=eh) a4=ed metal_too(a5=mp) w=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp act=3
          matmul w=wus[L] in=xn out=gu k=dim
          relu2 in=gu out=gu k=ff m=ff
          matmul w=wds[L] in=gu out=eo add=1 m=dim k=ff
%if STEERING
          if STEER / 2 % 2
            steer in=eo out=x add=1 k=dim place=2
          else
            addto in=eo out=x k=dim
          end
%else
          addto in=eo out=x k=dim
%endif
%ifdef METAL
        else
          moe_glu in=xn in2=rt out=x a3=eh a4=ed a5=mp add=1 w=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp act=3
          matmul w=wus[L] in=xn out=gu k=dim
          relu2 in=gu out=gu k=ff m=ff
          matmul w=wds[L] in=gu out=x add=1 m=dim k=ff
        end
%else
        else
          ; the same steps in fewer launches: relu2 with the experts' own, both sums in one
          matmul w=wus[L] in=xn out=gu k=dim
          moe_glu in=xn in2=rt out=gu a4=ed w=wue[L] w2=wde[L] m=eff k=dim ldy=ff used=nused nexp=nexp act=3 sum=2
          matmul w=wds[L] in=gu out=eo m=dim k=ff
          addto in=eo in2=rt a3=ed out=x m=nused k=dim
        end
%endif
%else
        matmul w=wup[L] in=xn out=gu k=dim
        relu2 in=gu out=gu k=ff m=ff
        into_x 2, xn, matmul w=wdown[L] in=gu m=dim k=ff
%endif
      end
    end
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
