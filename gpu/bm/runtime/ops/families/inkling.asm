; ============================================================================
; runtime/ops/families/inkling.asm - Inkling 2 (GGUF inkling2_loop) as a graph
; program (docs/EXACT.md "Inkling 2"): layers ls .. le - 1 run np times with the
; same weights, each time with caches and convolution states of their own (the
; visits), from the output of the layer before ls; a later pass takes in what the
; one before it left (the messages, res_ctl). Every block looks back at the normed
; ends of earlier groups of bs layers (res_mix). No RoPE: a bias by distance. The
; experts: NVFP4 or Q8_0 rows, gate and up in one matrix; one KV cache a visit,
; f32 in both modes.
; ============================================================================
%include "opg.inc"

family inkling 1
arch inkling2_loop
tokenizer dense
weights pack
flags 0
shortname "Inkling 2"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = metamax(@attention.head_count)
u32 nkv    = metamax(@attention.head_count_kv)
u32 hd     = meta(@attention.key_length)
u32 win    = meta(@attention.sliding_window)
; bit L: layer L has the window
u32 swa    = meta(@attention.sliding_window_pattern)
u32 nrel   = meta(@attention.relative_length)
u32 ext    = meta(@attention.relative_extent)
f32 clip   = metaf(@attention.qk_clip)
f32 rclip  = metaf(@attention.relative_clip)
f32 alpha  = metaf(@attention.log_scale_alpha)
u32 floor  = meta(@attention.log_scale_floor)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 eps1   = 0.000001
u32 nexp   = meta(@expert_count)
u32 nused  = meta(@expert_used_count)
u32 eff    = meta(@expert_feed_forward_length)
f32 ws     = metaf(@expert_weights_scale)
f32 beta   = metaf(@activation.situ_beta)
f32 beta2  = metaf(@activation.situ_linear_beta)
f32 scap   = metaf(@final_logit_softcapping)
; the loop: layers ls .. le - 1, np times; visits le .. lend - 1 are the later passes'
u32 ls     = meta(@loop.start)
u32 le     = meta(@loop.end)
u32 np     = meta(@loop.count)
u32 rank   = meta(@loop.gate_rank)
u32 nloop  = le - ls
u32 lend   = ls + np * nloop
u32 nvis   = nlayer + (np - 1) * nloop
; a group of bs layers begins with a new sum: before layer L, (L + bs - 1) / bs ended
u32 bs     = meta(@attn_res.block_size)
u32 nbs    = (ls + bs - 1) / bs
u32 nbe    = (le + bs - 1) / bs
u32 slots  = (nlayer + bs - 1) / bs + 1
u32 padded = meta(@vocab_size)
u32 vocab  = meta(@vocab_size_unpadded)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 rd     = nh * nrel
f32 scale  = 1.0 / sqrt(hd)
f32 c5     = 1.0 / sqrt(5)
f32 c9     = 1.0 / sqrt(9)
; an expert's rows in the scratch: gate | up, then down's output
u32 slot   = max(2 * eff, dim)
scratch max(max(dim, qd), eff)

visits count=nvis layer=V < le ? V : (V < lend ? ls + (V - ls) % nloop : V - (np - 1) * nloop)

context cap=min(meta_or(@context_length,4096),65536) per_pos=4 cache=8*kvd*(((swa >> L) % 2) ? ring(win) : MAXSEQ) reserve=WTS+(nused*slot+(17+2*slots)*dim+2*rank+3*qd+2*kvd+rd)*8192+536870912

tensor  emb      "token_embd.weight"  types q8_0  shape k=dim m=padded
tensor  en       "token_embd_norm.weight"  types f32  shape k=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  oq       "output_res_query.weight"  types f32  shape k=dim
tensor  head     "output.weight"  types q8_0  shape k=dim m=padded
ltensor fn       "blk.%d.ffn_norm.weight"  types f32  shape k=dim
; a sliding layer's one norm and query, a full layer's three
ltensor an       "blk.%d.attn_norm.weight" optional  types f32  shape k=dim
ltensor qn       "blk.%d.attn_q_inp_norm.weight" optional  types f32  shape k=dim
ltensor kn       "blk.%d.attn_k_inp_norm.weight" optional  types f32  shape k=dim
ltensor vn       "blk.%d.attn_v_inp_norm.weight" optional  types f32  shape k=dim
ltensor aq       "blk.%d.attn_res_query.weight" optional  types f32  shape k=dim m=((swa >> L) % 2) ? 1 : 3
ltensor fq       "blk.%d.ffn_res_query.weight"  types f32  shape k=dim
ltensor wq       "blk.%d.attn_q.weight"  types q8_0  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight"  types q8_0  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight"  types q8_0  shape k=dim m=kvd
ltensor wr       "blk.%d.attn_rel.weight"  types q8_0  shape k=dim m=rd
ltensor wg       "blk.%d.attn_gate.weight"  types q8_0  shape k=dim m=qd
ltensor wo       "blk.%d.attn_output.weight"  types q8_0  shape k=qd m=dim
ltensor qc       "blk.%d.attn_q_clip.weight"  types f32  shape k=hd m=nh
ltensor rc       "blk.%d.attn_rel_clip.weight"  types f32  shape k=nrel m=nh
ltensor tab      "blk.%d.attn_rel_bias.weight"  types f32  shape k=nrel m=((swa >> L) % 2) ? win : ext
ltensor snk      "blk.%d.attn_sink_proj.weight"  types f32 bf16 perm floats  shape k=dim m=nh
ltensor ck       "blk.%d.attn_k_conv.weight"  types f32  shape k=4 m=kvd
ltensor cv       "blk.%d.attn_v_conv.weight"  types f32  shape k=4 m=kvd
ltensor co       "blk.%d.attn_post_conv.weight"  types f32  shape k=4 m=dim
ltensor cf       "blk.%d.ffn_post_conv.weight"  types f32  shape k=4 m=dim
ltensor tk       "blk.%d.attn_k_conv_proj.weight" optional  types f32 bf16 perm floats  shape k=dim m=4 * nkv
ltensor tv       "blk.%d.attn_v_conv_proj.weight" optional  types f32 bf16 perm floats  shape k=dim m=4 * nkv
; what the loop's layers have
ltensor lq       "blk.%d.loop_msg_query.weight" optional  types f32  shape k=dim m=4
ltensor qdn      "blk.%d.loop_q_ctrl_down.weight" optional  types f32  shape k=2 * dim m=rank
ltensor qfo      "blk.%d.loop_q_ctrl_forget.weight" optional  types f32  shape k=rank m=dim
ltensor qga      "blk.%d.loop_q_ctrl_gain.weight" optional  types f32  shape k=rank m=dim
ltensor kdn      "blk.%d.loop_k_ctrl_down.weight" optional  types f32  shape k=2 * dim m=rank
ltensor kfo      "blk.%d.loop_k_ctrl_forget.weight" optional  types f32  shape k=rank m=dim
ltensor kga      "blk.%d.loop_k_ctrl_gain.weight" optional  types f32  shape k=rank m=dim
ltensor vdn      "blk.%d.loop_v_ctrl_down.weight" optional  types f32  shape k=2 * dim m=rank
ltensor vfo      "blk.%d.loop_v_ctrl_forget.weight" optional  types f32  shape k=rank m=dim
ltensor vga      "blk.%d.loop_v_ctrl_gain.weight" optional  types f32  shape k=rank m=dim
ltensor fdn      "blk.%d.loop_ffn_ctrl_down.weight" optional  types f32  shape k=2 * dim m=rank
ltensor ffo      "blk.%d.loop_ffn_ctrl_forget.weight" optional  types f32  shape k=rank m=dim
ltensor fga      "blk.%d.loop_ffn_ctrl_gain.weight" optional  types f32  shape k=rank m=dim
ltensor wrouter  "blk.%d.ffn_gate_inp.weight"  types f32  shape k=dim m=nexp
ltensor brouter  "blk.%d.exp_probs_b.bias"  types f32  shape k=nexp
ltensor wgu      "blk.%d.ffn_gate_up_exps.weight"  types nvfp4 q8_0 q5_k perm experts  shape k=dim m=2 * nexp * eff
ltensor wde      "blk.%d.ffn_down_exps.weight"  types nvfp4 q8_0  shape k=eff m=nexp * dim
ltensor sgu      "blk.%d.ffn_gate_up_exps.scale" optional  types f32  shape k=nexp
ltensor sde      "blk.%d.ffn_down_exps.scale" optional  types f32  shape k=nexp

; what the kernels and the buffers below take: the loop between groups, one shape of
; heads for all layers, a bit of swa for each, the first layer a sliding one
check meta_or(@attention.key_length_swa, hd) == hd && meta_or(@attention.value_length, hd) == hd && meta_or(@attention.value_length_swa, hd) == hd && \
      meta_or(@shortconv.l_cache, 4) == 4 && meta_or(@loop.varying, 0) == 0 && \
      dim > 0 && dim <= 8192 && dim % 256 == 0 && hd == 128 && nkv > 0 && nh % nkv == 0 && nh / nkv <= 8 && nh <= 64 && nh % 8 == 0 && nkv % 2 == 0 && nrel == 16 && \
      metasum(@attention.head_count) == nh * nlayer && metasum(@attention.head_count_kv) == nkv * nlayer && \
      nlayer <= 64 && count(@attention.sliding_window_pattern) == nlayer && swa % 2 == 1 && win > 0 && win <= 32768 && ext > 0 && \
      bs > 0 && np > 0 && np <= 16 && ls > 0 && ls < le && le <= nlayer && ls % bs == 0 && le % bs == 0 && nvis <= 128 && slots <= 32 && \
      rank > 0 && rank <= 256 && rank % 16 == 0 && floor > 0 && clip > 0.0 && rclip > 0.0 && scap > 0.0 && beta > 0.0 && beta2 > 0.0 && \
      vocab == count("tokenizer.ggml.tokens") && vocab > 0 && vocab <= padded && meta_or(@rope.dimension_count, 0) == 0 && nused > 0 && nused <= 16 && nused <= nexp && nexp <= 256 && \
      nexp % 8 == 0 && eff > 0 && eff <= 4096 && eff % 64 == 0

act x      dim rows
act px     dim rows               ; the later passes' start
act o      dim rows
act bk     slots * dim rows       ; the states: the groups' normed ends, the current one's
act ba     slots * dim rows       ; the pass before's
act hq     dim rows               ; what q, k and v are made of, and the experts' input
act hk     dim rows
act hv     dim rows
act mq     dim rows               ; the messages
act mk     dim rows
act mv     dim rows
act mf     dim rows
act hs     dim rows               ; what q is made of in a later pass
act xn     dim rows
act xq     dim rows
act cu     rank rows               ; res_ctl's low-rank rows, k's and v's, and q's
act cs     rank rows
act q      qd rows
act g      qd rows
act att    qd rows
act r      rd rows
act sn     nh rows
act tp     4 * nkv rows
act k0     kvd rows
act k1     kvd rows
act rt     2 * nused rows         ; routes: expert ids | weights
act ed     nused * slot rows      ; a chunk's experts' rows, by slot
act logits vocab

; (a sliding layer's cache is a ring: opg.inc)
state kc   4 * kvd * (((swa >> L) % 2) ? ring(win) : MAXSEQ)
state vc   4 * kvd * (((swa >> L) % 2) ? ring(win) : MAXSEQ)
; the convolutions' last three rows
state sk   12 * kvd zero
state sv   12 * kvd zero
state so   12 * dim zero
state sf   12 * dim zero
rope  tau  logscale theta=alpha dims=floor

graph forward
  embed w=emb out=o k=dim
  norm in=o out=x weight=en eps=eps k=dim m=dim
  for L in nvis
    if V == ls
      scale in=x out=px c=1.0 k=dim
    end
    if V >= le && V < lend && L == ls         ; a later pass: from the first one's start
      res_mix in=x in2=bk first=nbe n=1 slots=slots eps=eps1 k=dim
      scale in=bk out=ba c=1.0 k=slots*dim
      scale in=px out=x c=1.0 k=dim
    end
    ; ---- attention's inputs: a mix of the states (layer 0: the row itself)
    if L == 0
      res_mix in=x in2=bk first=0 n=1 slots=slots eps=eps1 k=dim
      scale in=x out=hq c=1.0 k=dim
    else
      if (swa >> L) % 2
        res_mix in=x in2=bk out=hq w=aq[L] first=0 n=(L+bs-1)/bs+1 slots=slots eps=eps1
      else
        res_mix in=x in2=bk out=hq a3=hk a4=hv w=aq[L] first=0 n=(L+bs-1)/bs+1 slots=slots eps=eps1
      end
    end
    if V >= le && V < lend
      res_mix in2=ba out=mq a3=mk a4=mv a5=mf w=lq[L] first=nbs+1 n=nbe-nbs slots=slots eps=eps1
    end
    ; ---- two branches that need nothing of each other: k and v, and q with the bias's factors, the
    ; sinks and the gate (fast mode's chunks have one int8 scratch: no branches there)
    lane m=(CHUNK && !EXACT) ? 0 : 1
    if V >= le && V < lend
      if (swa >> L) % 2
        res_ctl in=hq in2=mk out=hk a3=cu w=kdn[L] w1=kfo[L] w2=kga[L] eps=eps1
        res_ctl in=hq in2=mv out=hv a3=cu w=vdn[L] w1=vfo[L] w2=vga[L] eps=eps1
      else
        res_ctl in=hk in2=mk out=hk a3=cu w=kdn[L] w1=kfo[L] w2=kga[L] eps=eps1
        res_ctl in=hv in2=mv out=hv a3=cu w=vdn[L] w1=vfo[L] w2=vga[L] eps=eps1
      end
    end
    ; ---- k and v into the visit's caches (what reads a norm as floats, the sinks and the taps,
    ; before the matrices: fast mode's quantized rows come from them)
    if (swa >> L) % 2
      if V >= le && V < lend
        norm in=hk out=xn weight=an[L] eps=eps k=dim m=dim
      else
        norm in=hq out=xn weight=an[L] eps=eps k=dim m=dim
      end
      matmul w=wk[L] in=xn out=k0 m=kvd k=dim
      conv_res in=k0 out=k1 w=ck[L] state=sk c=c5
      heads in=k1 cache=kc nh=nkv hdim=hd ring=ring(win) max=clip
      if V >= le && V < lend
        norm in=hv out=xn weight=an[L] eps=eps k=dim m=dim
      end
      matmul w=wv[L] in=xn out=k0 m=kvd k=dim
      conv_res in=k0 out=k1 w=cv[L] state=sv c=c5
      heads in=k1 cache=vc nh=nkv hdim=hd ring=ring(win) eps=eps1
    else
      norm in=hk out=xn weight=kn[L] eps=eps k=dim m=dim
      matmul w=tk[L] in=xn out=tp
      matmul w=wk[L] in=xn out=k0 m=kvd k=dim
      conv_res in=k0 in2=tp out=k1 w=ck[L] state=sk c=c9 hdim=hd
      heads in=k1 cache=kc nh=nkv hdim=hd ring=MAXSEQ max=clip
      norm in=hv out=xn weight=vn[L] eps=eps k=dim m=dim
      matmul w=tv[L] in=xn out=tp
      matmul w=wv[L] in=xn out=k0 m=kvd k=dim
      conv_res in=k0 in2=tp out=k1 w=cv[L] state=sv c=c9 hdim=hd
      heads in=k1 cache=vc nh=nkv hdim=hd ring=MAXSEQ eps=eps1
    end
    ; ---- q, the bias's factors, the gate
    lane m=(CHUNK && !EXACT) ? 0 : 2
    if V >= le && V < lend
      res_ctl in=hq in2=mq out=hs a3=cs w=qdn[L] w1=qfo[L] w2=qga[L] eps=eps1
      if (swa >> L) % 2
        norm in=hs out=xq weight=an[L] eps=eps k=dim m=dim
      else
        norm in=hs out=xq weight=qn[L] eps=eps k=dim m=dim
      end
    else
      if (swa >> L) % 2
        norm in=hq out=xq weight=an[L] eps=eps k=dim m=dim
      else
        norm in=hq out=xq weight=qn[L] eps=eps k=dim m=dim
      end
    end
    matmul w=snk[L] in=xq out=sn
    matmul w=wq[L] in=xq out=q m=qd k=dim
    matmul w=wr[L] in=xq out=r m=rd k=dim
    matmul w=wg[L] in=xq out=g m=qd k=dim
    if (swa >> L) % 2
      heads in=q out=q scale=qc[L] nh=nh hdim=hd max=clip
      heads in=r out=r scale=rc[L] nh=nh hdim=nrel max=rclip
      lane m=0
      attn_rel in=q in2=sn a3=r out=att w=tab[L] kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=ring(win)*hd*4 scale=scale window=win ring=ring(win)
    else
      heads in=q out=q scale=qc[L] tau=tau nh=nh hdim=hd max=clip
      heads in=r out=r scale=rc[L] tau=tau nh=nh hdim=nrel max=rclip
      lane m=0
      attn_rel in=q in2=sn a3=r out=att w=tab[L] kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*4 scale=scale ring=MAXSEQ
    end
    sgate in=att in2=g out=att m=qd k=qd
    matmul w=wo[L] in=att out=o m=dim k=qd
    conv_res in=o out=x w=co[L] state=so c=c5 add=(L%bs!=0)
    ; ---- the experts
    res_mix in=x in2=bk out=hq w=fq[L] first=0 n=L/bs+2 slots=slots eps=eps1
    if V >= le && V < lend
      res_ctl in=hq in2=mf out=hq a3=cu w=fdn[L] w1=ffo[L] w2=fga[L] eps=eps1
    end
    norm in=hq out=xn weight=fn[L] eps=eps k=dim m=dim
    ; flags: over their sum (1) + 1e-20 (8), sigmoids (2); gate and up in one (4)
    if has(sde[L])
      moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=11 bias=brouter[L] scale=ws ds=sde[L]
    else
      moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=11 bias=brouter[L] scale=ws
    end
    if has(sgu[L])
      moe_glu in=xn in2=rt out=o a4=ed w=wgu[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp flags=4 act=4 gs=sgu[L] beta=beta beta2=beta2
    else
      moe_glu in=xn in2=rt out=o a4=ed w=wgu[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp flags=4 act=4 beta=beta beta2=beta2
    end
    conv_res in=o out=x w=cf[L] state=sf c=c5 add=1
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
    last_row in=bk out=bk k=slots*dim
  end
  res_mix in=x in2=bk out=hq w=oq first=0 n=slots slots=slots eps=eps1
  norm in=hq out=xn weight=out_norm eps=eps k=dim m=dim
  matmul w=head in=xn out=logits m=vocab k=dim
  softcap in=logits out=logits c=scap k=vocab
  argmax in=logits m=vocab k=vocab
end

endfamily
