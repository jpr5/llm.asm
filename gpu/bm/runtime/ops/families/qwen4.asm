; ============================================================================
; runtime/ops/families/qwen4.asm - Qwen4 (qwen4exp) as a graph program: four
; hyper-connection streams around every token mixer and mixture of experts,
; Gated DeltaNet (a sigmoid output gate) in three layers of four, gated full
; attention in the fourth, the PLE n-gram table at the first PLE layer, the
; experts as Qwen3.5 MoE's. After llama.cpp's src/models/qwen4exp.cpp. The
; PLE table comes in a second GGUF (tie-metal --ple FILE). The nextn (MTP)
; layer is the draft block ("if DRAFT" below; docs/QWEN4.md "Drafting"), run
; by a runtime that drafts (sm86) and by nobody else; after vLLM's
; models/qwen4_exp (Apache-2.0). The full-attention layers attend to the QSA indexer's
; top blocks and the incomplete tail (all cells while the context is at most
; indexer.top_k tokens).
; The macros of runtime/ops/opg.inc write it as the op runtime's program
; bytes (docs/GPU-OPS.md). Metal (docs/METAL.md) and sm86 in fast mode
; (docs/GPU-OPS.md "Qwen4 on sm86"). Family 2: the sm86 pack's Qwen3.5 rows
; serve its token mixers, attention and experts. The ldx= / ldz= keys give
; a row stride where an op reads part of a wider row (Metal knows each
; activation's).
; ============================================================================
%include "opg.inc"

%include "../../../../shared/modules.inc"
family qwen4 2
arch qwen4exp
tokenizer qwen35
weights gguf
flags 1
shortname "Qwen4"

u32 dim     = meta(@embedding_length)
u32 nlayer  = meta(@block_count) - meta_or(@nextn_predict_layers, 0)
u32 interval = meta_or(@full_attention_interval, 4)
u32 nh      = meta(@attention.head_count)
u32 nkv     = meta(@attention.head_count_kv)
u32 hd      = meta(@attention.key_length)
u32 rot     = meta(@rope.dimension_count)
f32 theta   = metaf(@rope.freq_base)
f32 eps     = metaf(@attention.layer_norm_rms_epsilon)
u32 hk      = meta(@ssm.group_count)
u32 hv      = meta(@ssm.time_step_rank)
u32 nexp    = meta(@expert_count)
u32 nused   = meta(@expert_used_count)
u32 eff     = meta(@expert_feed_forward_length)
u32 sff     = meta_or(@expert_shared_feed_forward_length, eff)
u32 hc      = meta(@hyper_connection.count)
u32 lr      = meta(@hyper_connection.low_rank)
u32 pn      = meta(@ple.ngram_size)
u32 pper    = meta(@ple.heads_per_ngram)
u32 pkern   = meta(@ple.conv_kernel)
u32 peos    = meta(@ple.eos_token_id)
u32 pd      = meta(@embedding_length_per_layer_input)
u32 kd      = hk * 128
u32 vd      = hv * 128
u32 convd   = 2 * kd + vd
u32 qd      = nh * hd
u32 kvd     = nkv * hd
u32 hdim    = hc * dim
u32 nfull   = nlayer / interval
u32 ple_w   = (pn - 1) * pper * pd
u32 nih     = meta(@attention.indexer.head_count)
u32 ikd     = meta(@attention.indexer.key_length)
u32 itop    = meta(@attention.indexer.top_k)
u32 kpool   = 4                   ; attention.compress_ratios (an array): 4 in every QSA layer
u32 dense   = itop + kpool - 1    ; as many positions are all attended: a context of no more needs no indexer
scratch max(max(hdim, lr), max(max(vd, qd), max(sff, eff)))   ; the widest row that a matrix reads

; KV in the full-attention layers (FP16, or f32 in exact mode: docs/EXACT.md
; "Attention"), beside the weights (and the PLE table) and the engine's
; activations and states
u32 kvb     = 2 + 2 * EXACT

context cap=min(max(meta_or(@context_length,65536)/64*64,64),65536) per_pos=nfull*2*kvb*kvd+(MAXSEQ > dense ? nfull*(ikd+ikd/4)*4 : 0)+DRAFT*8*kvd reserve=WTS+1073741824

tensor  emb       "token_embd.weight"  types q8_0 q4_k q5_k q6_k  shape k=dim m=count("tokenizer.ggml.tokens")
tensor  head      "output.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=rows(emb)
tensor  ohn       "output_hc_norm.weight"  types f32  shape k=hdim
tensor  ohd       "output_hc_down.weight"  types q8_0 q4_k q5_k q6_k  shape k=hdim m=lr
tensor  ohu       "output_hc_up.weight"  types q8_0 q4_k q5_k q6_k  shape k=lr m=hdim
tensor  ptab      "per_layer_token_embd.weight"  types iq4_nl  shape k=pd m=rows(ptab)
ltensor han       "blk.%d.hc_attn_norm.weight"  types f32  shape k=hdim
ltensor hai       "blk.%d.hc_attn_down_inject.weight"  types q8_0 q4_k q5_k q6_k  shape k=hdim m=lr + hc
ltensor hau       "blk.%d.hc_attn_up.weight"  types q8_0 q4_k q5_k q6_k  shape k=lr m=hdim
ltensor hfn       "blk.%d.hc_ffn_norm.weight"  types f32  shape k=hdim
ltensor hfi       "blk.%d.hc_ffn_down_inject.weight"  types q8_0 q4_k q5_k q6_k  shape k=hdim m=lr + hc
ltensor hfu       "blk.%d.hc_ffn_up.weight"  types q8_0 q4_k q5_k q6_k  shape k=lr m=hdim
ltensor wqkvz     "blk.%d.attn_qkv_gate.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=convd + vd
ltensor wba       "blk.%d.ssm_beta_alpha.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=2 * hv
ltensor conv      "blk.%d.ssm_conv1d.weight" optional  types f32  shape k=4 m=convd
ltensor ssm_a     "blk.%d.ssm_a" optional  types f32  shape k=hv
ltensor dt_bias   "blk.%d.ssm_dt.bias" optional  types f32  shape k=hv
ltensor ssm_norm  "blk.%d.ssm_norm.weight" optional  types f32  shape k=128
ltensor ssm_out   "blk.%d.ssm_out.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=vd m=dim
ltensor wq        "blk.%d.attn_q.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=2 * qd
ltensor wk        "blk.%d.attn_k.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=kvd
ltensor wv        "blk.%d.attn_v.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=dim m=kvd
ltensor q_norm    "blk.%d.attn_q_norm.weight" optional  types f32  shape k=hd
ltensor k_norm    "blk.%d.attn_k_norm.weight" optional  types f32  shape k=hd
ltensor wo        "blk.%d.attn_output.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=qd m=dim
ltensor wrouter   "blk.%d.ffn_gate_inp.weight"  types f32  shape k=dim m=nexp
ltensor wge       "blk.%d.ffn_gate_exps.weight"  types q8_0 q4_k q5_k q6_k iq4_xs  shape k=dim m=nexp * eff
ltensor wue       "blk.%d.ffn_up_exps.weight"  types q8_0 q4_k q5_k q6_k iq4_xs  shape k=dim m=nexp * eff
ltensor wde       "blk.%d.ffn_down_exps.weight"  types q8_0 q4_k q5_k q6_k  shape k=eff m=nexp * dim
ltensor wgs       "blk.%d.ffn_gate_shexp.weight"  types q8_0 q4_k q5_k q6_k  shape k=dim m=sff
ltensor wus       "blk.%d.ffn_up_shexp.weight"  types q8_0 q4_k q5_k q6_k  shape k=dim m=sff
ltensor wds       "blk.%d.ffn_down_shexp.weight"  types q8_0 q4_k q5_k q6_k  shape k=sff m=dim
ltensor wsg       "blk.%d.ffn_gate_inp_shexp.weight"  types f32  shape k=dim
ltensor pkey      "blk.%d.ple_key.weight" optional  types bf16 q8_0 q4_k q5_k q6_k  shape k=dim m=hdim
ltensor pval      "blk.%d.ple_value.weight" optional  types bf16 q8_0 q4_k q5_k q6_k  shape k=dim m=dim
ltensor pnk       "blk.%d.ple_norm_key.weight" optional  types f32  shape k=hdim
ltensor pnq       "blk.%d.ple_norm_query.weight" optional  types f32  shape k=hdim
ltensor pnc       "blk.%d.ple_norm_conv.weight" optional  types f32  shape k=hdim
ltensor pconv     "blk.%d.ple_conv1d.weight" optional  types f16  shape k=pkern m=hdim
ltensor iqp       "blk.%d.indexer.q_proj.weight" optional  types bf16 q8_0 q4_k q5_k q6_k  shape k=dim m=nih * ikd
ltensor ikp       "blk.%d.indexer.k_proj.weight" optional  types bf16 q8_0 q4_k q5_k q6_k  shape k=dim m=ikd
ltensor iqn       "blk.%d.indexer.q_norm.weight" optional  types f32  shape k=ikd
ltensor ikn       "blk.%d.indexer.k_norm.weight" optional  types f32  shape k=ikd
; the draft block's own: [embedding | stream] -> stream, the two norms, its head's mixer
ltensor ehp       "blk.%d.nextn.eh_proj.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=2 * dim m=dim
ltensor enw       "blk.%d.nextn.enorm.weight" optional  types f32  shape k=dim
ltensor hnw       "blk.%d.nextn.hnorm.weight" optional  types f32  shape k=hdim
ltensor mhn       "blk.%d.nextn.hc_head_norm.weight" optional  types f32  shape k=hdim
ltensor mhd       "blk.%d.nextn.hc_head_down.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=hdim m=lr
ltensor mhu       "blk.%d.nextn.hc_head_up.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=lr m=hdim

; what the kernels and the buffers below take
check nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd <= 256 && dim <= 32768 && qd <= 32768 && \
      rot > 0 && rot <= hd && rot % 2 == 0 && interval > 0 && hk > 0 && hv % hk == 0 && hv > 0 && \
      hv <= 64 && nused > 0 && nused <= 16 && nused <= nexp && nexp <= 512 && eff > 0 && \
      eff <= 32768 && sff > 0 && sff <= 65536 && hc >= 2 && hc <= 8 && lr > 0 && lr <= 4096 && \
      pn >= 2 && pn <= 8 && pper > 0 && (pn - 1) * pper <= 32 && ple_w == dim && pkern == 4 && nih > 0 && nih <= 16 && \
      ikd > 0 && ikd <= 256 && itop > 0 && itop <= 65536 && rows(ptab) >= ends(@ple.head_offsets, @ple.head_vocab_sizes)

u32 vocab   = rows(emb)
u32 dshort  = min(vocab, 98304)   ; DRAFT 2: the draft block chooses among the vocabulary's first rows

act res    hdim rows              ; the hyper-connection streams (the first: the runtime hands them to the draft block)
act hn     hdim rows              ; their norms (PLE: its normed gated value)
act li     lr + hc rows           ; the low rank and the inject (PLE: its gates)
act lh     lr rows
act hg     max(hdim, 2 * hv) rows ; the streams' gates; the delta rule's
act x      dim rows               ; the mixed input
act qkvz   max(convd + vd, 2 * qd) rows ; q|k|v|z (DeltaNet), q|gate per head (attention)
view z     = qkvz + convd
act ba     2 * hv rows            ; beta | alpha
view al    = ba + hv
act q      max(kd, qd) rows
act k      max(kd, kvd) rows
act v      max(vd, kvd) rows
; the attention's scratch (a3): decode's striped form writes 32 records of hd +
; 8 floats a head and row, for up to 4 rows (not v: a decode step's is one row)
act asc    nh * 4 * 32 * (hd + 8)
act o      vd rows
act og     max(vd, qd) rows
act mo     dim rows               ; a block's output
act rt     2 * nused rows         ; routes: expert ids | weights
act eh     nused * eff rows       ; the experts' silu(gate) * up
act ed     nused * dim rows       ; a prompt's experts' outputs, grouped by expert
act mp     2 * nused + 4 rows     ; a prompt's expert map
act gu     2 * max(sff, hv) rows  ; the shared expert's gate | up
act sw     sff rows
act sg     dim rows               ; the shared expert's output
act pe     ple_w rows             ; the PLE rows of a token
act pk     hdim rows              ; PLE keys
act pv     dim rows               ; PLE value
act iq     nih * ikd rows         ; QSA: the indexer's queries
act ik     ikd rows               ; its raw keys
act isc    MAXSEQ / kpool rows    ; a row's block scores
act isl    itop / kpool + 4 rows  ; a row's kept blocks
act logits vocab
act ehi    DRAFT * 2 * hdim + 1 rows ; the draft block's [embedding | stream] rows

state cs   convd * 12 when L < nlayer && (L + 1) % interval != 0 zero
state ss   vd * 512 when L < nlayer && (L + 1) % interval != 0 zero
state kc   kvd * MAXSEQ * kvb when L < nlayer && (L + 1) % interval == 0
state vc   kvd * MAXSEQ * kvb when L < nlayer && (L + 1) % interval == 0
; (a layer with any of the PLE's tensors is one that needs all: a missing one is refused, not left out with the rest)
state ptk  16 when (has(pkey[L]) || has(pval[L]) || has(pnk[L]) || has(pnq[L]) || has(pnc[L]) || has(pconv[L])) zero
state pch  (pkern - 1) * pn * hdim * 4 when (has(pkey[L]) || has(pval[L]) || has(pnk[L]) || has(pnq[L]) || has(pnc[L]) || has(pconv[L])) zero
state ikr  MAXSEQ * ikd * 4 when L < nlayer && has(iqp[L])
; (whole groups of 64 cells: k_x_iscore reads so many at a time, the last of them too)
state ikq  (MAXSEQ / kpool + 63) / 64 * 64 * ikd * 4 when L < nlayer && has(iqp[L])
; the draft block's cache: f32 in both modes, as its kernels are exact mode's
state dkc  kvd * MAXSEQ * 4 when DRAFT && L == nlayer
state dvc  kvd * MAXSEQ * 4 when DRAFT && L == nlayer
rope  ra   angles theta=theta dims=rot

graph forward
  if DRAFT
    ; res: the streams after the last layer at a position; the token: the next one's.
    ; CHUNK: its key and value alone (a prompt's rows, a token that was drafted right)
    for L in nlayer + 1
      if L == nlayer
        embed w=emb out=x k=dim
        norm in=x out=mo weight=enw[L] eps=eps k=dim m=dim
        hc_pre in=res out=hn w=hnw[L] k=dim hc=hc eps=eps m=hdim   ; (a norm a stream: it guesses better than one over all four)
        hc_cat in=mo in2=hn out=ehi k=dim m=2 * hdim hc=hc
        matmul w=ehp[L] in=ehi out=res rows=hc * B
        hc_pre in=res out=hn w=han[L] k=dim hc=hc eps=eps m=hdim
        matmul w=hai[L] in=hn out=li
        hc_act in=li out=lh m=lr hc=hc ldx=lr + hc
        matmul w=hau[L] in=lh out=hg
        hc_mix in=hn in2=hg out=x k=dim hc=hc
        if !CHUNK
          matmul w=wq[L] in=x out=qkvz
        end
        matmul w=wk[L] in=x out=k
        matmul w=wv[L] in=x out=v
        rope_kv in=qkvz in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=dkc vcache=dvc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=rot kvstride=MAXSEQ*hd*4 eps=eps flags=27
        if !CHUNK
          attention in=q in2=qkvz a3=asc out=og kcache=dkc vcache=dvc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*4 flags=26
          matmul w=wo[L] in=og out=mo
          hc_add in=mo in2=li out=res k=dim hc=hc col=lr ldx=lr + hc
          hc_pre in=res out=hn w=hfn[L] k=dim hc=hc eps=eps m=hdim
          matmul w=hfi[L] in=hn out=li
          hc_act in=li out=lh m=lr hc=hc ldx=lr + hc
          matmul w=hfu[L] in=lh out=hg
          hc_mix in=hn in2=hg out=x k=dim hc=hc
          moe_route in=x out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
          moe_glu in=x in2=rt out=mo a3=eh a4=ed a5=mp w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp
          ffn_glu w=wgs[L] w1=wus[L] in=x out=sw a3=gu m=sff k=dim
          matmul w=wds[L] in=sw out=sg
          gate_add in=sg in2=x out=mo w=wsg[L] k=dim
          hc_add in=mo in2=li out=res k=dim hc=hc col=lr ldx=lr + hc
          hc_pre in=res out=hn w=mhn[L] k=dim hc=hc eps=eps m=hdim
          matmul w=mhd[L] in=hn out=li
          hc_act in=li out=lh m=lr hc=hc ldx=lr
          matmul w=mhu[L] in=lh out=hg
          hc_mix in=hn in2=hg out=x k=dim hc=hc
          matmul w=head|emb in=x out=logits m=(DRAFT == 2) ? dshort : vocab
          argmax in=logits a3=gu m=(DRAFT == 2) ? dshort : vocab k=vocab
        end
      end
    end
  else
  embed w=emb out=x k=dim
  hc_add in=x out=res k=dim hc=hc flags=1
  for L in nlayer
    if has(pkey[L]) || has(pval[L]) || has(pnk[L]) || has(pnq[L]) || has(pnc[L]) || has(pconv[L])
      ple_rows w=ptab out=pe state=ptk n=pn per=pper eos=peos k=pd m=ple_w
      matmul w=pkey[L] in=pe out=pk
      matmul w=pval[L] in=pe out=pv
      ple_mix in=pk in2=pv a3=res out=res a4=hn a5=li w=pnk[L] w1=pnq[L] w2=pnc[L] conv=pconv[L] state=pch hc=hc eps=eps n=pn kern=pkern k=dim m=hdim
    end
    hc_pre in=res out=hn w=han[L] k=dim hc=hc eps=eps m=hdim
    matmul w=hai[L] in=hn out=li
    hc_act in=li out=lh m=lr hc=hc ldx=lr + hc
    matmul w=hau[L] in=lh out=hg
    hc_mix in=hn in2=hg out=x k=dim hc=hc
    if (L + 1) % interval != 0
      if serves(lane)                         ; (two branches side by side, as qwen35moe.asm)
        lane m=3
        matmul w=wqkvz[L] in=x out=qkvz
        conv_l2 in=qkvz out=q in2=k a3=v w=conv[L] state=cs nqk=hk nv=hv dk=128 dv=128 eps=eps m=convd ldx=convd + vd
        lane m=4
        matmul w=wba[L] in=x out=ba a3=gu    ; a3: a hint that a pack may keep these rows f32 (exact mode)
        lane m=0
      else
        matmul w=wqkvz[L] in=x out=qkvz
        matmul w=wba[L] in=x out=ba a3=gu    ; a3: a hint that a pack may keep these rows f32 (exact mode)
        conv_l2 in=qkvz out=q in2=k a3=v w=conv[L] state=cs nqk=hk nv=hv dk=128 dv=128 eps=eps m=convd ldx=convd + vd
      end
      delta in=q in2=k a3=v a4=al a5=ba a6=hg out=o w=ssm_a[L] w2=dt_bias[L] state=ss nqk=hk nv=hv dk=128 dv=128 m=vd
      gated_norm in=o in2=z out=og w=ssm_norm[L] eps=eps hdim=128 m=vd flags=1 ldz=convd + vd
      matmul w=ssm_out[L] in=og out=mo
    else
      matmul w=wq[L] in=x out=qkvz
      matmul w=wk[L] in=x out=k
      matmul w=wv[L] in=x out=v
      ; (a file without one of the indexer's four isn't whole, also for a context that needs none)
      if MAXSEQ > dense || !(has(iqp[L]) && has(ikp[L]) && has(iqn[L]) && has(ikn[L]))
      matmul w=iqp[L] in=x out=iq
      matmul w=ikp[L] in=x out=ik
      qsa_index in=iq in2=ik out=isl a3=isc w=iqn[L] w1=ikn[L] raw=ikr pool=ikq nh=nih hd=ikd top=itop kpool=kpool eps=eps rot=rot theta=theta m=itop / kpool + 4
      end
      rope_kv in=qkvz in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=kc vcache=vc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=rot kvstride=MAXSEQ*hd*kvb eps=eps flags=27
      if MAXSEQ > dense
      attention in=q in2=qkvz a3=asc a4=isl out=og kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb flags=26 kpool=kpool
      else
      attention in=q in2=qkvz a3=asc out=og kcache=kc vcache=vc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb flags=26
      end
      matmul w=wo[L] in=og out=mo
    end
%if STEERING
    if STEER / 4 % 2                          ; a steering file at this layer (steer.inc): the mixer's output, before the streams get it,
      steer in=mo out=mo k=dim place=3
    end
%endif
    hc_add in=mo in2=li out=res k=dim hc=hc col=lr ldx=lr + hc
    hc_pre in=res out=hn w=hfn[L] k=dim hc=hc eps=eps m=hdim
    matmul w=hfi[L] in=hn out=li
    hc_act in=li out=lh m=lr hc=hc ldx=lr + hc
    matmul w=hfu[L] in=lh out=hg
    hc_mix in=hn in2=hg out=x k=dim hc=hc
    if serves(lane)
      lane m=3
    end
    moe_route in=x out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
    moe_glu in=x in2=rt out=mo a3=eh a4=ed a5=mp w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp
    if serves(lane)
      lane m=4
    end
    ffn_glu w=wgs[L] w1=wus[L] in=x out=sw a3=gu m=sff k=dim
    matmul w=wds[L] in=sw out=sg
    if serves(lane)
      lane m=0
    end
    gate_add in=sg in2=x out=mo w=wsg[L] k=dim
%if STEERING
    if STEER / 2 % 2                          ; the experts',
      steer in=mo out=mo k=dim place=2
    end
%endif
    hc_add in=mo in2=li out=res k=dim hc=hc col=lr ldx=lr + hc
%if STEERING
    if STEER % 2                              ; and the streams after the layer
      steer in=res out=res k=dim rows=hc * B place=1 copies=hc
    end
%endif
  end
  end
end

graph head
  hc_pre in=res out=hn w=ohn k=dim hc=hc eps=eps m=hdim flags=1
  matmul w=ohd in=hn out=li
  hc_act in=li out=lh m=lr hc=hc ldx=lr + hc
  matmul w=ohu in=lh out=hg
  hc_mix in=hn in2=hg out=x k=dim hc=hc
  matmul w=head|emb in=x out=logits
  argmax in=logits a3=gu m=vocab k=vocab
end

endfamily
