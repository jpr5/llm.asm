; ============================================================================
; runtime/ops/families/gemma4.asm - Gemma 4's text models (E2B, E4B, 12B, 31B,
; 26B-A4B: general.architecture gemma4) as a graph program, as the CPU engines'
; shared/gemma.inc and aarch64/gemma.inc run them (docs/EXACT.md "Gemma 4"):
; the embedding times sqrt(dim); layers of two kinds, sliding-window ones
; (heads of key_length_swa, their own KV heads and RoPE base) and global ones
; (heads of key_length, RoPE frequencies divided by rope_freqs.weight, no
; attn_v: v is k before its norm and RoPE); an RMSNorm per head on q, k and v
; (v's without weights); attention scores without a scale; a norm on the
; attention's and the feed-forward's output before each residual add; a GELU
; gate; the layer's output scale; tied LM head; the logits through c tanh(z /
; c). The macros of runtime/ops/opg.inc write it as the op runtime's program
; bytes (docs/GPU-OPS.md). Its matrix products are the dense family's (family
; id 1); its own kernels: kernels/sm86/gemma_rows.inc.
;
; A layer's kind and KV heads are read off its q and k rows: nh heads, so a
; head is rows(wq) / nh wide, which is key_length_swa or key_length.
;
; The two kinds keep their caches apart (ks vs, kg vg). A global layer's holds
; every position. A sliding one's is a ring (ring(win), opg.inc): the window's
; positions and a prompt chunk's, position p in row p mod the ring's rows, which
; the kernels find from the caches' stride (gemma_args.inc gm_mask). Nothing
; goes back to an earlier position but to position 0 (lo_reset).
;
; 26B-A4B has experts beside the dense feed-forward: the router reads the
; residual stream through a norm of its own, the experts through another; the
; chosen ones' rows are summed in rank order, each times its expert's scale; the
; two outputs, each normed, are added before the last norm.
;
; E2B and E4B have per-layer inputs: 256 values a layer and token, made once from the
; embedding and a table's row (ple_in); at its end each layer adds what its gate lets of them
; through. Their last layers, 20 of 35 and 18 of 42, have a q alone and read the caches of the
; last sliding and the last global layer before them, which must be the two last ones there
; (kvof). What they compute for a prompt's earlier rows nothing reads, so they are in the head's
; graph, which runs for the last row alone.
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

; the widths of a layer's input that the kernels take
%ifdef METAL
%define PLE_OK (ple % 32 == 0)
%else
%define PLE_OK ple == 256
%endif

family gemma4 1
arch gemma4
tokenizer dense
weights pack
flags 0
shortname "Gemma4"

requires meta(@attention.key_length) != meta(@attention.key_length_swa)

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 hdg    = meta(@attention.key_length)
u32 hds    = meta(@attention.key_length_swa)
u32 win    = min(meta(@attention.sliding_window), 1 << 20)     ; (longer than any context: the kernels count with 32 bits and a sign)
u32 ff     = metamax(@feed_forward_length)     ; (E2B's shared layers may have another width)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 thetag = metaf(@rope.freq_base)
f32 thetas = metaf(@rope.freq_base_swa)
f32 scap   = metaf_or(@final_logit_softcapping, 0.0)
u32 qmax   = nh * max(hdg, hds)
; 26B-A4B's experts: the count (0: none), those a token takes, their width
u32 nexp   = meta_or(@expert_count, 0)
u32 nused  = meta_or(@expert_used_count, 0)
u32 eff    = nexp ? meta_or(@expert_feed_forward_length, 0) : 0     ; (without experts nothing below looks at it, and the scratch is as wide)
; E2B's and E4B's per-layer inputs, and the layers with caches of their own
u32 ple    = meta_or(@embedding_length_per_layer_input, 0)
u32 pk     = nlayer * ple
u32 nown   = nlayer - meta_or(@attention.shared_kv_layers, 0)
f32 prd    = 1.0 / sqrt(dim)
f32 peps   = eps / (prd * prd)
f32 pcw    = 1.0 / sqrt(2)
f32 pct    = sqrt(ple) / sqrt(2)
; the width of the layers with caches of their own (E2B: half the others'; one value for all: no sum)
u32 ffo    = (metasum(@feed_forward_length) > ff) ? (metasum(@feed_forward_length) - (nlayer - nown) * ff) / nown : ff
scratch max(max(dim, qmax), max(ff, max(eff, ple)))
; the rows that norm_mix's kernels take: up to 3,072 values, the 12B's, the 31B's
u32 mixes  = dim % 32 == 0 && (dim <= 3072 || nexp == 0 && (dim == 3840 || dim == 5376))

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

tensor  emb      "token_embd.weight"  types q4_k q6_k q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
tensor  pemb     "per_layer_token_embd.weight" optional  types q4_k metal_too(q5_k) q6_k q8_0  shape k=pk m=count("tokenizer.ggml.tokens")
tensor  pproj    "per_layer_model_proj.weight" optional  types bf16 q4_k q5_k q6_k q8_0  shape k=dim m=pk
tensor  pnorm    "per_layer_proj_norm.weight" optional  types f32  shape k=ple
tensor  ffs      "rope_freqs.weight"  types f32  shape k=hdg / 2
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor pa_norm  "blk.%d.post_attention_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight"  types f32  shape k=dim
ltensor pf_norm  "blk.%d.post_ffw_norm.weight"  types f32  shape k=dim
ltensor oscale   "blk.%d.layer_output_scale.weight"  types f32  shape k=1
ltensor wq       "blk.%d.attn_q.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=nh * ((rows(wq[L]) == nh * hds) ? hds : hdg)
ltensor wk       "blk.%d.attn_k.weight" optional  types q4_k q5_k q6_k q8_0  shape k=dim m=(rows(wk[L]) % ((rows(wq[L]) == nh * hds) ? hds : hdg) == 0 && rows(wk[L]) <= rows(wq[L]) && rows(wq[L]) % rows(wk[L]) == 0) ? rows(wk[L]) : 0
ltensor wv       "blk.%d.attn_v.weight" optional  types q4_k q5_k q6_k q8_0  shape k=dim m=rows(wk[L])
ltensor wo       "blk.%d.attn_output.weight"  types q4_k q5_k q6_k q8_0  shape k=rows(wq[L]) m=dim
ltensor q_norm   "blk.%d.attn_q_norm.weight"  types f32  shape k=((rows(wq[L]) == nh * hds) ? hds : hdg)
ltensor k_norm   "blk.%d.attn_k_norm.weight" optional  types f32  shape k=((rows(wq[L]) == nh * hds) ? hds : hdg)
ltensor wgate    "blk.%d.ffn_gate.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=(rows(wgate[L]) == ffo) ? ffo : ff
ltensor wup      "blk.%d.ffn_up.weight"  types q4_k q5_k q6_k q8_0  shape k=dim m=rows(wgate[L])
ltensor wdown    "blk.%d.ffn_down.weight"  types q4_k q5_k q6_k q8_0 q5_0 q5_1  shape k=rows(wgate[L]) m=dim
ltensor pgate    "blk.%d.inp_gate.weight" optional  types bf16 metal_too(f32) q4_k q5_k q6_k q8_0  shape k=dim m=ple
ltensor pout     "blk.%d.proj.weight" optional  types bf16 metal_too(f32) q4_k q5_k q6_k q8_0  shape k=ple m=dim
ltensor po_norm  "blk.%d.post_norm.weight" optional  types f32  shape k=dim
ltensor rscale   "blk.%d.ffn_gate_inp.scale" optional  types f32  shape k=dim
ltensor wrouter  "blk.%d.ffn_gate_inp.weight" optional  types f32  shape k=dim m=nexp
ltensor wgue     "blk.%d.ffn_gate_up_exps.weight" optional  types q4_k q5_k q6_k q8_0 perm experts  shape k=dim m=2 * eff * nexp
ltensor wde      "blk.%d.ffn_down_exps.weight" optional  types q8_0 q5_0 q5_1 metal_too(q4_k) perm experts  shape k=eff m=dim * nexp
ltensor dscale   "blk.%d.ffn_down_exps.scale" optional  types f32  shape k=nexp
ltensor p1_norm  "blk.%d.post_ffw_norm_1.weight" optional  types f32  shape k=dim
ltensor x_norm   "blk.%d.pre_ffw_norm_2.weight" optional  types f32  shape k=dim
ltensor p2_norm  "blk.%d.post_ffw_norm_2.weight" optional  types f32  shape k=dim
tensor  out_norm "output_norm.weight"  types f32  shape k=dim

; what the kernels and the buffers below take
check meta_or(@attention.value_length, hdg) == hdg && meta_or(@attention.value_length_swa, hds) == hds && \
      meta_or(@rope.dimension_count, hdg) == hdg && meta_or(@rope.dimension_count_swa, hds) == hds && \
      nh > 0 && hds > 0 && hds % 2 == 0 && hds <= 512 && hdg > 0 && hdg % 2 == 0 && hdg <= 512 && qmax <= 32768 && \
      dim <= 32768 && ff > 0 && ff <= 65536 && win > 0 && (nexp == 0 || nused > 0 && nused <= 16 && nused <= nexp && nexp <= 256 && \
      eff > 0 && eff <= 32768) && (ple == 0 || PLE_OK && nexp == 0 && nlayer <= 128) && \
      ffo > 0 && ffo <= ff && nown >= 1 && nown <= nlayer && (nown == nlayer || nown >= 2 && ple > 0)

u32 vocab  = rows(emb)

; (after the tensors: the KV rows are each layer's own)
context cap=min(meta_or(@context_length,2048),32768) per_pos=(hdg+hds)*4 cache=(L < nown) ? 2*rows(wk[L])*kvb*((rows(wq[L]) == nh * hds) ? ring(win) : MAXSEQ) : 0 reserve=WTS+(7*ff+7*dim+4*qmax+2*4*pk)*2048+402653184

; (xcv=: exact mode's rows on Metal, which reads the file in place: docs/EXACT.md's table.  A sliding-window layer's v of Q6_K
; beside Q4_K q and k, and ffn_down, are the file's rows while generating; the others Q8_0 rows, but for groups all of Q4_K)
act x      dim rows
act xn     dim rows
act y      dim rows
act yn     dim rows
act ye     dim rows                             ; (not y: that norm waits for its reader)
act xr     (nexp ? dim : 1) rows                ; norm_mix's: the router's rows, the experts'
act xe     (nexp ? dim : 1) rows
act qkv    3 * qmax rows
act att    qmax rows
act gu     2 * ff rows
view up    = gu + ff
view ups   = gu + ffo
act rt     max(2 * nused, 1) rows          ; routes: expert ids | weights
act ed     max(nused * max(2 * eff, dim), 1) rows   ; the experts' rows, by slot
%ifdef METAL
act eh     max(nused * eff, 1) rows             ; the experts' gated rows
act mp     2 * nused + 4 rows                   ; a prompt's expert map
%endif
act pe     max(pk, 1) rows                      ; the table's rows, then the layers' inputs
act pp     max(pk, 1) rows
act pg     max(ple, 1) rows
act logits vocab

state ks   rows(wk[L]) * ring(win) * kvb when L < nown && rows(wq[L]) == nh * hds
state vs   rows(wk[L]) * ring(win) * kvb when L < nown && rows(wq[L]) == nh * hds
state kg   rows(wk[L]) * MAXSEQ * kvb when L < nown && rows(wq[L]) != nh * hds
state vg   rows(wk[L]) * MAXSEQ * kvb when L < nown && rows(wq[L]) != nh * hds
rope  rs   static theta=thetas dims=hds
rope  rg   static theta=thetag dims=hdg freqs=ffs

; what the FFN adds, normed, and the layer's output scale: g4_ffn_out ROOM, IN
%macro g4_ffn_out 2
%if STEERING
    if STEER / 2 % 2
    steered_norm in=%2 out=%1 weight=pf_norm[L] eps=eps k=dim m=dim
    steer in=%1 out=x add=1 k=dim place=2 scale=oscale[L]
    else
    norm_add in=%2 out=x weight=pf_norm[L] eps=eps k=dim m=dim scale=oscale[L]
    end
%else
    norm_add in=%2 out=x weight=pf_norm[L] eps=eps k=dim m=dim scale=oscale[L]
%endif
%endmacro
; a layer from its attention's output on
%macro g4_layer 0
    matmul w=wo[L] in=att out=y m=dim metal_too(xcv=3)
    ; (norm_mix: the norms and sums between two products in one launch, the same values; not where what a block adds is steered)
%if STEERING
    if serves(norm_mix) && mixes && STEER < 2
%else
    if serves(norm_mix) && mixes
%endif
      if nexp
        norm_mix in=y a3=x wa=pa_norm[L] out=xn weight=ffn_norm[L] a4=xr wr=rscale[L] c=1.0/sqrt(dim) a5=xe we=x_norm[L] eps=eps k=dim m=dim
      else
        norm_mix in=y a3=x wa=pa_norm[L] out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
      end
    else
      norm_into_x 3, yn, in=y weight=pa_norm[L] eps=eps k=dim m=dim
      norm in=x out=xn weight=ffn_norm[L] eps=eps k=dim m=dim
    end
%ifndef METAL
    if serves(norm_mix) && mixes && STEER < 2 && nexp
      lane m=1                                  ; (needs nothing of lane 2, nor it of this)
    end
%endif
    matmul w=wgate[L] w1=wup[L] in=xn out=gu k=dim metal_too(xcv=(typeof(wgate[L]) == 12 && typeof(wup[L]) == 12) ? 1 : 7)
%ifdef METAL                                    ; (no lanes: calls that need nothing of each other run side by side as they come)
    if serves(norm_mix) && mixes && STEER < 2 && nexp
      moe_route in=xr out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
    end
%endif
    if rows(wgate[L]) == ff
      geglu in=gu in2=up out=gu m=rows(wgate[L]) k=rows(wgate[L]) ldy=2*rows(wgate[L])
    else
      geglu in=gu in2=ups out=gu m=ffo k=ffo ldy=2*ffo
    end
    matmul w=wdown[L] in=gu out=y m=dim k=rows(wgate[L]) metal_too(xcv=CHUNK ? 3 : 1)
%if STEERING
    if serves(norm_mix) && mixes && STEER < 2
%else
    if serves(norm_mix) && mixes
%endif
      if nexp
%ifndef METAL
        lane m=2
        moe_route in=xr out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
%endif
        moe_glu in=xe in2=rt out=ye metal_too(a3=eh) a4=ed metal_too(a5=mp) w=wgue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp flags=4 act=2 ds=dscale[L] sum=1
%ifndef METAL
        lane m=0
%endif
        norm_mix in=y in2=ye a3=x wa=p1_norm[L] wb=p2_norm[L] wf=pf_norm[L] scale=oscale[L] eps=eps k=dim m=dim
      else
        if ple
          norm_mix in=y a3=x wa=pf_norm[L] eps=eps k=dim m=dim
        else
          norm_mix in=y a3=x wa=pf_norm[L] scale=oscale[L] eps=eps k=dim m=dim
        end
      end
    else
    if nexp
%ifdef METAL                                    ; (its norm leaves what a product reads; the next step adds to f32 rows)
      norm_mul in=y out=yn weight=p1_norm[L] eps=eps c=1.0 k=dim m=dim
%else
      norm in=y out=yn weight=p1_norm[L] eps=eps k=dim m=dim
%endif
      norm_mul in=x out=xn weight=rscale[L] eps=eps c=1.0/sqrt(dim) k=dim m=dim
      moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1
      norm in=x out=xn weight=x_norm[L] eps=eps k=dim m=dim
      moe_glu in=xn in2=rt out=ye metal_too(a3=eh) a4=ed metal_too(a5=mp) w=wgue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp flags=4 act=2 ds=dscale[L] sum=1
      norm_add in=ye out=yn weight=p2_norm[L] eps=eps k=dim m=dim
      g4_ffn_out y, yn
    else
      if ple
        norm_into_x 2, yn, in=y weight=pf_norm[L] eps=eps k=dim m=dim
      else
        g4_ffn_out yn, y
      end
    end
    end
    if ple                                      ; x += N(W (gelu(W x) * the layer's inputs)), then the layer's scale
      matmul w=pgate[L] in=x out=pg m=ple k=dim metal_too(xcv=7)
      ple_gate in=pg in2=pe out=pg m=ple k=ple col=L*ple ldx=pk
      matmul w=pout[L] in=pg out=y m=dim k=ple metal_too(xcv=7)
      norm_add in=y out=x weight=po_norm[L] eps=eps k=dim m=dim scale=oscale[L]
    end
    after_layer
%endmacro

graph forward
  embed w=emb out=x k=dim metal_too(xcv=1)
  scale in=x out=x c=sqrt(dim) k=dim
  if ple
    embed w=pemb out=pe k=pk add=2             ; (add 2: exact mode's rows are Q8_0's, whatever the file has)
    matmul w=pproj in=x out=pp m=pk k=dim
    ple_in in=pp in2=pe out=pe weight=pnorm eps=peps c=pcw c2=pct n=ple k=pk
  end
  for L in nown
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    if has(wv[L])
      matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=rows(wq[L])+2*rows(wk[L]) metal_too(xcv=(typeof(wq[L]) != 12 || typeof(wk[L]) != 12) ? 7 : (typeof(wv[L]) == 12 ? 1 : ((rows(wq[L]) == nh * hds && typeof(wv[L]) == 14) ? 0 : 7)))
    else
      ; (no v: exact mode's rows leave its place empty; fast mode's are q | k alone,
      ; because the Q8_0 GEMMs write rows of M)
      matmul w=wq[L] w1=wk[L] in=xn out=qkv k=dim ldy=rows(wq[L])+(1+EXACT)*rows(wk[L]) metal_too(xcv=(typeof(wq[L]) == 12 && typeof(wk[L]) == 12) ? 1 : 7)
    end
    ; flags: q, k and v normed (1 + 64), v is k (128), FP16 KV (2, fast)
    if rows(wq[L]) == nh * hds
      rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=ks vcache=vs cos=rs sin=rs nh=nh nkv=rows(wk[L])/hds hdim=hds kvstride=ring(win)*hds*kvb scale=1.0 eps=eps flags=67+128*!has(wv[L]) window=win
      attention in=qkv out=att kcache=ks vcache=vs nh=nh nkv=rows(wk[L])/hds hdim=hds kvstride=ring(win)*hds*kvb scale=1.0 eps=eps flags=2+128*!has(wv[L]) k=nh*hds window=win
    else
      rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=k_norm[L] kcache=kg vcache=vg cos=rg sin=rg nh=nh nkv=rows(wk[L])/hdg hdim=hdg kvstride=MAXSEQ*hdg*kvb scale=1.0 eps=eps flags=67+128*!has(wv[L])
      attention in=qkv out=att kcache=kg vcache=vg nh=nh nkv=rows(wk[L])/hdg hdim=hdg kvstride=MAXSEQ*hdg*kvb scale=1.0 eps=eps flags=2+128*!has(wv[L]) k=nh*hdg
    end
    g4_layer
  end
end

graph head
  if CHUNK
    last_row in=x out=x k=dim
    if nown < nlayer
      last_row in=pe out=pe k=pk
    end
  end
  if nown < nlayer
    for L in nlayer
      if L >= nown                              ; (flags 256: q alone)
        norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
        matmul w=wq[L] in=xn out=qkv k=dim metal_too(xcv=3)
        if rows(wq[L]) == nh * hds
          rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=q_norm[L] kvof=nown-1 kcache=ks vcache=vs cos=rs sin=rs nh=nh nkv=has(wk[L]) ? rows(wk[L])/hds : metamax(@attention.head_count_kv) hdim=hds kvstride=ring(win)*hds*kvb scale=1.0 eps=eps flags=323 window=win
          attention in=qkv out=att kvof=nown-1 kcache=ks vcache=vs nh=nh nkv=has(wk[L]) ? rows(wk[L])/hds : metamax(@attention.head_count_kv) hdim=hds kvstride=ring(win)*hds*kvb scale=1.0 eps=eps flags=258 k=nh*hds window=win
        else
          rope_kv in=qkv out=qkv qnorm=q_norm[L] knorm=q_norm[L] kvof=nown kcache=kg vcache=vg cos=rg sin=rg nh=nh nkv=has(wk[L]) ? rows(wk[L])/hdg : metamax(@attention.head_count_kv) hdim=hdg kvstride=MAXSEQ*hdg*kvb scale=1.0 eps=eps flags=323
          attention in=qkv out=att kvof=nown kcache=kg vcache=vg nh=nh nkv=has(wk[L]) ? rows(wk[L])/hdg : metamax(@attention.head_count_kv) hdim=hdg kvstride=MAXSEQ*hdg*kvb scale=1.0 eps=eps flags=258 k=nh*hdg
        end
        g4_layer
      end
    end
  end
  norm in=x out=xn weight=out_norm eps=eps k=dim
  matmul w=emb in=xn out=logits m=vocab k=dim
  if scap > 0.0
    softcap in=logits out=logits c=scap k=vocab
  end
  argmax in=logits m=vocab k=vocab
end

endfamily
