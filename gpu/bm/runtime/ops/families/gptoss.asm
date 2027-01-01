; ============================================================================
; runtime/ops/families/gptoss.asm - OpenAI's gpt-oss (GGUF gpt-oss:
; gpt-oss-20b) as a graph program: attention with biases on q, k, v and on its
; output, a sink a head, and a sliding window on every second layer, the first
; among them; a mixture of experts in every layer (a router with a bias, the
; top k weighted by the softmax of their logits) whose rows are MXFP4 and
; whose gate, up and down have biases; an untied output matrix. RoPE's YaRN
; scaling comes from the file (prog.asm rope_yarn). docs/EXACT.md "gpt-oss".
; ============================================================================
%include "opg.inc"
%include "families/steered.inc"

family gptoss 1
arch "gpt-oss"
tokenizer dense
weights pack
flags 0
shortname "gpt-oss"

u32 dim    = meta(@embedding_length)
u32 nlayer = meta(@block_count)
u32 nh     = meta(@attention.head_count)
u32 nkv    = meta_or(@attention.head_count_kv, nh)
u32 hd     = meta_or(@attention.key_length, dim / nh)
u32 win    = min(meta(@attention.sliding_window), 1 << 20)     ; (longer than any context: the kernels count with 32 bits and a sign)
f32 eps    = metaf(@attention.layer_norm_rms_epsilon)
f32 theta  = metaf_or(@rope.freq_base, 10000.0)
u32 nexp   = meta(@expert_count)
u32 nused  = meta(@expert_used_count)
u32 eff    = meta(@expert_feed_forward_length)
u32 qd     = nh * hd
u32 kvd    = nkv * hd
u32 qkvd   = qd + 2 * kvd
f32 scale  = 1.0 / sqrt(hd)
; an expert's rows in the scratch: gate | up, then down's output
u32 slot   = max(2 * eff, dim)
scratch max(max(dim, qd), eff)

; the KV cache: FP16, or f32 in exact mode (docs/EXACT.md "Attention")
u32 kvb    = 2 + 2 * EXACT

context cap=min(meta_or(@context_length,4096),65536) per_pos=nlayer*kvd*2*kvb+1024 reserve=WTS+(nused*slot+3*dim+qd+qkvd)*2048+536870912

tensor  emb      "token_embd.weight"  types q8_0  shape k=dim m=count("tokenizer.ggml.tokens")
ltensor in_norm  "blk.%d.attn_norm.weight"  types f32  shape k=dim
ltensor ffn_norm "blk.%d.ffn_norm.weight" optional  types f32  shape k=dim
ltensor pa_norm  "blk.%d.post_attention_norm.weight" optional  types f32  shape k=dim    ; its name in some files
ltensor bq       "blk.%d.attn_q.bias"  types f32  shape k=qd
ltensor bk       "blk.%d.attn_k.bias"  types f32  shape k=kvd
ltensor bv       "blk.%d.attn_v.bias"  types f32  shape k=kvd
ltensor bo       "blk.%d.attn_output.bias"  types f32  shape k=dim
ltensor snk      "blk.%d.attn_sinks.weight"  types f32  shape k=nh
ltensor wq       "blk.%d.attn_q.weight"  types q8_0  shape k=dim m=qd
ltensor wk       "blk.%d.attn_k.weight"  types q8_0  shape k=dim m=kvd
ltensor wv       "blk.%d.attn_v.weight"  types q8_0  shape k=dim m=kvd
ltensor wo       "blk.%d.attn_output.weight"  types q8_0  shape k=qd m=dim
ltensor wrouter  "blk.%d.ffn_gate_inp.weight"  types f32  shape k=dim m=nexp
ltensor brouter  "blk.%d.ffn_gate_inp.bias"  types f32  shape k=nexp
ltensor wge      "blk.%d.ffn_gate_exps.weight"  types mxfp4 q8_0  shape k=dim m=nexp * eff
ltensor wue      "blk.%d.ffn_up_exps.weight"  types mxfp4 q8_0  shape k=dim m=nexp * eff
ltensor wde      "blk.%d.ffn_down_exps.weight"  types mxfp4 q8_0  shape k=eff m=nexp * dim
ltensor bge      "blk.%d.ffn_gate_exps.bias"  types f32  shape k=eff m=nexp
ltensor bue      "blk.%d.ffn_up_exps.bias"  types f32  shape k=eff m=nexp
ltensor bde      "blk.%d.ffn_down_exps.bias"  types f32  shape k=dim m=nexp
tensor  out_norm "output_norm.weight"  types f32  shape k=dim
tensor  head     "output.weight" optional  types q8_0  shape k=dim m=rows(emb)

; what the kernels and the buffers below take
check meta_or(@attention.value_length, hd) == hd && \
      nh > 0 && nkv > 0 && nh % nkv == 0 && hd > 0 && hd % 2 == 0 && dim <= 32768 && hd <= 256 && \
      qd <= 32768 && win > 0 && nused > 0 && nused <= 16 && nused <= nexp && nexp <= 512 && eff > 0 && \
      eff <= 32768

u32 vocab  = rows(emb)

act x      dim rows
act xn     dim rows
act qkv    qkvd rows
act att    qd rows
act ao     dim rows               ; attention's output before its bias
act rt     2 * nused rows         ; routes: expert ids | weights
act ed     nused * slot rows      ; a chunk's experts' rows, by slot
%ifdef METAL                      ; (scripts/metal/build.sh: what its grouped experts and exact mode take)
act eh     nused * eff rows       ; the experts' gated rows
act mp     2 * nused + 4 rows     ; a prompt's expert map
%endif
act logits vocab

state kc   nkv * MAXSEQ * hd * kvb
state vc   nkv * MAXSEQ * hd * kvb
rope  rp   static theta=theta dims=hd

graph forward
  embed w=emb out=x k=dim
  for L in nlayer
    norm in=x out=xn weight=in_norm[L] eps=eps k=dim m=dim
    matmul w=wq[L] w1=wk[L] w2=wv[L] in=xn out=qkv k=dim ldy=qkvd
    ; flags: FP16 KV (fast), the biases
    rope_kv in=qkv out=qkv qnorm=in_norm[L] knorm=in_norm[L] bq=bq[L] bk=bk[L] bv=bv[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=6
    attention in=qkv out=att qnorm=in_norm[L] knorm=in_norm[L] kcache=kc vcache=vc cos=rp sin=rp nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*kvb scale=scale eps=eps flags=2 k=qd window=(L % 2) ? 0 : win sink=snk[L]
    matmul w=wo[L] in=att out=ao m=dim k=qd
    into_x 3, xn, add_bias in=ao w=bo[L] k=dim
    norm in=x out=xn weight=ffn_norm[L]|pa_norm eps=eps k=dim m=dim
    moe_route in=xn out=rt w=wrouter[L] m=nexp k=dim used=nused flags=1 bias=brouter[L]
%ifdef METAL
    into_x 2, ao, moe_glu in=xn in2=rt a3=eh a4=ed a5=mp w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp act=1 bg=bge[L] bu=bue[L] bd=bde[L]
%else
    into_x 2, ao, moe_glu in=xn in2=rt a4=ed w=wge[L] w1=wue[L] w2=wde[L] m=eff k=dim used=nused nexp=nexp act=1 bg=bge[L] bu=bue[L] bd=bde[L]
%endif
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
