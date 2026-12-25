; runtime/ops/tests/sample.asm - a program that is no model: the statement
; and expression forms of runtime/ops/opg.inc (tests/test_programs.sh)
%include "opg.inc"

family sample 7
arch llama "gpt-neox"
arch qwen3
tokenizer qwen35
weights gguf
flags 0x1f

u32 dim   = meta(@embedding_length)
u32 nh    = meta_or(@attention.head_count, dim >> 7)

tensor  emb      "token_embd.weight"  types q4_k q6_k q8_0 shape k=dim m=count("tokenizer.ggml.tokens")
ltensor nrm      "blk.%d.attn_norm.weight"  types f32 bf16 f16 shape k=(L % 2 == 0) ? dim : 2 * dim
ltensor wq       "blk.%d.attn_q.weight" optional shape m=nh * 128 k=dim
ltensor wk       "blk.%d.attn_k.weight" optional types q5_k perm partial hd=128 rot=64 rows=nh * 128 shape k=dim m=nh * 128
tensor  head     "output.weight" optional  types q4_k test q8_0 iq4_xs perm pairs hd=2 shape k=dim m=rows(emb)
check nh > 0 && dim % nh == 0 && rows(emb) >= ends(@a.first, "b.second") || count(@list) == 3

f32 eps   = metaf_or(@attention.layer_norm_rms_epsilon, 1e-6)
f32 theta = metaf(@rope.freq_base)
u32 hd    = dim / nh
u32 big   = 0xFFFFFFFF
u32 sel   = dim > 4096 ? 2 : nh % 3 == 0 ? 3 : 4
u32 lg    = !has(head) || (rows(emb) << 1) >= cols(emb) && CHUNK != 1
f32 fs    = 1.0 / sqrt(hd) * f32(sel) - 2. + 1.5E-2
u32 cmp   = theta > 1000.0
visits count=sel + 2 layer=V < 3 ? V : V - 2
u32 back  = u32(eps * 1e6) + min(max(dim, 7), nh) - (MAXSEQ - B)
f32 inf   = 3.4e38
context cap=max(meta_or(@context_length,4096),512) per_pos=dim*4 reserve=WTS+(hd<<20)

act x      dim rows
act q      nh * hd rows
act lo     rows(emb)
view qh    = q + hd
state kc   hd * MAXSEQ * 2 when L % 2 == 0
state cs   dim * 4 when (L + 1) % 4 != 0 zero
state rs   dim zero
rope  rp   static dims=hd theta=theta
rope  ra   angles theta=10000.0 dims=hd/2
rope  rl   logscale theta=0.5 dims=hd

graph head
  if B > 1 && has(wq[L]|wk)
    last_row in=x out=x k=dim
  end
  matmul w=head|emb in=x out=lo m=rows(emb) k=dim
  argmax in=lo m=rows(emb) k=rows(emb)
end

graph forward
  embed w=emb out=x k=dim
  for L in sel
    norm in=x out=x weight=nrm[L] eps=eps k=dim flags=1
    if has(wq[L])
      matmul in=x out=q w2=wk[L] w=wq[L] k=dim ldy=nh*hd add=(L % 2)
      rope_kv in=q in2=qh out=q qnorm=nrm[L] knorm=nrm[L] kcache=kc vcache=kc cos=rp sin=ra nh=nh nkv=nh hdim=hd kvstride=MAXSEQ*hd scale=fs eps=eps flags=27 rot=hd maxseq=MAXSEQ
    else
      for L in 2
        conv_l2 in=x out=q state=cs nqk=nh nv=nh dk=128 dv=128 eps=eps m=dim
      end
      delta in=q a4=x a5=qh out=q w=nrm[L] w2=nrm[L] state=rs nqk=nh nv=nh dk=128 dv=128
    end
    gated_norm in=q in2=x out=x w=nrm[L] eps=eps hdim=128 m=dim
    attention in=q out=x a3=qh kcache=kc vcache=kc nh=nh nkv=nh hdim=hd flags=26 window=(L % 2) ? 0 : 128
    swiglu in=x in2=q out=x m=dim k=dim ldy=2*dim a6=x a7=x
    ffn_glu w=wq[L] w1=wk[L] in=x out=q a3=x m=dim k=dim
  end
end

endfamily
