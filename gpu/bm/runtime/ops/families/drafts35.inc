; ============================================================================
; runtime/ops/families/drafts35.inc - the guessing layer (MTP block) of a Qwen3.5 file, dense or a mixture, as the draft
; block of runtime/ops/draft.inc; after vLLM's models/qwen3_5_mtp.py (Apache-2.0).  For programs whose stream is `x`:
; the last layer's output at a position, before the final norm.
;
;   e = norm(embedding(the next position's token), enorm)       h = norm(norm(x, output_norm), hnorm)
;   x = eh_proj [e | h]         x = a layer that attends, over its own keys and values
;   scores = output matrix (norm(x, shared_head_norm))
;
; A further guess reads what came out of the block: with output_norm too, where the maker has shared_head_norm.  The two are
; nearly multiples of each other, and hnorm takes the multiple out: the second guess was right as often (49.1% and 50.0% of
; 192 tokens of a story).
; CHUNK: its key and value alone (a prompt's rows, a token that was drafted right)
; ============================================================================
%ifnmacro DRAFT35_TENSORS 0
%macro DRAFT35_TENSORS 0
ltensor ehp       "blk.%d.nextn.eh_proj.weight" optional  types q8_0 q4_k q5_k q6_k  shape k=2 * dim m=dim
ltensor enw       "blk.%d.nextn.enorm.weight" optional  types f32  shape k=dim
ltensor hnw       "blk.%d.nextn.hnorm.weight" optional  types f32  shape k=dim
ltensor shn       "blk.%d.nextn.shared_head_norm.weight" optional  types f32  shape k=dim
%endmacro

%macro DRAFT35_ACTS 0
act en     DRAFT * dim + 1 rows       ; the draft block's embedding, normed; its stream's first norm; its [embedding | stream]
act dn     DRAFT * dim + 1 rows
act ehi    DRAFT * 2 * dim + 1 rows
%endmacro

; its cache: f32 in both modes, as its kernels are exact mode's
%macro DRAFT35_STATES 0
state dkc  kvd * MAXSEQ * 4 when DRAFT && L == nlayer
state dvc  kvd * MAXSEQ * 4 when DRAFT && L == nlayer
%endmacro

; up to and with its attention
%macro DRAFT35_ATTENTION 0
        embed w=emb out=xn k=dim
        norm in=xn out=en weight=enw[L] eps=eps k=dim
        norm in=x out=dn weight=out_norm eps=eps k=dim
        norm in=dn out=xn weight=hnw[L] eps=eps k=dim
        hc_cat in=en in2=xn out=ehi k=dim m=2 * dim hc=1
        matmul w=ehp[L] in=ehi out=x
        norm in=x out=xn weight=attn_norm[L] eps=eps k=dim
        if !CHUNK
          matmul w=wq[L] in=xn out=qkv
        end
        matmul w=wk[L] in=xn out=k
        matmul w=wv[L] in=xn out=v
        rope_kv in=qkv in2=k a3=v out=q qnorm=q_norm[L] knorm=k_norm[L] kcache=dkc vcache=dvc cos=ra sin=ra nh=nh nkv=nkv hdim=hd rot=rot kvstride=MAXSEQ*hd*4 eps=eps flags=27
        if !CHUNK
          attention in=q in2=qkv a3=asc out=og kcache=dkc vcache=dvc nh=nh nkv=nkv hdim=hd kvstride=MAXSEQ*hd*4 flags=26
          matmul w=wo[L] in=og out=x add=1
          norm in=x out=xn weight=post_norm[L] eps=eps k=dim
        end
%endmacro

; behind its FFN
%macro DRAFT35_HEAD 0
          norm in=x out=og weight=shn[L] eps=eps k=dim
          matmul w=head|emb in=og out=logits m=(DRAFT == 2) ? dshort : vocab
          argmax in=logits a3=gu m=(DRAFT == 2) ? dshort : vocab k=vocab
%endmacro
%endif
