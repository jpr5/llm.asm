#!/bin/sh
# test_exact_prompts.sh [q35 | q35-27b | phi3 | dense | h64 | gemma | q3moe | q35moe | heads | q4 | gptoss | muse | mamba | nmoe | ink] -- exact mode's prompt logits from the op runtime's
# sm86 rows equal the CPU engine's, without a GPU: tieops (scripts/gpu/ops.sh)
# linked against the tracing NVRM with TRACE_DATA=1, each prompt's launches
# replayed on the SASS emulator (scripts/gpu/exact_prompts.sh --emu), on
# aarch64/tests/gen_gguf.py's synth-g4-mix.gguf (a Q4_K_M file's types: Q4_K,
# Q6_K attn_v / ffn_down, a tied Q6_K head), for the prompts the runtime
# treats apart:
#   1    a one-token call (the CPU engines read it with their prompt rows: a
#        layer's Q6_K matrices as the Q8_0 rows widened at load)
#   3    a few tokens (B < 8: the GEMVs on the prompt rows)
#   5:4  a one-token tail after a chunk of 4
#   9    a chunk with the GEMMs (B >= 8)
# q35: tests/exact/gpu/gen_fam_gguf.py's synth-q35-g4.gguf instead (the types
# of Unsloth's Qwen3.5-4B Q4_K_M: Q5_K qkv and ssm_out, Q8_0 alpha and beta),
# with a decode step after the three tokens. Its LM head's CTAs are 4 rows,
# not 8: the first 256 logits.
# q35-27b: synth-q35-27b.gguf (Qwen3.8-27B's shape: 6 query heads a KV head, a
# number of value heads that is no power of two, F32 and Q4_K alpha and beta, an
# untied head, an MTP block), and 20 tokens.
# phi3: synth-phi3-g4.gguf (Phi-4-mini's types: Q5_K attn_qkv, Q6_K ffn_down),
# with a decode step: the CPU engines keep a phi3 file's Q6_K matrices as Q8_0
# rows alone, so a generated token reads those too. And synth-phi3-o24.gguf, whose
# original context is 24 tokens: a prompt longer than that, and one that grows past it (LongRoPE).
# dense: the same families' files with heads of 128 (Llama's, Qwen2.5's and Granite's types): one token, three and a
# generated one, a tail, nine.
# h64: the three files with attention heads of 64: synth-ll-h64.gguf
# (Llama-3.2-1B's shape: four query heads a KV head) with three generated
# tokens, synth-gr-h64.gguf (granite, one query head a KV head) and
# synth-q2-h64.gguf (Qwen2.5-0.5B's Q8_0 file: three a KV head, biases, rows
# of 384 values) with two.
# q3moe: synth-q3moe-g4.gguf (Qwen3-30B-A3B's types: experts, Q4_K and Q6_K
# down rows): one token, a decode step, a one-token tail and, from 16 tokens
# on, the GEMMs by expert.
# q35moe: synth-q35moe-g4.gguf (Qwen3.5-35B-A3B's types: Q8_0 projections and a
# shared expert, Q5_K and Q6_K down rows) and synth-q35moe-g5.gguf (its experts all in Q5_K), the same prompts.
# heads: a Qwen3.5 file with a Q5_K output.weight (tests/exact/models_test.py): as the CPU engine; one with
# Q4_K: refused in exact mode, with a line that says why, and not in fast mode. Needs cc too.
# gemma: Gemma 4's layers (heads of 256 with a sliding window, of 512 without),
# synth-gm-g16.gguf (the 12B's grouping of heads) and synth-gm-g8.gguf (the
# 31B's): one token, generated tokens, a tail, nine tokens, past the window,
# and 18 in chunks of 8, where the sliding layers' caches (16 rows then) wrap.
# A generated token reads Q6_K rows there: the contract's own model gives its
# logits (tests/exact/gpu/ref_steps.py). And synth-gm-a4b.gguf (26B-A4B's experts), synth-gm-e2q.gguf and
# synth-gm-e2b.gguf (E2B's and E4B's per-layer inputs, and layers that read others' caches), synth-gm-e4b.gguf (E4B's Q4_K_M
# mixture: in such a layer q goes by its own type alone, and ffn_down of a prompt reads the Q8_0 rows, though it's in the head's graph).
# All of these rows are under test until a card has run them (TIE_EXACT=t). GEMMA: g16, g8, a4b, a4q, e2q, e2b or e4b alone.
# q4: the golden suite's qwen4-ud.gguf and its table of n-gram rows (the types of
# Unsloth's UD-IQ4_XS of Qwen4-35B-A3B: IQ4_XS and Q4_K experts, Q5_K, Q6_K and BF16
# matrices): a few tokens and a decode step; a chunk of 16 (the GEMMs by expert), one of
# 4 and a decode step. The emulator takes long over this file; CASES="1 5:4 20" for more.
# q4hv: such a file with 5 key and 10 value heads in its delta rule, no powers of two
# q4idx: such a file whose indexer keeps 16 cells, past them: a chunk that crosses 19 positions, generated tokens that
# cross them, chunks of 8.  Needs cc too.
# gptoss: synth-gptoss.gguf (gpt-oss's shapes: MXFP4 experts, rows of 320 and
# 192, biases, sinks, a window of 5 on every second layer, YaRN), the same
# prompts and a chunk past the window with two generated tokens; and
# synth-gptoss-e.gguf (32 experts, subnormal scales, blocks of zeros, a window
# of 3, groups of 4 query heads); and synth-gptoss-q8.gguf (Q8_0 experts).
# muse: Muse Glimmer's layers (heads of 128, a window of 6 with RoPE, or neither),
# synth-mu-g16.gguf (the 30B's 16 query heads to a KV head, every matrix Q4_K) and
# synth-mu-mix.gguf (2, Q6_K among the types), as gemma's. MUSE: g16 or mix alone.
# mamba: synth-nm-g4, synth-gh-g4 and synth-gh-g6.gguf (Nemotron 3 Nano 4B's and Granite 4.0-H's shapes: Mamba-2
# mixers, Q5_0 and Q6_K matrices). nmoe: synth-nl-g4.gguf (Nemotron 3.5 Lightning's Q4_0 file: Q4_0 experts, 16 query
# heads a KV head) and synth-nl-g5.gguf (Nemotron 3 Nano 30B-A3B's Q4_K_M types).
# ink: synth-ink-g3.gguf (Inkling 2 Mini's shape: 24 query heads on 8 KV heads of 128, layers 2 and 3 of 6 run
# three times, a window of 6, NVFP4 and Q8_0 experts), synth-ink-gz.gguf (NVFP4 scales of every exponent, 8 heads on 2).
# groups: two whole-model cases of the golden suite (tests/exact/models_test.py):
# yarn.gguf (YaRN scaling) and load-groups.gguf (q, k and v of mixed types, which
# exact mode reads as Q8_0 rows); needs cc too.
# PACK=sm120: the Blackwell build's launches (SMS=82: on a GPU of so many SMs).
# PACK=sm90: Hopper's build, launches and kernels both: the bytes that go to the card (SMS=132: an H100 SXM's or an H200's SMs).
# CPU_ENGINE: the CPU engine (default build/asm-llm, make inference; q35, q35-27b, q3moe, q35moe, q4:
# build/asm-llm-qwen35, make inference MODEL_ARCH=qwen35);
# GGUF_DIR: where gen_gguf.py's files are (default build/gguf, written if
# missing). x86-64 Linux (the traced tieops is an x86-64 program); needs
# nasm, GNU ld, make, python3 with numpy.
set -eu
# (a second argument is CARD, a third one CASES: as `make` gives them)
[ -z "${2:-}" ] || { CARD=$2 CASES=${3:-${CASES:-}}; export CARD CASES; }
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/xprompts
gg=${GGUF_DIR:-$top/build/gguf}
case ${PACK:-} in sm120 | sm90) false ;; esac || export EMU_LOGITS=${EMU_LOGITS:-256}         # (its Q8_0 heads: 4 rows a CTA, 64 CTAs)
case ${1:-} in
q35)
	out=$out-q35; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q35-g4.gguf; cases="1 3+1 5:4 9"; export EMU_LOGITS=256 ;;
q35-27b)
	out=$out-q35-27b; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q35-27b.gguf; cases="1 3+1 5:4 20"; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256 ;;    # (rows under test)
q3moe)
	out=$out-q3moe; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q3moe-g4.gguf; cases="1 3+1 5:4 20"; export TIE_EXACT=${TIE_EXACT:-t} ;;
q35moe)
	out=$out-q35moe; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model="$out/synth-q35moe-g4.gguf $out/synth-q35moe-g5.gguf"; cases="1 3+1 5:4 20"; export TIE_EXACT=${TIE_EXACT:-t} ;;
heads)
	out=$out-heads; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/head-q5k-qwen35.gguf; export EMU_LOGITS=256 ;;
q4)
	out=$out-q4; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/qwen4-ud.gguf; cases=${CASES:-3+1 20:16+1}; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=${EMU_LOGITS:-512} ;;
q4idx)
	out=$out-q4idx; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/q4idx.gguf; cases=${CASES:-20 17+4 24:8+2}; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=${EMU_LOGITS:-512} ;;
q4hv)
	out=$out-q4hv; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/q4hv.gguf; cases=${CASES:-20+1}; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=${EMU_LOGITS:-512} ;;
gptoss)
	out=$out-gptoss; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-gptoss.gguf $out/synth-gptoss-e.gguf $out/synth-gptoss-q8.gguf"; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256 ;;
mamba)
	out=$out-mamba; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-nm-g4.gguf $out/synth-gh-g4.gguf $out/synth-gh-g6.gguf"; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256 ;;
nmoe)
	out=$out-nmoe; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-nl-g4.gguf $out/synth-nl-g5.gguf"; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256 ;;
ink)
	out=$out-ink; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-ink-g3.gguf $out/synth-ink-gz.gguf"; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256 TIE_MAX_SEQ=64 ;;
phi3)
	out=$out-phi3; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model=$out/synth-phi3-g4.gguf; cases="$out/ids3+1 $out/ids9" ;;
dense)
	out=$out-dense; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-ll-g4.gguf $out/synth-q2-g4.gguf $out/synth-gr-g4.gguf" ;;
h64)
	out=$out-h64; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-ll-h64.gguf $out/synth-gr-h64.gguf $out/synth-q2-h64.gguf" ;;
gemma)
	out=$out-gemma; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model="$out/synth-gm-g16.gguf $out/synth-gm-g8.gguf $out/synth-gm-a4b.gguf $out/synth-gm-e2q.gguf $out/synth-gm-e2b.gguf $out/synth-gm-e4b.gguf"
	[ -z "${GEMMA:-}" ] || model=$out/synth-gm-$GEMMA.gguf ;;
muse)
	out=$out-muse; cpu=${CPU_ENGINE:-$top/build/asm-llm}; export TIE_EXACT=${TIE_EXACT:-t} EMU_LOGITS=256
	model="$out/synth-mu-g16.gguf $out/synth-mu-mix.gguf"
	[ -z "${MUSE:-}" ] || model=$out/synth-mu-$MUSE.gguf ;;
groups)
	out=$out-groups; cpu=${CPU_ENGINE:-$top/build/asm-llm}; model=$out/yarn.gguf ;;
*)
	cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model=$gg/synth-g4-mix.gguf; cases="1 3 5:4 9" ;;
esac
mkdir -p "$out"
[ -x "$cpu" ] || { echo "test_exact_prompts: no CPU engine at $cpu (make inference)"; exit 1; }
if [ "${1:-}" = groups ]; then
	mkdir -p "$out/lib"
	for m in yarn load-groups; do python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only $m; done > "$out/gguf.log"
elif [ "${1:-}" = heads ]; then
	mkdir -p "$out/lib"
	for m in head-q4k-qwen35 head-q5k-qwen35; do python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only $m; done > "$out/gguf.log"
elif [ "${1:-}" = q4 ]; then
	mkdir -p "$out/lib"
	python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only qwen4-ud > "$out/gguf.log"
elif [ "${1:-}" = q4idx ] || [ "${1:-}" = q4hv ]; then
	python3 - "$top" "$out" "$1" <<'P'
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "tests/exact"))
import models_test as M
more = dict(hk=5, hv=10) if sys.argv[3] == "q4hv" else {}
blob, table = M.qwen4(shape=dict(dim=512, heads=8, kv_heads=1, head_dim=256, rot=64, per=2, top_k=16, ih=4, **more), table=M.IQ4NL, ffn_gate_exps=M.IQ4XS,
                      ffn_up_exps=M.IQ4XS, ffn_down_exps=M.Q4K, attn_qkv_gate=M.Q5K, hc_attn_up=M.Q6K, hc_ffn_up=M.Q6K, ple_key=M.BF16T, ple_value=M.BF16T,
                      token_embd=M.Q5K, output=M.Q6K)
for name, b in ((sys.argv[3] + ".gguf", blob), (sys.argv[3] + ".gguf.ple", table)):
    with open(os.path.join(sys.argv[2], name), "wb") as f:
        f.write(b)
P
elif [ -n "${1:-}" ]; then
	for m in $model; do python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only "${m##*/}"; done > "$out/gguf.log"
elif [ ! -f "$model" ]; then
	python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
fi
# (the phi3 file's 1,024 tokens, the granite one's 4,099: ids of their own)
case ${1:-} in gemma | muse) seq -s , 300 29 793 > "$out/ids18" ;; esac
[ -z "${1:-}" ] || for n in 1 3 5 9; do seq -s , 300 71 $((300 + 71 * (n - 1))) > "$out/ids$n"; done
[ "${PACK:-}" = sm90 ] || sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
if [ "${PACK:-}" = sm90 ]; then
	sh "$top/scripts/gpu/ops_sm90.sh" > "$out/ops90.log" 2>&1 || { tail -20 "$out/ops90.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-132} sh "$top/scripts/gpu/trace/link120.sh" ops90 "$out/tieops-trace" > /dev/null
	export XEMU_ARCH=sm90 XEMU_SCHED=sm120 TIE_EXACT=${TIE_EXACT:-t} EMU_AUDIT=${EMU_AUDIT-1}    # (its distances are its own: binary64)
elif [ "${PACK:-}" = sm120 ]; then              # the Blackwell build's launches, on the kernels' sm_86 form
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	export CODE="$top/build/gpu/ops/tieops" TIE_EXACT=${TIE_EXACT:-t}
else
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
fi
prompts() { sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$@"; }
if [ "${1:-}" = phi3 ]; then
	rc=0
	for n in 23 26; do seq -s , 300 11 $((300 + 11 * (n - 1))) > "$out/ids$n"; done
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-phi3-o24.gguf >> "$out/gguf.log"
	prompts "$model" $cases || rc=1
	prompts "$out/synth-phi3-o24.gguf" "$out/ids26" "$out/ids26:8" "$out/ids23+2" || rc=1
	[ $rc = 0 ]
elif [ "${1:-}" = h64 ]; then
	rc=0
	prompts "$out/synth-ll-h64.gguf" 1 3+3 5:4 9 || rc=1
	prompts "$out/synth-gr-h64.gguf" "$out/ids3+2" "$out/ids9" || rc=1
	export EMU_LOGITS=256               # (a Q8_0 head: 4 rows a CTA)
	prompts "$out/synth-q2-h64.gguf" 3+2 9 || rc=1
	[ $rc = 0 ]
elif [ "${1:-}" = dense ]; then
	rc=0
	export STEPS_REF=1                  # (a generated token reads the Q6_K rows)
	for m in $model; do prompts "$m" "$out/ids1" "$out/ids3+1" "$out/ids5:4" "$out/ids9" || rc=1; done
	[ $rc = 0 ]
elif [ "${1:-}" = gemma ]; then
	rc=0
	export STEPS_REF=1 TIE_EXACT=${TIE_EXACT:-t}    # (rows under test)
	for m in $model; do prompts "$m" "$out/ids1" "$out/ids3+2" "$out/ids5:4" "$out/ids9" "$out/ids18:8+1" || rc=1; done
	[ $rc = 0 ]
elif [ "${1:-}" = muse ]; then
	rc=0
	export STEPS_REF=1
	for m in $model; do prompts "$m" "$out/ids1" "$out/ids3+2" "$out/ids5:4" "$out/ids9" "$out/ids18:8+1" || rc=1; done
	[ $rc = 0 ]
elif [ "${1:-}" = gptoss ]; then
	rc=0                                # (1,100 tokens)
	for n in 1 3 5 9 20; do seq -s , 30 37 $((30 + 37 * (n - 1))) > "$out/ids$n"; done
	prompts "$out/synth-gptoss.gguf" "$out/ids1" "$out/ids5:4" "$out/ids9+2" "$out/ids20" || rc=1
	prompts "$out/synth-gptoss-e.gguf" "$out/ids3+1" "$out/ids20" || rc=1
	prompts "$out/synth-gptoss-q8.gguf" "$out/ids3+1" || rc=1
	[ $rc = 0 ]
elif [ "${1:-}" = ink ]; then
	rc=0                                # (1,018 tokens)
	for n in 1 3 5 9 20; do seq -s , 30 37 $((30 + 37 * (n - 1))) > "$out/ids$n"; done
	prompts "$out/synth-ink-g3.gguf" "$out/ids3+1" "$out/ids20:8" || rc=1
	prompts "$out/synth-ink-gz.gguf" "$out/ids1" "$out/ids5:4" "$out/ids9+2" "$out/ids20" "$out/ids20:8+1" || rc=1
	[ $rc = 0 ]
elif [ "${1:-}" = mamba ] || [ "${1:-}" = nmoe ]; then
	rc=0
	for n in 1 5 20; do seq -s , 300 71 $((300 + 71 * (n - 1))) > "$out/ids$n"; done
	for m in ${MODELS:-$model}; do
		three=$out/ids3+1
		case $m in *gh-g6*) three=$out/ids3 ;; esac   # (Q6_K matrices: a generated token reads other rows than a prompt's)
		prompts "$out/${m##*/}" "$out/ids1" "$three" "$out/ids5:4" "$out/ids9" "$out/ids20" || rc=1
	done
	[ $rc = 0 ]
elif [ "${1:-}" = heads ]; then
	rc=0
	prompts "$model" "$out/ids3+1" "$out/ids9" || rc=1
	for x in 1 0; do
		(cd "$out" && TIE_MAX_SEQ=64 TIE_EXACT=$x ./tieops-trace head-q4k-qwen35.gguf ids ids3 1) > "$out/q4k.$x" 2>&1 || :
	done
	grep -q "(output.weight) is in Q4_K, and in exact mode" "$out/q4k.1" || { echo "test_exact_prompts: a Q4_K head is not refused in exact mode"; rc=1; }
	grep -q "^ops: ready" "$out/q4k.0" || { echo "test_exact_prompts: a Q4_K head does not start in fast mode"; tail -3 "$out/q4k.0"; rc=1; }
	[ $rc = 0 ]
elif [ "${1:-}" = groups ]; then
	rc=0
	export EMU_LOGITS=256
	prompts "$out/yarn.gguf" "$out/yarn.ids" || rc=1
	prompts "$out/load-groups.gguf" 1 3+1 9 || rc=1
	[ $rc = 0 ]
else
	rc=0
	for m in $model; do prompts "$m" $cases || rc=1; done
	[ $rc = 0 ]
fi &&
	echo "test_exact_prompts: exact prompt logits as the CPU's"
