#!/bin/sh
# reproduce.sh -- TIE against llama.cpp on this Linux machine, the same GGUF
# file, one command. Documented in docs/REPRODUCE.md.
#
#   scripts/bench/reproduce.sh [all|fetch|build|run]     (default all)
#
# fetch  the pinned llama.cpp release (git tag checked against its commit) and
#        the pinned GGUF files (sha256 checked), from scripts/bench/pins.tsv
# build  TIE from this tree (make inference) and llama.cpp in every way that
#        may be its fastest on this CPU (machine.py, by best.py)
# run    for each model, each thread count and each round: TIE, llama.cpp,
#        and TIE again (the A/A control: the same binary twice tells how
#        much the machine itself moves). Prompt reading on the prompt in
#        prompt.txt and llama-bench -p with the same token count; decode
#        writing NGEN tokens. Both engines run with the same -t; llama.cpp
#        in each of its builds, with flash attention off and on, and the
#        fastest counts, for prompt and decode by itself.
#
# Settings (environment):
#   MODELS    names from pins.tsv (default "qwen3-0.6b-q8_0 qwen3-1.7b-q8_0")
#   THREADS   thread counts (default "1 N/2 N", N = CPUs online)
#   ROUNDS    rounds (default 3)          NGEN  tokens written (default 64)
#   MODE      TIE mode: server (default: what the server picks on this CPU:
#             --fast on ARM, --fast-prompt on Intel with AMX, --fast-native on
#             AMD with AVX-512 VNNI, else exact), exact, fast, fast-prompt,
#             fast-native
#   TIE_ARGS, LLAMA_ARGS  extra flags for asm-llm and llama-bench
#   MACHINE   label for the table (default: the CPU model name)
#   WORK      downloads and builds (default build/reproduce)
#   OUT       results (default WORK/out/<UTC time>)
#   JOBS      jobs of TIE's build (default: CPUs online)
#
# Output: OUT/summary.md (the table, in the format of docs/BENCHMARKS.md),
# OUT/runs.csv (every run), OUT/logs/. Exit status 1 if a run failed or
# TIE's output text differed between thread counts or rounds.
set -u
# shellcheck disable=SC2046,SC2086  # pins and run results are split into words on purpose

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
PINS=$HERE/pins.tsv
MODELS=${MODELS:-"qwen3-0.6b-q8_0 qwen3-1.7b-q8_0"}
NCPU=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)
THREADS=${THREADS:-"1 $((NCPU / 2)) $NCPU"}
ROUNDS=${ROUNDS:-3}
NGEN=${NGEN:-64}
MODE=${MODE:-server}
TIE_ARGS=${TIE_ARGS:-}
LLAMA_ARGS=${LLAMA_ARGS:-}
WORK=${WORK:-$REPO/build/reproduce}
OUT=${OUT:-$WORK/out/$(date -u +%Y%m%dT%H%M%SZ)}
JOBS=${JOBS:-$NCPU}
DECODE_PROMPT="Write a detailed explanation of how a CPU cache works, with examples."   # long answer: no early end of text
TIE=$REPO/build/asm-llm
BEST="python3 $HERE/best.py"

die() { echo "reproduce: $*" >&2; exit 1; }
say() { echo "[$(date +%H:%M:%S)] $*"; }
pin() { awk -F'\t' -v n="$1" '$1 == n { print; exit }' "$PINS"; }
need() {
    miss=
    for t in "$@"; do command -v "$t" >/dev/null 2>&1 || miss="$miss $t"; done
    [ -z "$miss" ] || die "missing tools:$miss (Debian/Ubuntu: sudo apt-get update && sudo apt-get install build-essential cmake git curl$( [ "$(uname -m)" = x86_64 ] && echo ' nasm'))"
}
case $ROUNDS in ''|*[!0-9]*|0) die "ROUNDS must be a positive integer";; esac
case $NGEN in ''|*[!0-9]*|0) die "NGEN must be a positive integer";; esac
[ "$(uname -s)" = Linux ] || die "runs on Linux (the engine is a Linux binary); on a Mac use a Linux VM or container"

BUILD_TOOLS="make cmake cc c++ git python3"
[ "$(uname -m)" != x86_64 ] || BUILD_TOOLS="$BUILD_TOOLS nasm"

fetch() {
    need python3 curl
    $BEST fetch --work "$WORK" $MODELS || die "a model file could not be fetched"
}

build() {
    need $BUILD_TOOLS
    say "TIE: make inference"
    (cd "$REPO" && make -j"$JOBS" inference > "$WORK/build-tie.log" 2>&1) || die "TIE build failed, see $WORK/build-tie.log"
    say "llama.cpp: every build that may be the fastest here"
    $BEST build --work "$WORK" --also llama-completion || die "llama.cpp could not be fetched"
    [ -n "$(builds)" ] || die "llama.cpp build failed, see $WORK/build-*.log"
}

# llama.cpp's builds of the pinned release that are there
builds() { set -- $(pin llama.cpp); for b in "$WORK"/llama/*"@$2"; do [ ! -x "$b/bin/llama-bench" ] || echo "$b"; done; }

mode_flags() {
    case $MODE in
        exact|fast|fast-prompt|fast-native) echo "--$MODE"; return ;;
        server) ;;
        *) die "MODE must be server, exact, fast, fast-prompt or fast-native" ;;
    esac
    (cd "$HERE" && python3 -c 'import machine; print(machine.server_mode())') || die "python3 is needed"
}

cpu_model() {
    m=$(awk -F': *' '/^(model name|Model name|Hardware)[ \t]*:/ { print $2; exit }' /proc/cpuinfo 2>/dev/null)
    [ -n "$m" ] || m=$(lscpu 2>/dev/null | awk -F': *' '/^Model name/ { print $2; exit }')
    echo "${m:-$(uname -m)}"
}

# TIE run -> "prompt_tps decode_tps prompt_tokens gen_tokens", stdout kept
tie_run() { # model threads prompt ngen logbase
    # shellcheck disable=SC2086
    "$TIE" -m "$1" $FLAGS $TIE_ARGS -p "$3" -n "$4" -t "$2" > "$5.out" 2> "$5.err"
    rc=$?
    awk -v rc="$rc" '
        /^\[asm-llm\] prefill: / { pn = $3; v = $8; sub(/^\(/, "", v); pt = v }
        /^\[asm-llm\] decode : / { gn = $4; v = $9; sub(/^\(/, "", v); dt = v }
        END { printf "%s %s %s %s %s\n", (pt == "" ? "NA" : pt), (dt == "" ? "NA" : dt), (pn == "" ? "NA" : pn), (gn == "" ? "NA" : gn), rc }' "$5.err"
}

# llama-bench, each build, flash attention off and on -> "prompt_tps decode_tps rc build,fa_of_the_prompt build,fa_of_the_decode", the fastest of each
llama_run() { # model threads ptok logbase
    for b in $(builds); do
        # shellcheck disable=SC2086
        "$b/bin/llama-bench" -m "$1" -ngl 0 -p "$3" -n "$NGEN" -r 1 -t "$2" -fa 0,1 -o jsonl $LLAMA_ARGS > "$4.$(basename "$b").jsonl" 2> "$4.$(basename "$b").err" || rm -f "$4.$(basename "$b").jsonl"
    done
    python3 - "$4" <<'EOF'
import glob, json, sys
top = {}
for f in glob.glob(glob.escape(sys.argv[1]) + ".*.jsonl"):
    for l in open(f):
        if l.startswith("{"):
            r = json.loads(l)
            fa = r.get("flash_attn", r.get("flash_attn_type")) in (1, True, "1", "on", "enabled")
            top.setdefault(r["n_gen"] == 0, []).append((r["avg_ts"], "%s/fa%d" % (f[len(sys.argv[1]) + 1:].split("@")[0], fa)))
p, d = (max(top.get(k, [("NA", "-")]), key=lambda x: x[0]) for k in (True, False))
print(p[0], d[0], int("NA" in (p[0], d[0])), p[1], d[1])
EOF
}

run() {
    [ -x "$TIE" ] || die "no $TIE (run: $0 build)"
    [ -n "$(builds)" ] || die "no llama.cpp in $WORK/llama (run: $0 build)"
    FLAGS=$(mode_flags)
    LONG=$(cat "$HERE/prompt.txt")
    SWEEP=
    for t in $THREADS; do
        case $t in ''|*[!0-9]*|0) continue ;; esac
        [ "$t" -le "$NCPU" ] || continue
        case " $SWEEP " in *" $t "*) ;; *) SWEEP="$SWEEP $t" ;; esac
    done
    SWEEP=${SWEEP# }
    [ -n "$SWEEP" ] || die "no usable thread count in THREADS=$THREADS ($NCPU CPUs)"
    mkdir -p "$OUT/logs"
    RUNS=$OUT/runs.csv
    echo "engine,model,threads,round,prompt_tps,decode_tps,prompt_tokens,gen_tokens,out_cksum,exit" > "$RUNS"
    MACH=${MACHINE:-$(cpu_model)}
    say "machine: $MACH, $NCPU CPUs; TIE flags: ${FLAGS} ${TIE_ARGS}; threads: $SWEEP; rounds: $ROUNDS"
    for m in $MODELS; do
        set -- $(pin "$m"); file=$WORK/models/$4
        [ -f "$file" ] || die "no $file (run: $0 fetch)"
        name=$(echo "${4%.gguf}" | sed 's/-\([^-]*\)$/ \1/')   # Qwen3-0.6B-Q8_0.gguf -> Qwen3-0.6B Q8_0
        set -- $(tie_run "$file" "$NCPU" "$LONG" 1 "$OUT/logs/$m-ptok")
        ptok=$3
        case $ptok in ''|*[!0-9]*) die "$m: no prompt token count from TIE (see $OUT/logs/$m-ptok.err)" ;; esac
        say "$m: prompt.txt is $ptok tokens; llama-bench reads $ptok random tokens"
        r=1
        while [ "$r" -le "$ROUNDS" ]; do
            for t in $SWEEP; do
                if [ $((r % 2)) -eq 1 ]; then order="tie llama tie-aa"; else order="tie-aa llama tie"; fi
                for e in $order; do
                    b=$OUT/logs/$m-$e-t$t-r$r
                    if [ "$e" = llama ]; then
                        set -- $(llama_run "$file" "$t" "$ptok" "$b")
                        echo "llama.cpp,$name,$t,$r,$1,$2,$ptok,$NGEN,$4 $5,$3" >> "$RUNS"
                    else
                        set -- $(tie_run "$file" "$t" "$LONG" 1 "$b-p")
                        p=$1 prc=$5
                        set -- $(tie_run "$file" "$t" "$DECODE_PROMPT" "$NGEN" "$b-d")
                        ck=$(cksum < "$b-d.out" | cut -d' ' -f1)
                        rc=$5; [ "$prc" = 0 ] || rc=$prc
                        echo "$e,$name,$t,$r,$p,$2,$ptok,$4,$ck,$rc" >> "$RUNS"
                    fi
                    tail -n 1 "$RUNS" | awk -F, '{ printf "  round %s  t=%-3s %-10s prompt %8s  decode %8s tok/s\n", $4, $3, $1, ($5 == "NA" ? $5 : sprintf("%.2f", $5)), ($6 == "NA" ? $6 : sprintf("%.2f", $6)) }'
                done
            done
            r=$((r + 1))
        done
        # llama.cpp's own output text at each thread count, greedy
        LCOMP=$(builds | head -n 1)/bin/llama-completion
        for t in $SWEEP; do
            "$LCOMP" -m "$file" -p "$DECODE_PROMPT" -n "$NGEN" -t "$t" --temp 0 -no-cnv --no-display-prompt \
                > "$OUT/logs/$m-llama-text-t$t.out" 2> "$OUT/logs/$m-llama-text-t$t.err" < /dev/null
            rc=$?
            echo "llama-text,$name,$t,0,NA,NA,NA,$NGEN,$(cksum < "$OUT/logs/$m-llama-text-t$t.out" | cut -d' ' -f1),$rc" >> "$RUNS"
        done
    done
    summary "$MACH" > "$OUT/summary.md"
    cat "$OUT/summary.md"
    awk -F, 'NR > 1 && $1 != "llama-text" && ($10 != 0 || $6 == "NA") { bad = 1 } END { exit bad }' "$RUNS" || return 1
    grep -q '^WARNING' "$OUT/summary.md" && return 1
    return 0
}

summary() { # machine
    mach=$1
    tiec=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
    set -- $(pin llama.cpp)
    echo "# TIE against llama.cpp, $(date -u +%Y-%m-%d)"
    echo
    echo "Machine: $mach, $NCPU CPUs, $(uname -r). TIE $tiec ($FLAGS${TIE_ARGS:+ $TIE_ARGS}); llama.cpp $2 ($(echo "$3" | cut -c1-7)), \`llama-bench -ngl 0 -r 1${LLAMA_ARGS:+ $LLAMA_ARGS}\`, the fastest of its builds ($(for b in $(builds); do printf '%s ' "$(basename "$b" | cut -d@ -f1)"; done | sed 's/ $//; s/ /, /g')) with flash attention off and on, for each number by itself."
    echo "Prompt: tok/s reading prompt.txt, $(awk -F, 'NR > 1 && $7 != "NA" { print $7; exit }' "$RUNS") tokens (TIE), and \`-p\` with the same number of tokens (llama-bench). Decode: tok/s writing $NGEN tokens (TIE after a one-sentence prompt, llama-bench \`-n $NGEN\`). Median of $ROUNDS interleaved rounds, TIE / llama.cpp. A/A: how far TIE's second run in each round (the same binary) is from its first, the larger of prompt and decode; differences smaller than that are noise."
    echo
    echo "| machine | model | threads | prompt | decode | A/A |"
    echo "|---|---|---:|---:|---:|---:|"
    awk -F, -v mach="$mach" '
        function med(key,   n, i, j, t, a) {
            n = split(V[key], a, " ")
            if (n == 0 || V[key] == "") return ""
            for (i = 2; i <= n; i++) { t = a[i] + 0; for (j = i - 1; j >= 1 && a[j] + 0 > t; j--) a[j + 1] = a[j]; a[j + 1] = t }
            return (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2
        }
        function f(x) { return x == "" ? "-" : (x >= 100 ? sprintf("%.0f", x) : sprintf("%.1f", x)) }
        function d(a, b) { return (a == "" || b == "" || a == 0) ? 0 : (a > b ? a - b : b - a) / a * 100 }
        NR > 1 && $1 != "llama-text" {
            if ($5 != "NA") V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "p"] = V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "p"] " " $5
            if ($6 != "NA") V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "d"] = V[$1 SUBSEP $2 SUBSEP $3 SUBSEP "d"] " " $6
            if (!(($2 SUBSEP $3) in seen)) { seen[$2 SUBSEP $3] = 1; order[++n] = $2 SUBSEP $3 }
        }
        END {
            for (i = 1; i <= n; i++) {
                split(order[i], k, SUBSEP); m = k[1]; t = k[2]; name = m
                tp = med("tie" SUBSEP m SUBSEP t SUBSEP "p"); td = med("tie" SUBSEP m SUBSEP t SUBSEP "d")
                ap = med("tie-aa" SUBSEP m SUBSEP t SUBSEP "p"); ad = med("tie-aa" SUBSEP m SUBSEP t SUBSEP "d")
                lp = med("llama.cpp" SUBSEP m SUBSEP t SUBSEP "p"); ld = med("llama.cpp" SUBSEP m SUBSEP t SUBSEP "d")
                aa = d(tp, ap); if (d(td, ad) > aa) aa = d(td, ad)
                printf "| %s | %s | %s | %s / %s | %s / %s | %.1f%% |\n", mach, name, t, f(tp), f(lp), f(td), f(ld), aa
            }
        }' "$RUNS"
    echo
    awk -F, -v ngen="$NGEN" '
        NR > 1 && ($1 == "tie" || $1 == "tie-aa") && $8 != "NA" && $8 + 0 < ngen + 0 { short++ }
        END { if (short) printf "Note: %d TIE run(s) reached the end of the text before %d tokens; their decode tok/s covers fewer tokens.\n", short, ngen }' "$RUNS"
    awk -F, '
        NR > 1 && ($1 == "tie" || $1 == "tie-aa") && $10 == 0 { k = $2; if (!(k in c)) { c[k] = $9; ms[++n] = k } else if (c[k] != $9) bad[k] = 1 }
        NR > 1 && $1 == "llama-text" { L[$2] = L[$2] " " $9; if (!(($2 SUBSEP $9) in u)) { u[$2 SUBSEP $9] = 1; nl[$2]++ } ; lt[$2] = lt[$2] " " $3 }
        END {
            for (i = 1; i <= n; i++) {
                k = ms[i]
                if (k in bad) printf "WARNING: TIE output text differs between thread counts or rounds for %s\n", k
                else printf "Output, %s: TIE wrote the same text at every thread count and round (cksum %s); llama.cpp (llama-completion, greedy) wrote %s at threads%s.\n", k, c[k], (nl[k] == 1 ? "the same text" : nl[k] " different texts"), lt[k]
            }
        }' "$RUNS"
    echo
    echo "Files: runs.csv, logs/. Not representative unless the machine was otherwise idle."
}

STEP=${1:-all}
mkdir -p "$WORK"
case $STEP in
    fetch) fetch ;;
    build) build ;;
    run) run ;;
    all) need curl $BUILD_TOOLS   # before the downloads, not after them
         fetch && build && run ;;
    *) die "usage: $0 [all|fetch|build|run]" ;;
esac
