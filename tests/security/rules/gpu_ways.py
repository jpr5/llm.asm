"""one of several ways through the code lacks a step that the others have: the GPU engines.  Three searches:

  gpu-ways      the op runtime is there three times: x86-64's (runtime/ops: every NVIDIA card and, with encoders/pm4.asm, AMD's), the ARM64 engine
                for NVIDIA's driver and the Mac's; and what is a card's own (kernels/) for sm70, sm86, sm120 and AMD's.  A function that two of
                them have by one name takes the same steps in both.  (That the ARM64 engine's launches are x86-64's on the same card, byte for
                byte, is make test-arm64-engine's to show)
  gpu-siblings  (and the host programs of the two containers, NVIDIA's and AMD's, beside each other) ways of one engine among themselves: a prompt's chunk, a written token, a drafting step and a pass of several requests; one
                request at a time and several; an answer, scores and vectors
  gpu-results   what says that it didn't work is looked at on every way: a graph that couldn't be recorded or didn't end isn't run or read

gpu-siblings goes by the table WAYS below: what each way has to do; and whoever begins a graph or takes a token from it has to stand there."""
import functools
import re

from base import asm, matching, planted, rule
from ways import CALLS, LEAVES, bare

OPS = r"gpu/bm/runtime/ops/(prog|graph|tok)\.asm|gpu/bm/runtime/ops/(copies|prefix|draft|slots|slots_guess|steer|finite|recode|dense)\.inc"
SIDES = {"x86-64": OPS + r"|gpu/bm/runtime/ops/encoders/qmd3\w*\.(asm|inc)", "AMD": r"gpu/bm/runtime/ops/encoders/pm4\.asm",
         "pack": r"gpu/bm/kernels/sm86/\w+\.(asm|inc)", "pack of sm70": r"gpu/bm/kernels/sm70/\w+\.(asm|inc)", "pack of AMD": r"gpu/bm/kernels/gfx1[012]/\w+\.(asm|inc)",
         "pack of sm120": r"gpu/bm/kernels/sm86/\w+\.(asm|inc)", "x86-64 for sm120": OPS + r"|gpu/bm/runtime/ops/encoders/qmd3\w*\.(asm|inc)",
         "ARM64": r"gpu/arm64/\w+\.(s|inc)|gpu/metal/(prog|gguf)\.s", "Mac": r"gpu/metal/\w+\.s",
         "drivers": r"gpu/bm/(linux|amd)/family\.asm",
         "worker": r"gpu/bm/(engine|front)\.asm|gpu/bm/(many|many_guess|frames|pickfast)\.inc|gpu/vfio/worker\.asm"}
PAIRS = ("x86-64", "ARM64"), ("x86-64", "AMD"), ("x86-64", "Mac"), ("pack", "pack of sm70"), ("pack", "pack of AMD"), ("pack", "pack of sm120"), ("x86-64", "x86-64 for sm120")
# (side, what they have in common, the ways, what each of them does by itself or in what it calls, but for the other ways: a function, a variable or a constant; a|b: one of them)
WAYS = [
    ("x86-64", "wait for the card", "fam_wait", "lfence ops_lost"),
    ("x86-64", "give tokens to the GPU", "lo_prefill run_decode dr_step sl_step", "fin_tokens fin_out|sg_fins steer_lone|steer_pass set_state|pack_state acts_mode|record_decode ops_run gpu_timeout"),
    ("x86-64", "are called by the engine", "lo_reset lo_prefill lo_step lo_commit sl_step ops_dump_logits", "ops_lost"),
    ("x86-64", "stop at the context's end", "lo_prefill lo_step lo_commit dr_step sl_step", "g_max_seq|sl_fits"),
    ("x86-64", "give up a graph", "lo_prefill run_decode sl_step", "say_graph run_failed ops_drop"),
    ("x86-64", "go on with a token that the host names", "lo_step lo_commit", "token_row"),
    ("x86-64", "begin a graph that runs at once", "keep_rows derive_weights lo_prefill ops_dump_logits ck_run dr_drop dr_chunk_go sl_step", "ops_end ops_run"),
    ("x86-64", "begin a graph that stays", "record_decode record_chunk dr_record_go dr_lanes dr_block", "ops_end|enc_end_lanes"),
    ("x86-64", "record a forward pass", "record_decode dr_lanes dr_block record_chunk sl_step", "acts_mode|g_draft"),
    ("ARM64", "give tokens to the GPU", "nv_prefill nv_step", "ops_begin|record_step set_state acts_mode|record_step"),
    ("worker", "take a request", "engine_start engine_frame many_open", "g_embed FE_BEGIN FE_FIELDS send_prompt send_told g_lhost GR_MAX_TOKENS GR_ERRMSG"),
    ("worker", "choose a token", "gen_begin engine_step many_step", "choose TOK_FAILED"),
    ("worker", "give a token to the client, or the end", "engine_step ml_send", "TOK_FAILED GEN_NOT_FINITE GEN_FAILED FI_EOS1 FI_EOS2 WT_LOGPROBS WT_CALL FE_PIECE GR_EMIT GS_CANCELLED GS_LENGTH GS_STOP g_max|ML_MAX"),
    ("worker", "tell the server how it ended", "generate many_ended", "WE_NOT_FINITE WE_FAILED WS_EOS WS_MAXTOK WS_CTX_FULL WS_CANCELLED WS_ERROR WR_FATAL GR_CACHED g_cap"),
    ("worker", "take a frame", "generate vectors", "steer_take steer_set WE_NOT_FINITE WE_FAILED"),
    ("worker", "serve", "serve serve_many", "read_exact lost_end|engine_lost fatal send_error plat_exit g_frame_max PROTO FT_CANCEL"),
    ("drivers", "start the card", "nv_boot amd_boot", "gpu_init nv_sm_count|gpu_sm_count nv_vram_free|gpu_vram_free kputs"),
    ("drivers", "copy, or wait for a launch", "nv_dma_copy nv_wait amd_dma_copy amd_wait", "gpu_silent|amd_silent kputs plat_exit"),
    ("Mac", "answer a frame", "w_generate w_score", "steer_take w_segments w_poll prog_clear WE_NOT_FINITE keep_drop|keep_begin w_err"),
]
# whoever does this is one of those ways
ALL = [("x86-64", "ops_begin", ("begin a graph that runs at once", "begin a graph that stays")), ("worker", "LO_STEP", ("choose a token", "tell the server how it ended")), ("worker", "MS_STEP", ("choose a token",))]
DATA = re.compile(r"\.|%\w|(global|extern|align|section|default|bits|times|equ|d[bwdq]|res[bwdq])\b")
WORD = re.compile(r"[A-Za-z_]\w*")
INTO = re.compile(r"(?:call|j[a-z]+)\s+([A-Za-z_]\w*)\.\w+$")      # (a label inside another function; the runtime's one such jump, ops_lose's, ends the start)
# what prints, adds or finds, and what only one encoder's descriptors need
PLAIN = set("say say_dec say_hex say_mib say_oom kputs kputu kputc prog_str cstrlen memeq dev_of act_ptr act_slot POP2 PUSHV PUSH FRAME UNFRAME ENTER LEAVE rax plat_clock_ns "
            "sys_write_all write_all str_len".split())


@functools.lru_cache(maxsize=None)
def built(text, sm120):
    """the source as a build with SASS_SM120, or without it, has it; the lines keep their numbers"""
    out, on = [], []
    for line in text.split("\n"):
        m = re.match(r"\s*%(if\w*|elif\w*|else|endif)\b\s*(\w*)", line)
        if m and m[1].startswith("if"):
            on.append({"ifdef": sm120, "ifndef": not sm120}.get(m[1], None) if m[2] == "SASS_SM120" else None)
        elif m and on and m[1] == "endif":
            on.pop()
        elif m and on and on[-1] is not None:       # (%else, or an %elif of something else)
            on[-1] = not on[-1]
        out.append("" if False in on else line)
    return "\n".join(out)


@functools.lru_cache(maxsize=1)
def steps(files):
    """{side: {function: (path, line, what it calls or goes on in, all its words)}}"""
    out = {side: {} for side in SIDES}
    for path, text in files:
        for side, pattern in SIDES.items():
            if not re.fullmatch(pattern, path):
                continue
            gas, last, ended = path.endswith(".s") or "/arm64/" in path, None, True
            for number, name, section, code in asm(path, built(text, side.endswith("sm120")) if "SASS_SM120" in text else text):
                if section != ".text" or not name or not code or DATA.match(code):
                    continue
                if name != last:
                    for before in [last] * (not ended) + bare(text).get(name, []):      # (it goes on in this one)
                        out[side].setdefault(before, (path, number, set(), set()))[2].add(name)
                    last = name
                ended = bool(LEAVES[gas].match(code)) or code == "UNFRAME"
                _, _, calls, words = out[side].setdefault(name, (path, number, set(), set()))
                m = CALLS[gas].match(code) or side == "worker" and INTO.match(code)
                calls.update([m[1]] if m else [])
                words.update(WORD.findall(code))
    return out


def tree(path, text):
    """the files of all sides, with the one at hand as it is given (planted(): others behind it)"""
    text, *other = text.split("\n=== ")
    return matching(FILES, dict([(path, text)] + [o.split("\n", 1) for o in other]))


def reached(calls, start, both):
    """the functions of `both` that a function comes to, by itself or in functions that aren't in `both`"""
    seen, got, todo = {start}, set(), [start]
    while todo:
        for name in calls.get(todo.pop(), (0, 0, ()))[2]:
            if name in both:
                got.add(name)
            elif name in calls and name not in seen:
                seen.add(name)
                todo.append(name)
    return got - {start}


@functools.lru_cache(maxsize=1)
def apart(files):
    """{path: [(line, "function:step")]}: what a function does in another engine and not in this one"""
    all_, out = steps(files), {}
    for sides in PAIRS:
        both = {n for n in set(all_[sides[0]]) & set(all_[sides[1]]) if not n.isupper()} - PLAIN
        for name in both:
            has = [reached(all_[s], name, both) for s in sides]
            for i, side in enumerate(sides):
                path, number, *_ = all_[side][name]
                for step in has[1 - i] - has[i]:
                    out.setdefault(path, set()).add((number, "%s:%s" % (name, step)))
    return out


FILES = "^(%s)$" % "|".join(sorted(set(SIDES.values())))


@rule("one-way-lacks-a-step", "a function that two GPU engines have by one name takes the same steps in both", FILES, exact=True)
def gpu_ways(path, text):
    yield from sorted(apart(tree(path, text)).get(path, ()))


@functools.lru_cache(maxsize=1)
def lacking(files):
    """{path: [(line, "function:step")]}: what WAYS says of a way and it doesn't do; and who does what only a way does, and isn't one"""
    all_, out = steps(files), {}
    for side, _, ways_, needs in WAYS:
        here = [w for w in ways_.split() if w in all_[side]]
        for name in here:
            seen, words, todo = {name}, set(), [name]
            while todo:
                _, _, calls, mine = all_[side][todo.pop()]
                words |= mine
                more = {c for c in calls if c in all_[side] and c not in here} - seen
                seen |= more
                todo += more
            for step in needs.split():
                if not words & set(step.split("|")):
                    out.setdefault(all_[side][name][0], set()).add((all_[side][name][1], "%s:%s" % (name, step)))
    for side, does, what in ALL:
        known = {w for s, x, ways_, _ in WAYS if s == side and x in what for w in ways_.split()}
        for name, (path, number, calls, words) in all_[side].items():
            if does in words and name not in known and name != does:
                out.setdefault(path, set()).add((number, "%s:%s" % (name, does)))
    return out


@rule("one-way-lacks-a-step", "what the other ways of a GPU engine do (a chunk, a token, a drafting step, several requests; answers and scores), this one does too", FILES, exact=True)
def gpu_siblings(path, text):
    yield from sorted(lacking(tree(path, text)).get(path, ()))


# ---- what says that it didn't work ----
TELLS = set("ops_end ops_run ops_again ops_record ops_settle ops_flush record_one flush_pending record_forward record_head record_decode record_stacked do_op acts_mode ops_lane "
            "dr_copy dr_lanes dr_block ck_copy ck_run sl_flush sl_head enc_end enc_submit enc_end_lanes enc_end_forks keep_rows derive_weights steer_all steer_ask steer_fill "
            "plan_tensors ops_init enc_init emit ready_inputs ready_side_inputs ensure_fmt sl_step many_step".split())
LOOKS = re.compile(r"(test|cmp|or)\s+[er]ax\b|cbn?z\s+[wx]0,|(cmp|tst)\s+[wx]0\b|mov\s+\[?[\w. +-]+\]?,\s*[er]ax$|mov\s+[wx]\d+,\s*[wx]0$|(ret|jmp|b)\b|UNFRAME|LEAVE")
BETWEEN = re.compile(r"pop\b|add\s+(rsp|sp)|ldp\b|lfence|mov\s+(dword|qword|byte)\s+\[|lea\s+r(?!ax|di)|add\s+rsp|push\b")


@rule("failed-counts-as-done", "whoever records or runs a graph looks whether it worked", "^(%s|%s|%s)$" % (SIDES["x86-64"], SIDES["AMD"], r"gpu/arm64/\w+\.(s|inc)"), exact=True)
def gpu_results(path, text):
    gas = path.startswith("gpu/arm64/")
    code = [x for x in asm(path, text) if x[3] and not DATA.match(x[3])]
    for i, (number, name, _, line) in enumerate(code):
        m = CALLS[gas].match(line)
        if m and m[1] in TELLS and re.match(r"call|bl\s", line):
            after = next((c for _, _, _, c in code[i + 1:i + 12] if not BETWEEN.match(c) or LOOKS.match(c)), "")
            if not LOOKS.match(after):
                yield number, "%s:%s" % (name, m[1])


ARM = "\n=== gpu/arm64/rec.s\n"
planted("gpu-ways", "gpu/bm/runtime/ops/graph.asm", ["f:\n    ret\ng:\n    ret" + ARM + "f:\n        bl      g\n        ret\ng:\n        ret\n",
        "f:\n    call    h\n    ret\nh:\n    ret\ng:\n    ret" + ARM + "f:\n        cbz     x0, k\n        ret\nk:\n        b       g\ng:\n        ret\n"],
        "f:\n    call    h\n    ret\nh:\n    jmp     g\ng:\n    ret" + ARM + "f:\ng:\n        ret\n")
planted("gpu-siblings", "gpu/bm/engine.asm", ["ml_send:\n    mov     eax,TOK_FAILED\n    ret\n", "f:\n    mov     rax,[rel g_ops+LO_STEP]\n    jmp     call_es\n"],
        "many_step:\n    call    h\n    ret\nh:\n    cmp     eax,TOK_FAILED\n    jmp     choose\nchoose:\n    ret\n")
planted("gpu-results", "gpu/bm/runtime/ops/draft.inc", ["f:\n    call    ops_end\n    lea     rdi,[rel g_pf]\n    call    ops_run\n    test    eax,eax\n    ret\n", "f:\n    call    ops_run\n    mov     eax,1\n    ret\n"],
        "f:\n    call    ops_end\n    test    rax,rax\n    jnz     .r\n    call    ops_run\n    pop     rbx\n    test    eax,eax\n.r:\n    ret\n")
