"""one of several ways through the code lacks a step that the others have: the two CPU engines, function by function.  What a function of one CPU's
engine calls, by itself or in functions that only that CPU has, the function of the same name on the other CPU reaches, too, on whatever way.
What only computes isn't compared here, nor the files that do nothing else (a family's layers, the products of matrices): the exact tests hold
those byte for byte on both CPUs.  Nor are the gate and the readers of a model file: tests/gate and tests/readers hold them against each other, number by number"""
import functools
import os
import re

import base
from base import asm, matching, planted, rule
from ways import PLAIN, steps

NOT = r"(?:test_\w+|matmul\w*|mx|moe|mm\w*|q[48]\w*|deepseek|gemma|gptoss|inkling|qwen4|sf_\w+|math|ds_\w+|gelu\w*|gguf\w*|model_gate)"
FILES = r"^(?:01-qwen3-inference/main\.asm|(?:shared|aarch64)/(?!%s\.)\w+\.(?:asm|inc|s))$" % NOT
COMPUTES = re.compile(r"_(avx2|avx512|range|scalar|f64|f32)$|^(tp_|matmul_|fast_|dequant_|quantize_|softmax|sigmoid|silu|rmsnorm|argmax|saxpy|dot_|l2norm|scale_|vec_add|exp_|log_|arch_"
                      r"|compute_rope|init_rope|rope_|gqa_|mat|sample_top_p|ds_|q4_|gm_|ga_|go_|ik_|ssm_|moe_)")
SYSTEM = re.compile(r"mov\s+(?:x8,\s*#|[er]ax,\s*)SYS_(\w+)")
KINDS = re.compile(r"\bGL(?:TO)?(?:\(|\s+)(\w+)\)?")      # guess_rows.inc: that function of the guessing layer's kind which is there
WORD = re.compile(r"(?<![\w.])[A-Za-z_]\w*")


@functools.lru_cache(maxsize=1)
def edges(files):
    """{cpu: {(file's name, function): (path, line, what it names)}}: every function that a line of it names (a call, a jump, an address for a job of
    the threads, a macro's argument), the function that a .Llabel of the ARM64 files lies in, and each system call"""
    calls, places = steps(files), {}
    for path, text in files:
        for number, name, _, code in asm(path, text):
            pass
        cur = ""
        for line in text.split("\n"):
            m = re.match(r"([A-Za-z_]\w*):", line)
            cur = m[1] if m else cur
            m = re.match(r"(\.L\w+):", line)
            if m:
                places[path, m[1]] = cur
    there = {arm: {name for _, name in calls[arm]} for arm in calls}
    for path, text in files:
        arm, stem = path.startswith("aarch64/"), os.path.basename(path).split(".")[0]
        for _, name, _, code in asm(path, text):
            if (stem, name) not in calls[arm] or re.match(r"%|\.|extern|global|section", code):
                continue
            mine = calls[arm][stem, name][2]
            code = KINDS.sub(r"call mtp_\1, gmm_\1", code)
            mine.update(w for w in WORD.findall(code)[1:] if w in there[arm] and w != name)
            mine.update(places[path, w] for w in re.findall(r"\.L\w+", code) if places.get((path, w), name) != name)
            m = SYSTEM.match(code)
            mine.update(["sys_" + m[1]] if m else [])
    return calls


def reach(calls, start, stop):
    """what a function gets to; stop: not on through these"""
    at = {}
    for stem, name in calls:
        at.setdefault(name, []).append((stem, name))
    seen, got, todo = {start}, set(), [start]
    while todo:
        key = todo.pop()
        for name in calls[key][2]:
            to = [k for k in at.get(name, []) if k[0] == key[0]] or at.get(name, [])
            if name.startswith("sys_") or any(k in stop for k in to) or not stop:
                got.add(name)
            for k in to:
                if k not in seen and k not in stop:
                    seen.add(k)
                    todo.append(k)
    return got


@functools.lru_cache(maxsize=1)
def apart(files):
    calls = edges(files)
    both = {k for k in set(calls[True]) & set(calls[False]) if not k[1].isupper()}
    out = {}
    for key in both:
        for arm in (True, False):
            has = reach(calls[not arm], key, both) - {key[1]} - PLAIN
            lacks = {s for s in has if not COMPUTES.search(s)} - reach(calls[arm], key, frozenset())
            path, number, _ = calls[arm][key]
            out.setdefault(path, []).extend((number, "%s:%s" % (key[1], s)) for s in sorted(lacks))
    return out


@rule("one-way-lacks-a-step", "a function that both CPU engines have takes the same steps on both", FILES, exact=True)
def engine_ways(path, text):
    text, *other = text.split("\n=== ")            # (planted(): the other CPU's file behind the first)
    files = matching(FILES, dict([(path, text)] + [o.split("\n", 1) for o in other]))
    yield from sorted(apart(files).get(path, []))


ARM = "\n=== aarch64/x.s\n"
planted("engine-ways", "shared/x.asm", ["f:\n    ret\ng:\n    ret" + ARM + "f:\n        bl      g\n        ret\ng:\n        ret\n",
        "f:\n    call    h\n    ret\nh:\n    ret\ng:\n    ret" + ARM + "f:\n        cbz     x0, .Lbad\n        ret\ng:\n        ret\n.Lbad:\n        ret\n",
        "f:\n    ret" + ARM + "f:\n        mov     x8, #SYS_munmap\n        svc     #0\n        ret\n"],
        "f:\n    lea     rdi, [rel g]\n    ret\ng:\n    jmp     h\nh:\n    ret" + ARM + "f:\n        bl      g\n        bl      h\n        ret\ng:\n        b       h\nh:\n        ret\n")
base.IN_THE_TREE += [("engine-ways", "aarch64/keep_state.inc", "        LDQ     x0, kc_mem\n", "        ret\nrest_of_it:\n")]
