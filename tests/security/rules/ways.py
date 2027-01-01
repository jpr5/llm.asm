"""one of several ways through the code lacks a step that the others have: the images without an operating system on both CPUs, function
by function.  Files that one CPU alone has (confidential VMs, GPUs, clocks) aren't compared, nor followed"""
import functools
import os
import re

import base
from base import asm, matching, planted, rule


FILES = r"^(x86|aarch64)/baremetal/platform/[^/]*\.(asm|s|inc)$"
# what only moves, compares or prints bytes, or gives memory: whether that is a call or a few lines is each file's own affair
PLAIN = set("k_memcpy k_memset k_memeq k_strlen k_streq k_strcaseeq k_atou k_atox kputs kputc kputu kputx efi_puts efi_putu efi_puthex plat_alloc efi_pages_alloc "
            "plat_clock_ns ob_s ob_c ob_u ob_m ob_json ob_q ob_f32 ob_f64 ob_to ob_need ob_full ob_hex ob_b64 msg_cat msg_dec msg_reset".split())
CALLS = {True: re.compile(r"(?:bl|b(?:\.\w+)?|cbn?z\s+\w+,|tbn?z\s+\w+,\s*#\w+,)\s+([A-Za-z_]\w*)$"), False: re.compile(r"(?:call|j[a-z]+)\s+([A-Za-z_]\w*)$")}
LEAVES = {True: re.compile(r"(ret|b|br|eret|LEAVE\w*|NEXT)\b(?!\.)"), False: re.compile(r"(ret|jmp|iretq|LEAVE\w*|NEXT)\b")}


@functools.lru_cache(maxsize=None)
def bare(text):
    """{label: the labels that have no line of their own in front of it}"""
    out, run = {}, []
    for line in text.split("\n"):
        m = re.match(r"([A-Za-z_]\w*):(.*)", line)
        if m:
            if run:
                out.setdefault(m[1], run)
            run = run + [m[1]] if re.fullmatch(r"[ \t]*(?:(?:;|//).*)?", m[2]) else []
        elif not re.fullmatch(r"[ \t]*(?:(?:;|//|\.type|\.global).*)?", line):
            run = []
    return out


@functools.lru_cache(maxsize=1)
def steps(files):
    """{cpu: {(file's name without its end, function): (path, line, the functions that it calls or goes on in)}}; a macro is
    followed like one, or counts as the function of its name"""
    out = {True: {}, False: {}}
    for path, text in files:
        arm, last, ended, stem = path.startswith("aarch64/"), None, True, os.path.basename(path).split(".")[0]
        for number, name, section, code in asm(path, text):
            if section != ".text" and not name.isupper() or not name or not code or code[0] in ".[" or re.match(r"%\w|(global|extern|align|section|default|bits|d[bwdq])\b", code):
                continue
            if name != last and not name.isupper():
                for before in [last] * (not ended) + bare(text).get(name, []):    # (one label right behind another, or nothing that leaves)
                    out[arm].setdefault((stem, before), (path, number, set()))[2].add(name)
            last, ended = (last, ended) if name.isupper() else (name, bool(LEAVES[arm].match(code)))
            _, _, mine = out[arm].setdefault((stem, name), (path, number, set()))
            m, word = CALLS[arm].match(code), code.split()[0]
            mine.update([m[1]] if m else [word, word.lower()] if word.isupper() else [])
    return out


def reached(calls, start, both):
    """the functions of `both` that a function calls, by itself or in functions of files that both CPUs have and that aren't in `both`"""
    names, stems = {}, {stem for stem, _ in both}
    for stem, name in calls:
        if stem in stems and (stem != "min" or start[0] == "min"):
            names.setdefault(name, []).append((stem, name))
    seen, got, todo = {start}, set(), [start]
    while todo:
        at = todo.pop()
        for name in calls[at][2]:
            to = [k for k in names.get(name, []) if k[0] == at[0]] or names.get(name, [])
            for k in to:
                if k in both:
                    got.add(name)
                elif k not in seen:
                    seen.add(k)
                    todo.append(k)
    return got


@functools.lru_cache(maxsize=1)
def apart(files):
    """{path: [(line, "function:step")]}: the steps that a function has on the other CPU and lacks in this file"""
    calls = steps(files)
    both = {k for k in set(calls[True]) & set(calls[False]) if not k[1].isupper()}
    out = {}
    for key in both:
        has = {arm: reached(calls[arm], key, both) - {key[1]} for arm in (True, False)}
        for arm in (True, False):
            path, number, _ = calls[arm][key]
            for step in sorted(has[not arm] - has[arm] - PLAIN):
                out.setdefault(path, []).append((number, "%s:%s" % (key[1], step)))
    return out


@rule("one-way-lacks-a-step", "a function that both CPUs' no-OS images have takes the same steps on both", FILES, exact=True)
def ways(path, text):
    text, *other = text.split("\n=== ")            # (planted(): the other CPU's file behind the first)
    files = matching(FILES, dict([(path, text)] + [o.split("\n", 1) for o in other]))
    yield from sorted(apart(files).get(path, []))


ARM = "\n=== aarch64/baremetal/platform/x.s\n"
planted("ways", "x86/baremetal/platform/x.asm", ["f:\n    ret\ng:\n    ret" + ARM + "f:\n        bl      g\n        ret\ng:\n        ret\n",
        "f:\n    call    h\n    ret\nh:\n    ret\ng:\n    ret" + ARM + "f:\n        cbz     x0, k\n        ret\nk:\n        b       g\ng:\n        ret\n"],
        "f:\n    call    h\n    ret\nh:\n    jmp     g\ng:\n    ret" + ARM + "f:\ng:\n        ret\n")


# ---- ways of one image among themselves ----
SIBLINGS = [("api_chat", "api_vec", "api_decide"), ("job_finalize", "vec_finalize", "decide_finalize"), ("ena_probe", "gvnic_probe", "virtio_net_probe"),
            ("plat_reset", "plat_exit", "power_off", "wd_fire")]


@functools.lru_cache(maxsize=1)
def lacking(files):
    """{path: [(line, "function:step")]}: what all the others of a group do, by themselves or in what they call, and this one doesn't"""
    out = {}
    for arm, calls in steps(files).items():
        names = {}
        for stem, name in calls:
            if stem != "min" and not stem.endswith("none"):         # (what stands there in an image without a module does none of it)
                names.setdefault(name, []).append((stem, name))

        def does(key):
            seen, todo = {key}, [key]
            while todo:
                at = todo.pop()
                for name in calls[at][2]:
                    for k in [k for k in names.get(name, []) if k[0] == at[0]] or names.get(name, []):
                        if k not in seen:
                            seen.add(k)
                            todo.append(k)
            return {k[1] for k in seen if not k[1].isupper()} - PLAIN
        for group in SIBLINGS:
            did = {k: does(k) for name in group for k in names.get(name, [])}
            for key, mine in did.items():
                others = [s for k, s in did.items() if k != key]
                for step in sorted(set.intersection(*others) - mine - set(group) if len(others) > 1 else ()):
                    out.setdefault(calls[key][0], []).append((calls[key][1], "%s:%s" % (key[1], step)))
    return out


@rule("one-way-lacks-a-step", "what all the other ways of a group do (requests with a body, their answers, cards at the start, restarts), this one does too", FILES, exact=True)
def siblings(path, text):
    yield from sorted(lacking(matching(FILES, {path: text})).get(path, []))


HEAD, TAIL = "section .text\n", "    ret\n"
planted("siblings", "x86/baremetal/platform/power.asm", [HEAD + "plat_reset:\n    call    cut\n" + TAIL + "plat_exit:\n    call    cut\n" + TAIL + "wd_fire:\n    call    cut\n" + TAIL + "cut:\n" + TAIL + "power_off:\n    call    psci\n" + TAIL + "psci:\n" + TAIL,
        HEAD + "api_chat:\n    call    look\n" + TAIL + "api_vec:\n    jmp     look\napi_decide:\n" + TAIL + "look:\n" + TAIL],
        HEAD + "plat_reset:\n    call    cut\n" + TAIL + "plat_exit:\n    jmp     plat_reset\nwd_fire:\n    jmp     plat_reset\npower_off:\n    call    more\n" + TAIL + "more:\n    call    plat_exit\n" + TAIL + "cut:\n" + TAIL)
base.IN_THE_TREE += [("siblings", "aarch64/baremetal/platform/power.s", "        blr     x9                              // (tpm.s)\n", "        ret\nrest_of_it:\n"),
                     ("ways", "aarch64/baremetal/platform/embed.inc", "        sub     x1, x27, x26\n", "        ret\nrest_of_it:\n")]
