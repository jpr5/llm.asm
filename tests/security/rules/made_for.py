"""something recorded or kept is used again after what it was made for has changed.  Two searches:

  made-for    KEPT has what each engine keeps from one request, token or pass to the next (graphs, a prompt's rows, copies of a state), who goes on
              with it, and what it was made from: whoever goes on with it looks at all of that, by itself or in what it calls
  remembered  a variable that is a copy of another one (mov [a],[b]) and is compared with it later remembers what something was made for.
              Each stands in KEPT, with whoever goes on with the thing; one that isn't there is something kept that nobody has written down.
              remembered.txt has those that remember something else, and why

What a prompt was read with (whose it is, what steers it) goes into the owner that the server and the images make: TestOwnerOf, TestSteerChoice."""
import functools
import re

from base import asm, matching, planted, rule

CPU = r"shared/(keep\w*|longrope|jgfind)\.inc|01-qwen3-inference/main\.asm"
ARM = r"aarch64/(keep\w*|longrope|jgfind)\.inc|aarch64/main\.s"
SIDES = {"x86-64": CPU, "ARM64": ARM, "Mac": r"gpu/metal/cpukeep\.s|aarch64/(keep|keep_state)\.inc|gpu/metal/longrope\.inc",
         "GPU": r"gpu/bm/runtime/ops/(prog|graph)\.asm|gpu/bm/runtime/ops/(prefix|copies|draft|slots|longrope|steer)\.inc|shared/keep_same\.inc",
         "ARM64 GPU": r"gpu/arm64/prog_nv\.inc", "images": r"x86/baremetal/platform/keep\.asm", "ARM64 images": r"aarch64/baremetal/platform/keep\.s"}
# (side, what is kept, who goes on with it, what it was made from and what says whether it's still there: a function, a variable or a constant; a|b: one of them)
KEPT = [
    ("GPU", "the graphs of a written token", "run_decode dr_step", "pack_regime g_regime steer_lone steer_act steer_dec record_decode"),
    ("GPU", "and the long rotary factors in them", "run_decode", "lr_long lr_dec"),
    ("GPU", "the graph of a pass of several requests", "sl_same", "steer_act sl_segs sl_who pack_regime sl_mixed sl_sig sl_sig_dyn ops_dyn_n"),
    ("GPU", "a prompt's rows", "ops_keep", "kp_same PR_OWNER PR_OWNED PR_N pfx_ids lr_kind lr_long ops_failed fin_hit pfx_can ck_find"),
    ("ARM64 GPU", "the graph of a written token", "far_step", "g_far enc_reset record_step"),
    ("images", "whose a prompt is", "keep_owner", "c_ckey c_users g_st_pack GR_STEER GR_STRENGTH sha256_final"),
    ("ARM64 images", "whose a prompt is", "keep_owner", "c_ckey c_users GR_STEER GR_STRENGTH sha256_final"),
] + [row for side in ("x86-64", "ARM64", "Mac") for row in (
    (side, "a prompt's rows", "kp_begin", "kp_alike kp_mark kc_back kp_drop"),
    (side, "what tells whether they are this prompt's", "kp_alike", "lr_same|kp_kind KP_OWNER KP_IDS KP_N kp_who"),
    (side, "the copies of a state", "kc_back", "kc_pos kc_best kc_copy"))] + [row for side in ("x86-64", "ARM64") for row in (
        (side, "a prompt's rows in one of several caches", "km_look", "kp_alike kp_mark kc_best"),
        (side, "a cache's own words", "km_in", "km_cur kc_words km_kc KC_WORDS"),
        (side, "the tokens that were found last by their text", "jg_find_token", "jgf_of JGF_KEEP"),
        (side, "a guess-ahead's sequence", "run_spec", "spec_was spec_on"))]
FILES = "^(%s)$" % "|".join(sorted(set(SIDES.values())))
CALLS = re.compile(r"(?:call|bl|b|b\.\w+|j[a-z]+)\s+([A-Za-z_]\w*)$|cbn?z\s+\w+,\s*([A-Za-z_]\w*)$|tbn?z\s+\w+,\s*#\w+,\s*([A-Za-z_]\w*)$")
ENDS = re.compile(r"(?:ret|jmp|b|br)\b|UNFRAME")
WORD = re.compile(r"[A-Za-z_]\w*")


@functools.lru_cache(maxsize=1)
def steps(files):
    """{side: {function: (path, line, what it calls or goes on in, its words)}}"""
    out = {side: {} for side in SIDES}
    for path, text in files:
        for side, pattern in SIDES.items():
            if not re.fullmatch(pattern, path):
                continue
            last, ended = None, True
            for number, name, section, code in asm(path, text):
                if section != ".text" or not name or not code or code.startswith((".", "%", "global", "extern", "align")):
                    continue
                if name != last:
                    if not ended:
                        out[side][last][2].add(name)
                    last = name
                ended = bool(ENDS.match(code))
                _, _, calls, words = out[side].setdefault(name, (path, number, set(), set()))
                m = CALLS.match(code)
                calls.update(x for x in (m.groups() if m else ()) if x)
                words.update(WORD.findall(code))
    return out


def tree(path, text):
    text, *other = text.split("\n=== ")
    return matching(FILES, dict([(path, text)] + [o.split("\n", 1) for o in other]))


@rule("made-for-another", "whoever goes on with something that is kept looks at all that it was made from", FILES, exact=True)
def made_for(path, text):
    all_ = steps(tree(path, text))
    for side, what, who, needs in KEPT:
        for name in who.split():
            at, number, *_ = all_[side].get(name, ("", 0))
            if at != path:
                continue
            seen, words, todo = {name}, set(), [name]
            while todo:
                _, _, calls, mine = all_[side][todo.pop()]
                words |= mine
                more = {c for c in calls if c in all_[side]} - seen
                seen |= more
                todo += more
            for step in needs.split():
                if not words & set(step.split("|")):
                    yield number, "%s:%s" % (name, step)


# ---- a variable that remembers another one ----
REG = r"(?:r\w+|e[a-ds][xip]|[xw]\d+)"
VAR = r"(?:dword |qword )?\[(?:rel )?([A-Za-z_]\w*)\]"
LOADS = re.compile(r"mov (%s), ?%s$|(?:LDQ|LDW|LDRG|GETW|ldg|LDRW) (%s), ?([A-Za-z_]\w*)$" % (REG, VAR, REG))
STORES = re.compile(r"mov %s, ?(%s)$|(?:STQ|STW|SETG|STRG|SETW|stg|STRW) (%s), ?([A-Za-z_]\w*)$" % (VAR, REG, REG))
LOOKS = re.compile(r"cmp (%s), ?(.*)$" % REG)
WRITES = re.compile(r"\w+ (%s)\b" % REG)
READS = re.compile(r"cmp|test|push|cbn?z|tbn?z|st[rp]|tst")
ALL = r"^(gpu/(bm|arm64|metal|vfio)/(?!tests|.*/tests/)[\w/]*\w+\.(asm|s|inc)|shared/\w+\.(asm|inc)|aarch64/\w+\.(s|inc)|01-qwen3-inference/\w+\.asm|(x86|aarch64)/baremetal/(platform|engine)/\w+\.(asm|s|inc))$"


def wide(r):
    return "r" + r[1:] if r[0] == "e" else "x" + r[1:] if r[0] == "w" else re.sub(r"^(r\d+)d$", r"\1", r)


@functools.lru_cache(maxsize=1)
def pairs(files):
    """{(path, a copy, what it is a copy of): the line where it was copied}, for the copies that are compared with it"""
    copied, looked = {}, set()
    for path, text in files:
        regs, last = {}, None
        for number, name, section, code in asm(path, text):
            if section != ".text" or not code:
                continue
            if name != last:
                regs, last = {}, name
            code = re.sub(r"\s+", " ", code.strip())
            load, store, look = LOADS.match(code), STORES.match(code), LOOKS.match(code)
            if load and (load[2] or load[4]) and not re.fullmatch(REG, load[2] or load[4]):
                regs[wide(load[1] or load[3])] = load[2] or load[4]
            elif store:
                v, r = store[1] or store[4], wide(store[2] or store[3])
                if regs.get(r, v) != v:
                    copied.setdefault((v, regs[r]), (path, number))
            elif look:
                one, other = regs.get(wide(look[1])), re.fullmatch(VAR, look[2])
                other = other[1] if other else regs.get(wide(look[2])) if re.fullmatch(REG, look[2]) else None
                looked |= {(one, other), (other, one)}
            elif re.match(r"(call|bl) ", code):
                regs = {}
            else:
                m = WRITES.match(code)
                if m and not READS.match(code):
                    regs.pop(wide(m[1]), None)
    return {(path, *pair): number for pair, (path, number) in copied.items() if pair in looked}


@rule("made-for-another", "a variable that remembers another one, to be compared with it, stands in KEPT with what is kept for it", ALL, exact=True)
def remembered(path, text):
    head, *other = text.split("\n=== ")
    names = {w for *_, needs in KEPT for w in re.split(r"[ |]", needs)}
    for (at, copy, of), number in sorted(pairs(matching(ALL, dict([(path, head)] + [o.split("\n", 1) for o in other]))).items()):
        if at == path and copy not in names:
            yield number, "%s=%s" % (copy, of)


planted("made-for", "gpu/arm64/prog_nv.inc", ["far_step:\n        LDRG    x9, g_far\n        bl      record_step\n        ret\n", "far_step:\n        LDRG    x9, g_far\n        bl      enc_reset\n        ret\n"],
        "far_step:\n        LDRG    x9, g_far\n        cbz     x9, again\n        ret\nagain:\n        bl      enc_reset\n        b       record_step\n")
planted("remembered", "gpu/bm/runtime/ops/finite.inc", ["section .text\nf:\n    mov eax,[rel fin_kind]\n    mov [rel fin_was],eax\n    ret\ng:\n    mov eax,[rel fin_was]\n    cmp eax,[rel fin_kind]\n    ret\n",
        "section .text\nf:\n    mov rcx,[fin_kind]\n    mov [fin_was],rcx\n    ret\ng:\n    mov rax,[fin_kind]\n    mov rdx,[fin_was]\n    cmp rax,rdx\n    ret\n"],
        "section .text\nf:\n    mov eax,[rel fin_kind]\n    mov [rel fin_was],eax\n    ret\ng:\n    mov eax,[rel fin_was]\n    cmp eax,3\n    ret\n")
