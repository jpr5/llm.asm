"""The kind left-from-before, for the GPU engines' readers: what one request sets lies in its record (gpu/bm/reader_rules.inc) or its slot's, which
one place clears whatever the request's end was.  A name outside of them that the readers write once the engine has started has its reason in
request_gpu.txt.  A new variable that a request sets goes into the list, and then it is cleared."""
import re

from base import TREE, asm, planted, rule

RECORD = "gpu/bm/reader_rules.inc"
# what runs before the first frame: these write what the engine is, not what a request says
START = re.compile(r"lv_\w+|engine_(load|init|info|slots|steer|front|file_ctx)|many_init|mg_init|fe_(init|room|ready|user_init|why)|arch_\w+|read_\w*args|opt_\w+|load_(model|blob)|map_ple|"
                   r"read_steer|send_ready|ctx_cfg|front_init|fill_env|parse_options|gguf_alloc")
WRITE = re.compile(r"(?:mov\w*|add|sub|or|and|xor|inc|dec|not|neg|xchg|set\w+)\s+(?:[a-z]+ )?\[rel (\w+)[^\]]*\]")
ADDRESS = re.compile(r"lea\s+(r\w+),\s*\[rel (\w+)[^\]]*\]$")
THROUGH = re.compile(r"(?:mov\w*|add|sub|or|and|xor|inc|dec|not|neg|xchg|set\w+)\s+(?:[a-z]+ )?\[(r\w+)\b")
STRING = re.compile(r"rep\s+(?:stos|movs)|stos[bdwq]|movs[bdwq]$")


def fields(text):
    return set(re.findall(r"^\s*RQ_(?:FIELD|FRONT|WORKER) (\w+), ", TREE.get(RECORD, "") + "\n" + text, re.M))


@rule("left-from-before", "what a request sets in a GPU engine lies in its record, which every end of a request clears (gpu/bm/reader_rules.inc)?",
      r"^gpu/(vfio/worker\.asm|bm/(engine\.asm|front\.asm|frames\.inc|many\.inc|many_guess\.inc|request\.inc))$", exact=True)
def request_gpu(path, text):
    known, regs, was = fields(text), {}, None
    for number, function, _, code in asm(path, text):
        if function != was:
            regs, was = {}, function
        if START.fullmatch(function):
            continue
        code = re.sub(r"\s+", " ", code.strip())
        m = ADDRESS.match(code)
        if m:
            regs[m[1]] = m[2]
            continue
        m, t = WRITE.match(code), THROUGH.match(code)
        name = m[1] if m else regs.get(t[1]) if t else regs.get("rdi") if STRING.match(code) else None
        if name and name not in known and name != "rq_rec":
            yield number, name
        for r in re.findall(r"^(?:mov|lea|pop|xor|movzx) (r\w+)", code):
            regs.pop(r, None)


planted("request-gpu", "gpu/bm/frames.inc", ["frame_read:\n    mov [rel g_newly],eax\n", "frame_read:\n    lea rdi,[rel g_newly]\n    rep movsb\n"],
        "RQ_FIELD g_n, 8\nframe_read:\n    mov [rel g_n],rax\n    cmp dword [rel g_newly],0\n")
