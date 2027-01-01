"""Every place where a host takes a result out of a card's memory, or a token, a probability or a vector out of a pass, with its look at it.

A pass that didn't run, or that lost its numbers on the way, leaves values that aren't finite, or zeros.  A token, a score or a vector made of
them looks like any other, so whoever takes one asks first whether it can be a result: finite, and not all the same number (result_ok, and what
comes to it; docs/EXACT.md, "Results that are not finite").  Asked for, in one function each:

  a card's result    a look behind it, before the next one is read, and something that hangs on the look's answer
  what is computed   out of scores, or sent as a vector: a look before it, and another one after each pass
  a chosen token     somebody compares it with -1, which is no token
  a look             has a look in it: a name alone looks at nothing

A place that looks otherwise, or that takes no result of a model, says so in host_looks.txt."""
import re

from base import asm, planted, rule

FILES = r"^(?!.*/tests/)(?:gpu/(?:bm/(?!kernels/)|vfio/|arm64/|metal/)|shared/(?:pick|jgpick|scores)\.|01-qwen3-inference/main\.|aarch64/(?:main|pick|jgpick|scores|logprobs)\.)"
CALL = r"(?:call|jmp|bl|b)\s+"
READS = re.compile(CALL + r"(?:fetch_logits|ops_dump_logits|pack_out_tok|nv_logits|nv_prefill|nv_step|prog_logits|prog_outs|w_logits)\b"
                   r"|.*\bg_ops\s*\+\s*LO_(?:HEAD|STEP)\b|LO_RUN\s+LO_(?:HEAD|STEP)\b|mov\s+\w+,\s*\[\w+\s*\+\s*MS_OUT\]")
TAKES = re.compile(CALL + r"(?:argmax_f32|softmax_avx2|sample_top_p|PICK_ARGMAX|PICK_SAMPLE)\b")
ONCE = re.compile(CALL + r"(?:rs_prep|pick_lp_prep|w_logits|wd_hidden)\b|(?:mov|or)\s+\w+,.*\bWT_HIDDEN\b")       # one look, one of these
PASSES = re.compile(CALL + r"(?:transformer_\w+|tfb_step|tfb_prefill|rs_forward|run_ids)\b")
LOOKS = re.compile(CALL + r"(?:result_ok|logits_ok|hidden_ok|pick_finite|PICK_FINITE|prog_ok|score_prep)\b")
CHOOSES = re.compile(CALL + r"(?:choose|ml_choose|pick_token|pick_next_token|spec_pick|ws_pick|w_pick)\b|.*\bFE_PICK\b")
NAMES = re.compile(r"(?:prog_run_prompt|logits_ok|hidden_ok|pick_finite|score_prep|choose|ml_choose|pick_token|pick_next_token|spec_pick|ws_pick|w_pick|fe_pick)$")
HANGS = re.compile(r"j(?!mp)\w+\s|cmov\w+\s|set\w+\s|stc\b|b\.\w+\s|cbn?z\s|tbn?z\s|csel\s|cset\s|ccmp\s")
NONE = re.compile(r"cmp\s+\w+,\s*-1$|cmn\s+\w+,\s*#1\b|tbnz\s+\w+,\s*#(?:31|63)\b|js\s")
ASKS = re.compile(r"(?:ws_after|ml_send)$")             # they get every chosen token of the slots, and compare it
NEAR = 7            # lines behind the look


def hangs(behind):
    """a branch on the look's answer, or it is handed on to the caller"""
    return any(map(HANGS.match, behind[:NEAR])) or any(re.match(r"ret\b", c) for c in behind[:NEAR - 2])


def functions(path, text):
    out = []
    for number, function, section, code in asm(path, text):
        if section == ".text" and not re.match(r"(?:%|\.)?(?:define|equ|extern|global|globl|type|size)\b", code):
            if not out or out[-1][0] != function:
                out.append((function, []))
            out[-1][1].append((number, code))
    return out


@rule("not a number", "where is the look at this result (finite, not all the same), and what hangs on it?", FILES + r"(?:.*\.)?(?:asm|inc|s)$", exact=True)
def host_looks(path, text):
    for function, code_lines in functions(path, text):
        waits, looked, looks = None, False, False
        for i, (number, code) in enumerate(code_lines):
            if ONCE.match(code) or TAKES.match(code):
                if not looked:
                    yield number, function
                looked = looked and not ONCE.match(code)
            if READS.match(code):
                if waits:
                    yield waits, function
                waits, looked = number, False
            elif PASSES.match(code):
                looked = False
            elif CHOOSES.match(code):
                waits, looked, looks = None, True, True
                if not re.match(r"(?:jmp|b)\s", code) and not NAMES.match(function) and not any(NONE.match(c) or re.match(CALL + r"ws_after\b", c) for _, c in code_lines):
                    yield number, function
            elif LOOKS.match(code) and (re.match(r"(?:jmp|b)\s", code) or hangs([c for _, c in code_lines[i + 1:]])):
                waits, looked, looks = None, True, True
        if waits:
            yield waits, function
        if NAMES.match(function) and not looks or ASKS.match(function) and not any(NONE.match(c) for _, c in code_lines):
            yield code_lines[0][0], function


planted("host-looks", "gpu/bm/x.asm", [
    "f:\n    call fetch_logits\n    mov rdi,[rel g_lhost]\n    ret\n",
    "f:\n    call fetch_logits\n    call logits_ok\n    mov rdi,[rel g_lhost]\n    rep movsd\n    mov ecx,eax\n    mov edx,3\n    call result\n    ret\n",
    "f:\n    call fetch_logits\n    call logits_ok\n    jz .no\n    call fetch_logits\n    ret\n",
    "f:\n    call fetch_logits\n    ret\ng:\n    call logits_ok\n    jz .no\n",
    "f:\n    mov rax,[rel g_ops+LO_STEP]\n    call call_es\n    mov [rel g_tok],eax\n    ret\n",
    "f:\n    call softmax_avx2\n    call log_f64\n    ret\n",
    "f:\n    call spec_pick\n    cmp eax,-1\n    je .no\n    call transformer_forward\n    call softmax_avx2\n    ret\n",
    "f:\n    call logits_ok\n    jz .no\n    call rs_prep\n    jmp .r\n.two:\n    call rs_prep\n.r: ret\n",
    "f:\n    call run_ids\n    mov esi,WT_HIDDEN\n    call result\n    ret\n",
    "f:\n    call pick_next_token\n    mov [rel g_tok],eax\n    ret\n",
    "logits_ok:\n    mov eax,1\n    ret\n",
    "ws_after:\n    mov [rbx+8],esi\n    ret\n"],
    "f:\n    call fetch_logits\n    call graph_failed\n    jnz .gone\n    call logits_ok\n    jz .no\n    mov esi,WT_HIDDEN\n    ret\n"
    "g:\n    mov rax,[rel g_ops+LO_STEP]\n    call call_es\n    call choose\n    cmp eax,-1\n    je .no\n    ret\n"
    "h:\n    call transformer_forward\n    call result_ok\n    test eax,eax\n    jz .no\n    jmp argmax_f32\nlogits_ok:\n    jmp result_ok\n%define LO_STEP 40\n")
