#!/usr/bin/env python3
"""test_draft.py TIEOPS-TRACE [CASE...]: drafting (docs/QWEN4.md "Drafting") changes no logit, without a GPU.
test_draft.py --save FILE: the small model file alone, its table as FILE.ple.

tieops on the tracing driver with TRACE_DATA=1 (scripts/gpu/trace/link.sh) reads a prompt and writes tokens with
TIE_DRAFT=1, its launches run on the SASS emulator (scripts/gpu/xemu/replay.py), and what every argmax reads is
compared with the contract's reference (tests/exact/ref/model.py), byte for byte: a step's logits, those of the
second token (the one drafted, right or wrong) and the draft block's own.  The file is small, with the types and
grouping of Unsloth's UD-IQ4_XS of Qwen4-35B-A3B, its draft block's matrices Q5_K.

CODE: the tieops whose kernels run in place of the trace's, by name: for a Blackwell build (scripts/gpu/draft.sh kernels120), whose
kernels the emulator reads in their sm_86 form.

DRAFT_TMP: a folder to work in, kept.  DRAFT_JOBS: the emulator's processes.  DRAFT_RUN: what runs an x86-64 program
(qemu-x86_64 on another machine).

The tracing driver computes nothing, so the host reads token 0 each time and drafts 0: every draft is right, but
those that TIE_DRAFT_MISS changes to 1.
  CASE  LEN[:CHUNK]+N[/MISS][,fast][,second]: a prompt of LEN made-up ids in chunks of CHUNK, N tokens after its
        first, every MISSth draft wrong (0: none).  fast: fast mode, whose reference is itself without drafts: a step's logits and
        those after a right draft have to be the same bytes.  idx: a file whose indexer keeps 16 cells and not every one.
        wide: a file with the real one's 16 query heads on 2 KV heads (fast mode has kernels of its own for them: from position 256 on
        one token's positions are shared out, and past the indexer's limit).  four: passes of four tokens, not two.  rest: three steps without drafts after each wrong one, in
        which the draft block reads nothing; its own logits afterwards are compared, too.  second: where lanes run side by side, the emulator
        runs the second one's launches first (without it, the first's).  Either way a launch must not touch what one
        beside it wrote
"""
import copy
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "tests/exact"), os.path.join(ROOT, "tests/exact/ref")]
import model as R  # noqa: E402
import models_test as MT  # noqa: E402

CASES = ["3+3", "5:4+4/2", "20:16+4/2", "3+3,second", "3+3,fast", "5:4+3/2,fast", "33+6/2,idx", "33+4,idx,second", "33+4/2,fast,idx,wide", "260+3,fast,wide",
         "3+9,four", "5:4+9/3,four", "5:4+9/7,four,second", "3+9/5,fast,four", "33+9/4,idx,four", "33+6/3,fast,idx,wide,four", "260+5/2,fast,wide,four",
         # Qwen3.5's: dense, a mixture; ud: the block in the types of Unsloth's files (Q8_0, Q6_K); q80: the whole file in Q8_0; mix: the block
         # in types that become others while the file loads
         "3+3,q35", "5:4+4/2,q35", "3+3,q35,ud,second", "3+3,q35,fast", "5:4+9/3,q35,four", "3+9/5,q35,ud,fast,four",
         "3+3,q35,q80,second", "3+3,q35,q80,fast", "3+3,q35,mix,second", "3+3,q35,mix,fast",
         "5:4+4/2,q36", "3+3,q36,ud,second", "5:4+8/2,q35,rest", "3+8/2,rest", "5:4+9/3,q36,four", "3+9/5,q36,ud,fast,four"]
N, NF = 512, 256                                        # logits compared; fast mode's head has 4 a CTA


def gguf(idx=False, wide=False):
    q5, block = MT.Q5K, {}
    for n in ("attn_k", "attn_output", "attn_q", "attn_v", "ffn_down_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_shexp", "ffn_gate_shexp",
              "ffn_up_shexp", "hc_attn_down_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_up", "nextn.eh_proj", "nextn.hc_head_down",
              "nextn.hc_head_up"):
        block["_l4__" + n] = q5
    return MT.qwen4(shape=dict(dim=512, heads=16 if wide else 8, kv_heads=2 if wide else 1, head_dim=256, rot=64, per=2,
                               top_k=16 if idx else 1024 if wide else 64, ih=4 if idx else 2), table=MT.IQ4NL, **block, ffn_gate_exps=MT.IQ4XS,
                    ffn_up_exps=MT.IQ4XS, ffn_down_exps=MT.Q4K, attn_qkv_gate=q5, hc_attn_up=MT.Q6K, hc_ffn_up=MT.Q6K, ple_key=MT.BF16T,
                    ple_value=MT.BF16T, token_embd=q5, output=MT.Q6K)


def gguf35(moe, ud, fast, q80=False, mix=False):
    """Qwen3.5's, whose block is an attention layer behind the last (nextn_predict_layers)"""
    q4, q5, q6, q8 = MT.Q4K, MT.Q5K, MT.Q6K, MT.Q8
    hk, hv = (16, 32) if fast else (5, 10)              # (fast mode has kernels for groups of 16 alone, and for mixtures from 1,024 on)
    if moe:
        n = 6                                           # (its layers)
        block = dict(attn_k=q8, attn_output=q8, attn_q=q8, attn_v=q8, ffn_down_shexp=q8, ffn_gate_shexp=q8, ffn_up_shexp=q8, ffn_gate_inp=MT.BF16T, ffn_gate_inp_shexp=MT.BF16T, **{"nextn.eh_proj": q8}) if ud else {"nextn.eh_proj": q4}
        return MT.qwen_moe("qwen36", (q4, q5), dim=1024 if fast else 768, layers=n, heads=8, kv_heads=1, head_dim=256, rot=64, hk=hk, hv=hv, E=24, used=7, F=256, Fs=512,
                           interval=3, head=q6, mtp=1, mtypes=dict({"blk.%d.ffn_down_exps.weight" % l: q6 for l in (1, 4)},       # (as in
                           # Unsloth's UD-Q4_K_M, whose layers 34, 38 and 39 have such ones)
                                                                                   **{"blk.%d.%s.weight" % (n, k): t for k, t in block.items()}))
    n = 6
    if q80:                                             # (every matrix in Q8_0, the layer's, the embedding and the head too)
        return MT.qwen35(shape=(512, 1024, n, 8, 4, 256), interval=3, rot=64, lin_heads=hv, key_heads=hk, head=q8, mtp=1, mtypes=dict.fromkeys(MT.K4, q8))
    if mix:                                             # (types that no kernel reads: ggml-org's files have the layer in Q4_0 or BF16)
        block = dict(attn_k=MT.Q40, attn_output=q5, attn_q=MT.BF16T, attn_v=MT.Q40, ffn_down=q5, ffn_gate=MT.BF16T, ffn_up=MT.BF16T, **{"nextn.eh_proj": MT.Q40})
    else:
        block = dict(attn_k=q8, attn_output=q6, attn_q=q6, attn_v=q8, ffn_down=q6, ffn_gate=q6, ffn_up=q6, **{"nextn.eh_proj": q6}) if ud else \
            dict(attn_k=q4, attn_output=q4, attn_q=q4, attn_v=q6, ffn_down=q6, ffn_gate=q4, ffn_up=q4, **{"nextn.eh_proj": q4})
    return MT.qwen35(shape=(512, 1024, n, 8, 4, 256), interval=3, rot=64, lin_heads=hv, key_heads=hk, head=q6, mtp=1,
                     mtypes=dict(MT.K4, **{"blk.%d.%s.weight" % (n, k): t for k, t in block.items()}))


class Ref:
    """Logits after a sequence, and the draft block's after its last token but one, each computed once."""

    def __init__(self, path):
        self.m = R.Model(path)
        self.m.draft_block()
        self.at = {(): (self.state(True), None, None, [])}
        self.fresh = {k: copy.deepcopy(v) for k, v in self.m.__dict__.items() if k in ("pos", "state", "toks", "phist")}

    def state(self, new=False):
        if new:
            self.m.start()
        return copy.deepcopy({k: v for k, v in self.m.__dict__.items() if k in ("pos", "state", "toks", "phist")})

    def seq(self, ids):
        ids = tuple(ids)
        if ids not in self.at:
            st, _, res, dst = self.seq(ids[:-1])
            self.m.__dict__.update(copy.deepcopy(st))
            dst, d = copy.deepcopy(dst), None
            if res is not None:                         # the block reads the streams before with this token
                d = self.m.draft(res, ids[-1], len(ids) - 2, dst)
            z = self.m.step(ids[-1])
            self.at[ids] = self.state(), (z, d), self.m.last, dst
        return self.at[ids]

    def logits(self, ids):
        return self.seq(ids)[1][0]

    def draft(self, ids):
        return self.seq(ids)[1][1]

    def draft_of(self, ids, read):
        """The block's logits after the last of ids where it has read those of the places `read` alone, each at the next position of its own."""
        last = [self.seq(ids[:q])[2] for q in read]     # (the streams behind the token before each)
        self.m.__dict__.update(copy.deepcopy(self.fresh))
        st = []
        for k, q in enumerate(read):
            z = self.m.draft(last[k], ids[q], k, st)
        return z


def resting(ref, ids, steps, miss, rest):
    """As expected(), passes of two tokens, with `rest` steps after each wrong draft in which the draft block reads nothing."""
    seq, pend, n, wait, wrong = list(ids), [], 0, 0, False
    out, read, seen = [("the prompt", ref.logits(seq))], list(range(1, len(seq))), len(seq)
    for i in range(steps):
        seq.append(0)
        if pend and pend.pop(0) == 0:
            continue
        if wait == 0 and wrong:
            wait = rest
        elif wait:
            wait -= 1
        wrong, pend = False, []
        if wait:
            seen = len(seq)
            out.append(("token %d, at rest" % (i + 1), ref.logits(seq)))
            continue
        read += range(seen, len(seq))
        seen, n = len(seq), n + 1
        wrong = bool(miss) and n % miss == 0
        pend = [int(wrong)]
        out += [("the draft at %d, the block having read %d" % (len(seq), len(read)), ref.draft_of(seq, read)), ("token %d" % (i + 1), ref.logits(seq)),
                ("token %d, drafted %s" % (i + 2, "wrong" if wrong else "right"), ref.logits(seq + pend))]
    return out


def expected(ref, ids, steps, miss, rows=2, second=False):
    """What each argmax reads, in the order the engine runs them: the drafts, then the pass's rows."""
    seq, pend, n = list(ids), [], 0
    out = [("the prompt", ref.logits(seq))]
    for i in range(steps):
        seq.append(0)
        if pend and pend.pop(0) == 0:                   # the token drafted: its row ran already
            continue
        pend = [int(bool(miss) and k % miss == 0) for k in range(n + 1, n + rows)]
        n += rows - 1
        out += [("the draft at %d" % len(seq), ref.draft(seq))]
        out += [("draft %d at %d" % (k + 2, len(seq)), None) for k in range(rows - 2)]      # (on the block's own streams: a guess)
        z = [("token %d" % (i + 1), ref.logits(seq))]
        z += [("token %d, drafted %s" % (i + 2 + k, "right" if not any(pend[:k + 1]) else "wrong"), ref.logits(seq + pend[:k + 1])) for k in range(rows - 1)]
        if second:                                      # (the second lane's argmax is the first to run)
            z[:2] = z[1::-1]
        out += z
    return out


def replay(tie, d, ids, stops, more=(), ctas=64):
    """The launches of d/trace.bin on the emulator: what each of the first `stops` argmaxes reads."""
    with open(os.path.join(d, "ids0"), "w") as f:
        f.write(",".join(map(str, ids + [0, 1])))
    for f in os.listdir(d):
        if re.fullmatch(r"z(\.\d+)?", f):
            os.remove(os.path.join(d, f))
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/gpu/xemu/replay.py"), tie, os.path.join(d, "trace.bin"), "--head-ctas", str(ctas),
                        "--ids", os.path.join(d, "ids0"), "--made", os.path.join(d, "made"), "--stop-at-argmax", str(stops),
                        "--logits", os.path.join(d, "z"), "--jobs", os.environ.get("DRAFT_JOBS") or str(os.cpu_count())] + (["-v"] if os.environ.get("DRAFT_V") else []) +
                       (["--code", os.environ["CODE"]] if "CODE" in os.environ else []) + list(more), capture_output=True, text=True)
    if os.environ.get("DRAFT_V"):
        print(r.stdout)
    if r.returncode:
        raise RuntimeError("replay: " + (r.stdout + r.stderr)[-1500:])
    return [np.fromfile(os.path.join(d, "z" + ("" if i + 1 == stops else ".%d" % (i + 1))), np.uint32)[:N] for i in range(stops)]


def tieops(tie, path, d, ids, ch, steps, **env):
    with open(os.path.join(d, "ids"), "w") as f:
        f.write(",".join(map(str, ids)))
    r = subprocess.run(os.environ.get("DRAFT_RUN", "").split() + [tie, path, "ids", "ids", str(steps + 1)], cwd=d, capture_output=True, text=True,
                       env=dict(os.environ, **({"TIE_PLE_PATH": path + ".ple"} if os.path.exists(path + ".ple") else {}), TIE_MAX_SEQ="64" if len(ids) + steps < 60 else "512", TIE_CHUNK=str(ch), **env))
    if r.returncode or ("TIE_DRAFT" in env) != ("drafting with" in r.stderr):
        raise RuntimeError("tieops: " + r.stderr[-600:])
    return r.stderr


class Itself:
    """Fast mode without drafts as the reference: tokens 0 after the prompt, a decode step each."""

    def __init__(self, tie, path, d, ids, ch, steps):
        tieops(tie, path, d, ids, ch, steps, TIE_FAST="t")
        self.n, self.z = len(ids), replay(tie, d, ids, steps + 1, ["--no-noise"])

    def logits(self, ids):
        i = len(ids) - self.n
        return None if any(ids[self.n:]) or i >= len(self.z) else self.z[i]

    def draft(self, ids):
        return None


def save(path, how=()):
    if "q35" in how or "q36" in how:
        with open(path, "wb") as f:
            f.write(gguf35("q36" in how, "ud" in how, "fast" in how, "q80" in how, "mix" in how))
        return
    main_, table = gguf("idx" in how, "wide" in how)
    with open(path, "wb") as f, open(path + ".ple", "wb") as g:
        f.write(main_)
        g.write(table)


def main():
    if sys.argv[1] == "--save":
        return save(sys.argv[2])
    tie, cases = os.path.abspath(sys.argv[1]), sys.argv[2:] or [c for c in CASES if "CODE" not in os.environ or "q3" in c]
    d = os.environ.get("DRAFT_TMP") or tempfile.mkdtemp()
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "draft.gguf")
    save(path)
    R.load(build_dir=os.path.join(d, "lib"))
    refs, bad, plain = {}, 0, path
    for c in cases:
        c, *how = c.split(",")
        ln, ch, steps, miss = re.fullmatch(r"(\d+)(?::(\d+))?\+(\d+)(?:/(\d+))?", c).groups()
        ln, ch, steps, miss = int(ln), int(ch or 512), int(steps), int(miss or 0)
        ids = [(i * 7919 + 1013) % 150000 + 300 for i in range(ln)]
        c, rows = " ".join([c] + how), 4 if "four" in how else 2
        path = plain + "".join("-" + w for w in how if w in ("idx", "wide", "q35", "q36", "ud", "q80", "mix") or w == "fast" and "q3" in "".join(how))
        if not os.path.exists(path):
            save(path, how)
        try:
            if "fast" in how:
                want = expected(Itself(tie, path, d, ids, ch, steps), ids, steps, miss, rows, "second" in how)
            else:
                refs[path] = refs.get(path) or Ref(path)
                want = resting(refs[path], ids, steps, miss, 3) if "rest" in how else expected(refs[path], ids, steps, miss, rows, "second" in how)
            if "idx" in how:                          # the draft block attends every cell here: a guess, not the reference's
                want = [(w, None if w.startswith("the draft") else z) for w, z in want]
            said = tieops(tie, path, d, ids, ch, steps, TIE_DRAFT="1", TIE_DRAFT_MISS=str(miss), TIE_DRAFT_ROWS=str(rows + (256 * 3 if "rest" in how else 0)),
                          **({"TIE_FAST": "t"} if "fast" in how else {"TIE_EXACT": "t"}))
            got = replay(tie, d, ids, len(want), (["--last-first"] if "second" in how else []) + (["--no-noise"] if "fast" in how else []),
                         128 if "q35" in how or "CODE" in os.environ else 64)       # (the dense files' exact head has 4 rows a CTA, the others' 8; Blackwell's has 4 for both)
        except RuntimeError as e:
            print("FAIL  %s: %s" % (c, e), flush=True)
            bad += 1
            continue
        for (what, z), g in zip(want, got):
            n = NF if "fast" in how else N
            if z is None:                           # no reference for the layer's own scores here: they are numbers at least
                same = len(g[:n]) == n and g[:n].any() and np.isfinite(g[:n].view(np.float32)).all()
                bad += not same
                print("%s  %s: %s: scores that are numbers" % ("ok  " if same else "FAIL", c, what), flush=True)
                continue
            w, g = np.ascontiguousarray(z).view(np.uint32)[:n], g[:n]
            same = len(g) == n and g.any() and (g == w).all()
            bad += not same
            print("%s  %s: %s%s" % ("ok  " if same else "FAIL", c, what, "" if same else ": %d of %d logits differ, by up to %.3g" % (
                (g != w).sum(), n, np.abs(g.view(np.float32) - w.view(np.float32)).max())), flush=True)
        print("      %s: %s" % (c, ", ".join(re.findall(r"^drafts: .*", said, re.M))), flush=True)
    print("test_draft: %s" % ("%d wrong" % bad if bad else "every logit as without drafts"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
