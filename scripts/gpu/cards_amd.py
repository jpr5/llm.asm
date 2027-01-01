"""cards_amd.py -- what the V710's container asks before it touches the card (gpu/bm/amd/family.asm, family_check).  scripts/gpu/cards.py --write and
--check call it.  gpu/bm/amd/ran_v710.inc: the V710's column of server/internal/cards/cards.tsv; gpu/bm/amd/shapes_v710.inc: gpu/bm/amd/shapes.tsv.

A row of the table is one or more here, in the table's order; the first that fits a file decides, and no row, or one that says N, K, B or --, means no."""
import itertools
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INC = os.path.join(ROOT, "gpu", "bm", "amd", "ran_v710.inc")
SHAPES, SHAPES_INC = os.path.join(ROOT, "gpu", "bm", "amd", "shapes.tsv"), os.path.join(ROOT, "gpu", "bm", "amd", "shapes_v710.inc")
# a shape's numbers: the keys behind the architecture's name; vocab is the embedding's rows
NUMBERS = {"layers": "block_count", "width": "embedding_length", "ff": "feed_forward_length", "heads": "attention.head_count", "kv_heads": "attention.head_count_kv",
           "head": "attention.key_length", "value_head": "attention.value_length", "conv": "ssm.conv_kernel", "state": "ssm.state_size", "key_groups": "ssm.group_count",
           "value_groups": "ssm.time_step_rank", "inner": "ssm.inner_size", "every": "full_attention_interval", "rotated": "rope.dimension_count",
           "mtp": "nextn_predict_layers", "experts": "expert_count", "used": "expert_used_count", "expert_ff": "expert_feed_forward_length",
           "shared_ff": "expert_shared_feed_forward_length"}
KNOWN = {"width", "vocab", "heads", "mtp", "ropescale", "alpha"}        # the kinds that family_check reads


def lines(table, types):
    """the file's text.  types: {ggml's number: name}"""
    number = {name: n for n, name in types.items()}
    o = ["; made by scripts/gpu/cards.py --write from server/internal/cards/cards.tsv, which says what has run on which card: change it there",
         "; general.architecture; width, vocabulary, query heads a KV head (a bit each), layers for drafts and 1, scaling, ssm_alpha's type and 1, modes; types it may have, has to have"]
    rows = [r for r in table.rows if r.what == "start"]
    starts = {r.family for r in rows if set(r.cells["V710"]) & set("ROS")}
    for r in rows:
        if r.family not in starts:                      # (no row at all says no, too)
            continue
        if set(r.need) - KNOWN:
            raise SystemExit("cards_amd.py: family_check doesn't read %s (cards.tsv:%d)" % (", ".join(sorted(set(r.need) - KNOWN)), r.at))
        if len(r.family) > 15:
            raise SystemExit("cards_amd.py: %s is too long a name" % r.family)
        modes = sum(bit for bit, cell in zip((1, 2), r.cells["V710"]) if cell in "ROS")
        heads = sum(1 << int(h) for h in r.need.get("heads", "").split("|") if h)
        scale = {"no": 1, "yes": 2}.get(r.need.get("ropescale"), 0)
        alpha = number[r.need["alpha"]] + 1 if "alpha" in r.need else 0
        may, must = (sum(1 << number[t] for t in names if t != "*") for names in (r.may, r.must))
        may = "-1" if "*" in r.may else "0x%x" % may
        for width, vocab, mtp in itertools.product(*(r.need.get(k, "").split("|") for k in ("width", "vocab", "mtp"))):
            o.append("    db '%s'%s" % (r.family, ", 0" * (16 - len(r.family))))
            o.append("    dd %s, %s, 0x%x, %d, %d, %d, %d, 0" % (width or 0, vocab or 0, heads, int(mtp) + 1 if mtp else 0, scale, alpha, modes))
            o.append("    dq %s, 0x%x" % (may, must))
    return "\n".join(o) + "\n"


def shapes(types):
    """shapes_v710.inc's text"""
    number = {name: n for n, name in types.items()}
    o = ["; made by scripts/gpu/cards.py --write from gpu/bm/amd/shapes.tsv: change it there",
         "SHAPE_KEYS      equ %d" % len(NUMBERS), "shape_keys:"]
    o += ['    db ".%s", 0' % key for key in NUMBERS.values()]
    o += ["align 8", "shapes_v710:                            ; general.architecture; types; the vocabulary, and each key's number: -1 where the family has none (any)"]
    with open(SHAPES, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip() and not line.startswith("#")]
    for family, names, said, which in rows:
        n = {k: int(v) for k, v in (x.split("=") for x in said.split(","))}
        vocab = n.pop("vocab")
        if set(n) - set(NUMBERS) or not {"layers", "width", "heads", "kv_heads", "head"} <= set(n) or len(family) > 15:
            raise SystemExit("cards_amd.py: %s: a number that nobody knows, or one that every shape has is missing" % which)
        o.append("    db '%s'%s        ; %s" % (family, ", 0" * (16 - len(family)), which))
        o.append("    dq 0x%x" % sum(1 << number[t] for t in names.split()))
        o.append("    dd %d, %s" % (vocab, ", ".join(str(n.get(k, -1)) for k in NUMBERS)))
    o.append("SHAPE_SIZE      equ 24 + 4 * (SHAPE_KEYS + 1)")
    return "\n".join(o) + "\n"
