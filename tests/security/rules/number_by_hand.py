"""a number of the shared rules that is another one where it was written down again"""
import re

import base
from base import matching, number_of, planted, rule


@rule("two-places-one-number", "a number of the rules that both CPUs' engines read has the same value wherever a program writes it down again", r"^shared/(\w+_rules|wproto)\.inc$")
def number_by_hand(path, text):
    mine = dict(re.findall(r"^(?:KP_RULE|%define)\s+((?:WF|WT|WE|W|SK|SKF|SR|STEER|KP|KC)_?\w*)\s*,?\s+(\d+)\s*(?:;.*)?$", text, re.M))
    mine.update(re.findall(r"^MR_LIMIT\s+(\w+)\s*,\s*(\d+)\s*$", text, re.M))        # (the limits of a model file, which both loaders check)
    for other, there in matching(r"^(?!00-engine/).*\.(asm|inc|s)$"):
        if path.endswith("model_rules.inc") and other.startswith("gpu/"):       # (a card's kernels have limits of their own)
            continue
        for name, value in re.findall(r"^\s*(?:\.equ|%define|KP_RULE)\s+(\w+)\s*,?\s+(\d+)\b", there, re.M):
            if name in mine and int(value) != int(mine[name]):
                yield number_of(text, re.search(r"\b%s\b" % name, text).start()), "%s is %s here, and %s in %s" % (name, mine[name], value, other)


planted("number-by-hand", "shared/wproto.inc", ["%define WF_STEER 512\n.equ WF_STEER, 256\n", "KP_RULE STEER_MAX, 16\n    %define STEER_MAX 32\n", "MR_LIMIT MOE_MAX_E, 512\n.equ MOE_MAX_E,  256\n"], "%define WF_STEER 512\n.equ WF_STEER, 512\nMR_LIMIT MOE_MAX_E, 512\n.equ MOE_MAX_E, 512\n")
base.IN_THE_TREE.append(("number-by-hand", "shared/steer_rules.inc", "KP_RULE WF_STEER,     512\n", "KP_RULE WF_OWNER,     64\n"))
