"""Which refusal it was.  A test that makes a file to be refused by the gate for model files writes "gate:KIND" where it would have the line:
KIND is a name of shared/model_rules.inc's MR_GATE rows, the one list of what the gate refuses.  The words may change there, and no test with them."""
import os
import re

RULES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "shared/model_rules.inc")
KINDS = {text: name for name, text in re.findall(r'^MR_GATE (\w+), *\d+, *"([^"]*)"', open(RULES).read(), re.M)}
GATE = re.compile(r"error: model file(?:, (?:tensor|key) .+?)?: (.+)")


def kind(line):
    """the gate's KIND of an engine's line, None: the gate didn't say it"""
    m = GATE.fullmatch(line.strip())
    return KINDS.get(m.group(1)) if m else None


def is_(line, want):
    """whether an engine's line is the refusal that a test wants: "gate:KIND", or the line itself.  A KIND that no row has is the test's mistake"""
    if not want.startswith("gate:"):
        return line == want
    if want[5:] not in KINDS.values():
        raise SystemExit("tests/gate/refusal.py: model_rules.inc has no MR_GATE %s" % want[5:])
    return kind(line) == want[5:]


def words(want):
    """the same without "error: ", for engines that begin their lines with a name of their own: the reason's text, or the line's"""
    if not want.startswith("gate:"):
        return want[len("error: "):]
    return next(text for text, name in KINDS.items() if name == want[5:])
