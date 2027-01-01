"""recorded.py -- what both CPUs' engines have to give byte for byte, each tested on its own machine: recorded.sha256 has the sums.

Exact mode's bytes are held by tests/exact (models_test.py: a reference model and golden.sha256). These are the results that no
reference gives to the bit, --fast-native's. A line: the result's sha256, the model file's, the name. RECORD=1 adds the lines of
names that aren't there; it never changes one that is."""
import hashlib
import os

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "recorded.sha256")


def held(name, model, result):
    """"" or what is wrong with the result (bytes) of this name on the file."""
    with open(model, "rb") as f:
        now = [hashlib.sha256(result).hexdigest(), hashlib.sha256(f.read()).hexdigest()]
    with open(FILE) as f:
        lines = {x[2]: x[:2] for x in (l.rstrip("\n").split("  ", 2) for l in f)}
    if name not in lines:
        if os.environ.get("RECORD") != "1":
            return "not in recorded.sha256"
        with open(FILE, "a") as f:
            f.write("  ".join(now + [name]) + "\n")
        return ""
    if lines[name][1] != now[1]:
        return "the generated file isn't the recorded one (another numpy, or generator?)"
    return "" if lines[name] == now else "not the recorded bytes"
