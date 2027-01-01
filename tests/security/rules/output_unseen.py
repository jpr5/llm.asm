"""output whose loss nobody sees, so that what is cut short passes for whole (os.WriteFile and its like: go-goes-on in source.py)"""
import re

from base import planted, rule

PRINTS = re.compile(r"\s*(defer )?fmt\.Print(f|ln)?\(")
CHAINED = re.compile(r"\bopen\(.*[\"'][wax]b?\+?[\"'].*\)\.write\(")


@rule("failed-counts-as-done", "a program whose output somebody keeps knows when it wasn't written: Go's prints go through internal/stdout, which remembers a failure, and "
      "a file that Python writes is closed by the program (what the collector closes loses its last bytes without a word)",
      r"^(server/((cmd/(tie|tie-crc|loadgen)|internal/(?!gpucc/|stdout/)[a-z]+)/.*|[a-z0-9_]+)\.go|(scripts|gpu|docker|x86|aarch64|shared|\.github)/.*\.py)$")
def output_unseen(path, text):
    for number, line in enumerate(text.split("\n"), 1):
        if (PRINTS.match(line) if path.endswith(".go") else CHAINED.search(line) and not line.lstrip().startswith("#")):
            yield number, line.strip()


planted("output-unseen", "server/cmd/tie/x.go", ["\tfmt.Println(line)\n", "\tdefer fmt.Printf(\"%s\", a)\n"], "\tstdout.Println(line)\n\tfmt.Fprintln(os.Stderr, a)\n")
