#!/usr/bin/env python3
"""scripts/metal/macho.py OUTDIR FILE... -- the CPU engine's AArch64 sources
(GNU assembler syntax, ELF) as Apple-assembler sources for Mach-O, so
tie-metal links the CPU engine's own tokenizer and sampler code instead of a
second copy. The transform is mechanical and line by line:

  adrp R, SYM              -> adrp R, SYM@PAGE
  :lo12:SYM                -> SYM@PAGEOFF
  .type / .size / .arch    dropped (ELF symbol attributes; the ISA is a flag)
  .section .rodata[.NAME]  -> .section __DATA,__const (its pointer tables are
                              rebased at load: not allowed in __TEXT)
  .bss                     -> .section __DATA,__bss
  .Lname                   -> Lname (Mach-O's assembler-local labels, so
                              differences like `.byte .Le - .Ls` resolve)

Nothing else changes: instructions, macros, labels and data are the CPU
engine's bytes. Each FILE is written to OUTDIR under its own name
(.include files too, so the includes resolve there).
"""
import os, re, sys

SYM = r'(\\?[A-Za-z_.$][\w.$]*(?:\\\(\))?)'


def convert(text):
    out = []
    for line in text.split('\n'):
        code, sep, comment = line.partition('//')
        s = code.strip()
        if re.match(r'\.(type|size|arch)\b', s):
            out.append('// ' + line.strip())
            continue
        if re.match(r'\.section \.rodata(\.\w+, "a")?$', s):
            code = '        .section __DATA,__const'
        elif s == '.bss':
            code = code.replace('.bss', '.section __DATA,__bss')
        elif s.startswith('.include'):
            code = code.replace('"../shared/', '"')       # (every file lies in OUTDIR)
        code = re.sub(r'(\badrp\s+[\\\w]+\s*,\s*)' + SYM, lambda m: m.group(1) + m.group(2) +
                      ('\\()' if m.group(2).startswith('\\') and not m.group(2).endswith('\\()') else '') + '@PAGE', code)
        code = re.sub(r':lo12:' + SYM, lambda m: m.group(1) +
                      ('\\()' if m.group(1).startswith('\\') and not m.group(1).endswith('\\()') else '') + '@PAGEOFF', code)
        parts = re.split(r'("(?:[^"\\]|\\.)*")', code)    # not inside strings
        code = ''.join(p if i % 2 else re.sub(r'(?<![\w.$])\.L(?=[\w\\])', 'L', p)
                       for i, p in enumerate(parts))
        out.append(code + sep + comment)
    return '\n'.join(out)


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    for f in sys.argv[2:]:
        with open(f) as fh:
            t = fh.read()
        with open(os.path.join(d, os.path.basename(f)), 'w') as fh:
            fh.write(convert(t))


if __name__ == '__main__':
    main()
