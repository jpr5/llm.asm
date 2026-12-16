#!/usr/bin/env python3
"""opc.py SRC.ops OUT.opb -- compile a model family's graph program.

A family is data (docs/GPU-OPS.md, "Graph programs"): scalars computed from
the GGUF's metadata, the tensors it reads, its activations, per-layer state
and RoPE tables, and its graphs (forward: the B rows of a chunk or a decode
step; head: the last row to logits and a token) as op calls. Every op
runtime (x86-64 for NVIDIA, arm64 for Metal) runs the same .opb bytes.

Source syntax (one statement per line, '#' starts a comment):

  family NAME ID            arch NAME...          tokenizer dense|qwen35
  weights pack|gguf         context cap=E per_pos=E reserve=E
  flags N  (llm_info flags) short "Name"          scratch E  (max K of a matmul)
  u32 NAME = E              f32 NAME = E          (scalars, in order)
  tensor NAME "gguf name" [optional] [types T...]
  ltensor NAME "blk.%d.name" [optional] [types T...]  (per layer)
                            (types: the GGUF types the program and its pack
                            rows serve, f32 f16 bf16 q8_0 q4_k q5_k q6_k;
                            none: any; another type: the file is not served)
  act NAME E [rows]         (f32, E elements; rows: x MAX_CHUNK)
  view NAME = ACT + E       (E elements into ACT's first row)
  state NAME E [when E] [zero]  (per layer, E bytes; zero: zeroed at reset)
  rope NAME static|angles theta=E dims=E
  graph forward|head ... end
     for L in E ... end       if E ... [else ...] end
     OPNAME key=value ...

Expressions: integers, floats, scalar names, L (the layer), B (the graph's
rows), WTS (weight bytes), MAXSEQ, EXACT (1 in exact mode, else 0), meta(@key) / meta_or(@key, E) ('@' is
"<general.architecture>."), has(tensor), rows(tensor), cols(tensor),
f32(E), u32(E), sqrt(E), min/max(E, E), + - * / % << >> == != < <= > >=
&& || ! and c ? a : b. Float arithmetic is used when either side is f32.
"""
import re, struct, sys

MAGIC = b'TIEOPG1\0'
VERSION = 1
MAX_CHUNK = 512
HDR_BYTES = 160

OPS = {  # name -> id (gpu/bm/ops/ops.inc OP_*)
    'embed': 1, 'norm': 2, 'matmul': 3, 'rope_kv': 4, 'attention': 5,
    'swiglu': 6, 'argmax': 7, 'last_row': 8, 'conv_l2': 10, 'delta': 11,
    'gated_norm': 12, 'ffn_glu': 13,
}
OPA_AUX = 48
# field kinds
K_U32, K_F32, K_W0, K_W1, K_W2, K_TVA, K_ACT, K_STATE, K_ROPE = range(1, 10)
# common keys: name -> (offset, kind)
COMMON = {
    'w': (8, K_W0), 'w1': (272, K_W1), 'w2': (288, K_W2),
    'm': (20, K_U32), 'k': (24, K_U32), 'add': (28, K_U32), 'ldy': (44, K_U32),
    'in': (32, K_ACT), 'in2': (36, K_ACT), 'out': (40, K_ACT),
    'a3': (208, K_ACT), 'a4': (212, K_ACT), 'a5': (216, K_ACT),
    'a6': (220, K_ACT), 'a7': (224, K_ACT),
}
ATT = {
    'qnorm': (OPA_AUX + 0, K_TVA), 'knorm': (OPA_AUX + 8, K_TVA),
    'kcache': (OPA_AUX + 16, K_STATE), 'vcache': (OPA_AUX + 24, K_STATE),
    'cos': (OPA_AUX + 32, K_ROPE), 'sin': (OPA_AUX + 40, K_ROPE),
    'nh': (OPA_AUX + 48, K_U32), 'nkv': (OPA_AUX + 52, K_U32),
    'hdim': (OPA_AUX + 56, K_U32), 'kvstride': (OPA_AUX + 60, K_U32),
    'scale': (OPA_AUX + 64, K_F32), 'eps': (OPA_AUX + 68, K_F32),
    'flags': (OPA_AUX + 72, K_U32), 'rot': (OPA_AUX + 76, K_U32),
    'maxseq': (OPA_AUX + 104, K_U32),
}
PER_OP = {
    'norm': {'weight': (OPA_AUX + 0, K_TVA), 'eps': (OPA_AUX + 8, K_F32),
             'flags': (OPA_AUX + 12, K_U32)},
    'rope_kv': ATT, 'attention': ATT,
    'conv_l2': {'state': (OPA_AUX + 0, K_STATE), 'nqk': (OPA_AUX + 8, K_U32),
                'nv': (OPA_AUX + 12, K_U32), 'dk': (OPA_AUX + 16, K_U32),
                'dv': (OPA_AUX + 20, K_U32), 'eps': (OPA_AUX + 24, K_F32)},
    'delta': {'state': (OPA_AUX + 0, K_STATE), 'nqk': (OPA_AUX + 8, K_U32),
              'nv': (OPA_AUX + 12, K_U32), 'dk': (OPA_AUX + 16, K_U32),
              'dv': (OPA_AUX + 20, K_U32)},
    'gated_norm': {'eps': (OPA_AUX + 8, K_F32), 'hdim': (OPA_AUX + 12, K_U32)},
}
KIND_ORDER = {K_W0: 0, K_W1: 1, K_W2: 2}  # weights first (they set M and K)

# expression byte codes (gpu/bm/ops/prog.asm)
E = dict(END=0, U32=1, F32=2, META=3, META_OR=4, SCALAR=5, LAYER=6, ROWS=7,
         COLS=8, HAS=9, BROWS=10, WTS=11, MAXSEQ=12, EXACT=13,
         ADD=0x10, SUB=0x11, MUL=0x12, DIV=0x13, MOD=0x14, EQ=0x15, NE=0x16,
         LT=0x17, LE=0x18, GT=0x19, GE=0x1a, LAND=0x1b, LOR=0x1c, NOT=0x1d,
         SEL=0x1e, MIN=0x1f, MAX=0x20, SHL=0x21, SHR=0x22,
         FADD=0x30, FSUB=0x31, FMUL=0x32, FDIV=0x33, U2F=0x34, F2U=0x35,
         FSQRT=0x36, FLT=0x37, FGT=0x38)
INT_OPS = {'+': 'ADD', '-': 'SUB', '*': 'MUL', '/': 'DIV', '%': 'MOD', '==': 'EQ',
           '!=': 'NE', '<': 'LT', '<=': 'LE', '>': 'GT', '>=': 'GE', '&&': 'LAND',
           '||': 'LOR', '<<': 'SHL', '>>': 'SHR'}
FLT_OPS = {'+': 'FADD', '-': 'FSUB', '*': 'FMUL', '/': 'FDIV', '<': 'FLT', '>': 'FGT'}
PREC = [['?'], ['||'], ['&&'], ['==', '!='], ['<', '<=', '>', '>='], ['<<', '>>'],
        ['+', '-'], ['*', '/', '%']]
TOK = re.compile(r'\s*(0x[0-9a-fA-F]+|\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+|\d+|@[\w.]+|\w+|'
                 r'==|!=|<=|>=|<<|>>|&&|\|\||[-+*/%()<>!?:,|\[\]])')


# GGUF tensor types a program may name (tensor ... types T...)
GGUF_TYPES = {'f32': 0, 'f16': 1, 'q8_0': 8, 'q4_k': 12, 'q5_k': 13, 'q6_k': 14, 'bf16': 30}


class Err(Exception):
    pass


class Prog:
    def __init__(self):
        self.family = None; self.fid = 0; self.arch = []; self.tok = 0; self.lay = 0
        self.strings = []; self.sidx = {}
        self.exprs = []
        self.scalars = []; self.sc = {}          # name -> (id, is_float)
        self.tensors = []; self.tn = {}          # name -> id
        self.tmask = []                          # per tensor: GGUF types served (0: any)
        self.trefs = []; self.tr = {}            # (tid, fallback) -> id
        self.acts = []; self.an = {}
        self.states = []; self.st = {}
        self.ropes = []; self.ro = {}
        self.graphs = {}
        self.ctx = [None, None, None]
        self.flags = 0; self.short = None; self.scratch = 0xffffffff

    def s(self, text):
        if text not in self.sidx:
            self.sidx[text] = len(self.strings); self.strings.append(text)
        return self.sidx[text]

    # ---- expressions ----
    def expr(self, text, allow_layer=True):
        toks = [t for t in TOK.findall(text) if t]
        if ''.join(toks).replace(' ', '') != re.sub(r'\s+', '', text):
            raise Err('bad characters in expression: %r' % text)
        self.toks = toks; self.pos = 0; self.code = bytearray(); self.allow_layer = allow_layer
        is_f = self.parse(0)
        if self.pos != len(self.toks):
            raise Err('trailing tokens in %r' % text)
        self.code.append(E['END'])
        self.exprs.append(bytes(self.code))
        return len(self.exprs) - 1, is_f

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self, want=None):
        t = self.peek()
        if want is not None and t != want:
            raise Err('expected %r, got %r' % (want, t))
        self.pos += 1
        return t

    def op(self, name, imm=None):
        self.code.append(E[name])
        if imm is not None:
            self.code += struct.pack('<I', imm & 0xffffffff)

    def parse(self, lvl):
        if lvl == len(PREC):
            return self.unary()
        if PREC[lvl] == ['?']:
            c = self.parse(lvl + 1)
            if self.peek() == '?':
                self.take()
                a = self.parse(0)
                self.take(':')
                b = self.parse(0)
                self.op('SEL')
                return a or b
            return c
        left = self.parse(lvl + 1)
        while self.peek() in PREC[lvl]:
            o = self.take()
            right = self.parse(lvl + 1)
            if (left or right) and o in FLT_OPS:
                self.op(FLT_OPS[o]); left = o in '+-*/'
            elif left or right:
                raise Err('operator %s on floats' % o)
            else:
                self.op(INT_OPS[o]); left = False
        return left

    def unary(self):
        t = self.peek()
        if t == '!':
            self.take(); self.unary(); self.op('NOT'); return False
        if t == '-':
            raise Err('no unary minus: write (0 - x)')
        return self.atom()

    def atom(self):
        t = self.take()
        if t is None:
            raise Err('unexpected end of expression')
        if t == '(':
            f = self.parse(0); self.take(')'); return f
        if re.fullmatch(r'0x[0-9a-fA-F]+|\d+', t):
            self.op('U32', int(t, 0)); return False
        if re.fullmatch(r'\d+\.\d*(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+', t):
            self.op('F32', struct.unpack('<I', struct.pack('<f', float(t)))[0]); return True
        if t == 'L':
            if not self.allow_layer: raise Err('L outside a layer loop')
            self.op('LAYER'); return False
        if t == 'B':
            self.op('BROWS'); return False
        if t == 'WTS':
            self.op('WTS'); return False
        if t == 'MAXSEQ':
            self.op('MAXSEQ'); return False
        if t == 'EXACT':
            self.op('EXACT'); return False
        if t in ('meta', 'metaf', 'meta_or', 'metaf_or'):
            self.take('(')
            key = self.take()
            if key.startswith('@'):
                key = '@' + key[1:]
            if t.endswith('_or'):
                self.take(',')
                f = self.parse(0)       # the default first; META_OR replaces it
                self.code.append(E['META_OR']); self.code += struct.pack('<I', self.s(key))
            else:
                self.code.append(E['META']); self.code += struct.pack('<I', self.s(key))
            self.take(')')
            return t.startswith('metaf')
        if t in ('has', 'rows', 'cols'):
            self.take('(')
            ref = self.tref_parse()
            self.take(')')
            self.op({'has': 'HAS', 'rows': 'ROWS', 'cols': 'COLS'}[t], ref)
            return False
        if t in ('f32', 'u32', 'sqrt'):
            self.take('('); f = self.parse(0); self.take(')')
            if t == 'f32':
                if not f: self.op('U2F')
                return True
            if t == 'u32':
                if f: self.op('F2U')
                return False
            if not f: self.op('U2F')
            self.op('FSQRT'); return True
        if t in ('min', 'max'):
            self.take('('); a = self.parse(0); self.take(','); b = self.parse(0); self.take(')')
            if a or b: raise Err('%s on floats' % t)
            self.op(t.upper()); return False
        if t in self.sc:
            sid, f = self.sc[t]
            self.op('SCALAR', sid); return f
        raise Err('unknown name %r' % t)

    def tref_parse(self):
        name = self.take()
        if name not in self.tn:
            raise Err('unknown tensor %r' % name)
        fb = -1
        if self.peek() == '[':
            self.take('['); self.take('L'); self.take(']')
        if self.peek() == '|':
            self.take()
            fb_name = self.take()
            if fb_name not in self.tn:
                raise Err('unknown tensor %r' % fb_name)
            fb = self.tn[fb_name]
        return self.tref(self.tn[name], fb)

    def tref(self, tid, fb):
        key = (tid, fb)
        if key not in self.tr:
            self.tr[key] = len(self.trefs); self.trefs.append(key)
        return self.tr[key]


def split_kv(text):
    out = []
    for part in re.findall(r'(\w+)=("[^"]*"|\([^()]*(?:\([^()]*\)[^()]*)*\)|\S+)', text):
        out.append(part)
    return out


def compile_src(src):
    P = Prog()
    stack = []          # open blocks in a graph: [kind, code, ...]
    cur = None          # current graph name
    lines = src.split('\n')
    for ln, raw in enumerate(lines, 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        try:
            w = line.split()
            kw = w[0]
            if cur is None:
                if kw == 'family':
                    P.family = w[1]; P.fid = int(w[2])
                elif kw == 'arch':
                    P.arch += w[1:]
                elif kw == 'tokenizer':
                    P.tok = {'dense': 1, 'qwen35': 2}[w[1]]
                elif kw == 'weights':
                    P.lay = {'pack': 0, 'gguf': 1}[w[1]]
                elif kw == 'flags':
                    P.flags = int(w[1], 0)
                elif kw == 'short':
                    P.short = P.s(re.fullmatch(r'short\s+"([^"]*)"', line).group(1))
                elif kw == 'scratch':
                    P.scratch = P.expr(line[len(kw):].strip(), False)[0]
                elif kw == 'context':
                    kv = dict(split_kv(line[len(kw):]))
                    P.ctx = [P.expr(kv['cap'], False)[0], P.expr(kv['per_pos'], False)[0],
                             P.expr(kv['reserve'], False)[0]]
                elif kw in ('u32', 'f32'):
                    m = re.fullmatch(r'(u32|f32)\s+(\w+)\s*=\s*(.+)', line)
                    eid, f = P.expr(m.group(3), False)
                    want_f = m.group(1) == 'f32'
                    if f != want_f:
                        raise Err('%s %s: expression is %s' % (m.group(1), m.group(2), 'f32' if f else 'u32'))
                    P.sc[m.group(2)] = (len(P.scalars), want_f)
                    P.scalars.append((eid, want_f))
                elif kw in ('tensor', 'ltensor'):
                    m = re.fullmatch(r'(l?tensor)\s+(\w+)\s+"([^"]+)"(\s+optional)?(?:\s+types\s+(.+))?', line)
                    P.tn[m.group(2)] = len(P.tensors)
                    P.tensors.append((P.s(m.group(3)), kw == 'ltensor', bool(m.group(4))))
                    mask = 0
                    for t in (m.group(5) or '').split():
                        mask |= 1 << GGUF_TYPES[t]
                    P.tmask.append(mask)
                elif kw == 'act':
                    m = re.fullmatch(r'act\s+(\w+)\s+(.+?)(\s+rows)?', line)
                    P.an[m.group(1)] = len(P.acts)
                    P.acts.append((P.expr(m.group(2), False)[0], 1 if m.group(3) else 0, 0xffffffff))
                elif kw == 'view':
                    m = re.fullmatch(r'view\s+(\w+)\s*=\s*(\w+)\s*\+\s*(.+)', line)
                    base = P.an[m.group(2)]
                    P.an[m.group(1)] = len(P.acts)
                    P.acts.append((P.expr(m.group(3), False)[0], 2, base))
                elif kw == 'state':
                    m = re.fullmatch(r'state\s+(\w+)\s+(.+?)(?:\s+when\s+(.+?))?(\s+zero)?', line)
                    when = P.expr(m.group(3))[0] if m.group(3) else 0xffffffff
                    P.st[m.group(1)] = len(P.states)
                    P.states.append((P.expr(m.group(2), False)[0], when, 1 if m.group(4) else 0))
                elif kw == 'rope':
                    kv = dict(split_kv(line))
                    kind = {'static': 1, 'angles': 2}[w[2]]
                    P.ro[w[1]] = len(P.ropes)
                    P.ropes.append((kind, P.expr(kv['theta'], False)[0], P.expr(kv['dims'], False)[0]))
                elif kw == 'graph':
                    cur = w[1]
                    if cur not in ('forward', 'head'):
                        raise Err('graph forward or graph head')
                    stack = [['graph', bytearray()]]
                else:
                    raise Err('unknown statement %r' % kw)
                continue
            # inside a graph
            if kw == 'end':
                blk = stack.pop()
                if blk[0] == 'graph':
                    P.graphs[cur] = bytes(blk[1]); cur = None
                elif blk[0] == 'for':
                    code = struct.pack('<BBHII', 2, 0, 0, blk[2], len(blk[1])) + bytes(blk[1])
                    stack[-1][1] += code
                elif blk[0] in ('if', 'else'):
                    then = blk[3] if blk[0] == 'else' else blk[1]
                    els = blk[1] if blk[0] == 'else' else b''
                    code = struct.pack('<BBHIII', 3, 0, 0, blk[2], len(then), len(els)) + bytes(then) + bytes(els)
                    stack[-1][1] += code
                continue
            if kw == 'for':
                m = re.fullmatch(r'for\s+L\s+in\s+(.+)', line)
                stack.append(['for', bytearray(), P.expr(m.group(1), False)[0]])
                continue
            if kw == 'if':
                stack.append(['if', bytearray(), P.expr(line[2:].strip())[0]])
                continue
            if kw == 'else':
                blk = stack[-1]
                if blk[0] != 'if':
                    raise Err('else without if')
                stack[-1] = ['else', bytearray(), blk[2], blk[1]]
                continue
            if kw not in OPS:
                raise Err('unknown op %r' % kw)
            keys = dict(COMMON); keys.update(PER_OP.get(kw, {}))
            fields = []
            for k, v in split_kv(line[len(kw):]):
                if k not in keys:
                    raise Err('op %s has no field %s' % (kw, k))
                off, kind = keys[k]
                if kind in (K_W0, K_W1, K_W2, K_TVA):
                    P.toks = [t for t in TOK.findall(v) if t]; P.pos = 0
                    val = P.tref_parse()
                elif kind == K_ACT:
                    if v not in P.an: raise Err('unknown activation %r' % v)
                    val = P.an[v]
                elif kind == K_STATE:
                    nm = v.split('[')[0]
                    if nm not in P.st: raise Err('unknown state %r' % nm)
                    val = P.st[nm]
                elif kind == K_ROPE:
                    if v not in P.ro: raise Err('unknown rope table %r' % v)
                    val = P.ro[v] | (0x80000000 if k == 'sin' else 0)
                else:
                    eid, f = P.expr(v)
                    if kind == K_F32 and not f:
                        raise Err('%s=%s is not a float' % (k, v))
                    if kind == K_U32 and f:
                        raise Err('%s=%s is a float' % (k, v))
                    val = eid
                fields.append((KIND_ORDER.get(kind, 9), off, kind, val))
            fields.sort(key=lambda f: f[0])
            code = struct.pack('<BBH', 1, OPS[kw], len(fields))
            for _, off, kind, val in fields:
                code += struct.pack('<HBBI', off, kind, 0, val)
            stack[-1][1] += code
        except (Err, KeyError, AttributeError, IndexError) as e:
            raise SystemExit('%s:%d: %s' % ('src', ln, e))
    if cur is not None or stack:
        raise SystemExit('unterminated graph')
    for g in ('forward', 'head'):
        if g not in P.graphs:
            raise SystemExit('no graph %s' % g)
    if None in P.ctx:
        raise SystemExit('no context statement')
    if P.short is None:
        P.short = P.s(P.family or '')
    return P


def emit(P):
    out = bytearray(HDR_BYTES)
    def sec(data):
        while len(out) % 8: out.append(0)
        off = len(out); out.extend(data); return off
    strs = bytearray(); soffs = []
    for s in P.strings:
        soffs.append(len(strs)); strs += s.encode() + b'\0'
    str_tab = sec(struct.pack('<%dI' % len(soffs), *soffs)); str_dat = sec(bytes(strs))
    ex = bytearray(); eoffs = []
    for e in P.exprs:
        eoffs.append(len(ex)); ex += e
    ex_tab = sec(struct.pack('<%dI' % len(eoffs), *eoffs) if eoffs else b''); ex_dat = sec(bytes(ex))
    sc = sec(b''.join(struct.pack('<II', e, f) for e, f in P.scalars))
    te = sec(b''.join(struct.pack('<III', n, l, o) for n, l, o in P.tensors))
    tr = sec(b''.join(struct.pack('<ii', t, f) for t, f in P.trefs))
    ac = sec(b''.join(struct.pack('<III', e, r, b) for e, r, b in P.acts))
    st = sec(b''.join(struct.pack('<III', e, w, z) for e, w, z in P.states))
    ro = sec(b''.join(struct.pack('<III', k, t, d) for k, t, d in P.ropes))
    arch = sec(struct.pack('<%dI' % len(P.arch), *[P.s(a) for a in P.arch]))
    tm = sec(struct.pack('<%dI' % len(P.tmask), *P.tmask))
    # arch strings may add strings: rebuild the string sections if so
    gf = sec(P.graphs['forward']); gh = sec(P.graphs['head'])
    hdr = struct.pack('<8s' + 'I' * 35, MAGIC, VERSION, P.fid, P.tok, P.lay,
                      len(P.strings), str_tab, str_dat, len(P.exprs), ex_tab, ex_dat,
                      len(P.scalars), sc, len(P.tensors), te, len(P.trefs), tr, len(P.acts), ac,
                      len(P.states), st, len(P.ropes), ro, len(P.arch), arch,
                      gf, len(P.graphs['forward']), gh, len(P.graphs['head']),
                      P.ctx[0], P.ctx[1], P.ctx[2], P.flags, P.short, P.scratch, tm)
    assert len(hdr) <= HDR_BYTES, len(hdr)
    out[:len(hdr)] = hdr
    while len(out) % 8: out.append(0)
    return bytes(out)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src = open(sys.argv[1]).read()
    P = compile_src(src)
    for a in P.arch:  # arch names are strings too
        P.s(a)
    data = emit(P)
    open(sys.argv[2], 'wb').write(data)
    print('opc: %s: %s, %d scalars, %d tensors, %d acts, %d states, forward %d B, head %d B, %d bytes' % (
        sys.argv[1], P.family, len(P.scalars), len(P.tensors), len(P.acts), len(P.states),
        len(P.graphs['forward']), len(P.graphs['head']), len(data)))


if __name__ == '__main__':
    main()
