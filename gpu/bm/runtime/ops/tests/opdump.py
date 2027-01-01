#!/usr/bin/env python3
"""opdump.py PROGRAM.opb [--check] -- print a graph program (TIEOPG1, the
bytes runtime/ops/opg.inc writes from a family's source) for review and
diffs: header, strings, scalars, tensors, references, activations, states,
RoPE tables, and both graphs with each expression written out.

The binary has no names: scalars print as s<i>, tensors t<i>, activations
a<i>, states st<i>, RoPE tables r<i>. Every count, offset, reference and
length is checked on the way; --check prints nothing but errors (exit 1 on
the first).
"""
import struct
import sys

MAGIC = b'TIEOPG1\0'
HDR = ['version', 'family', 'tokenizer', 'layout',
       'nstr', 'str_tab', 'str_dat', 'nexpr', 'expr_tab', 'expr_dat',
       'nscalar', 'scalars', 'ntensor', 'tensors', 'ntref', 'trefs', 'nact', 'acts',
       'nstate', 'states', 'nrope', 'ropes', 'narch', 'arch',
       'forward', 'forward_len', 'head', 'head_len',
       'cap', 'per_pos', 'reserve', 'flags', 'short', 'scratch', 'tmask']
OPS = {1: 'embed', 2: 'norm', 3: 'matmul', 4: 'rope_kv', 5: 'attention', 6: 'swiglu',
       7: 'argmax', 8: 'last_row', 10: 'conv_l2', 11: 'delta', 12: 'gated_norm', 13: 'ffn_glu',
       14: 'moe_route', 15: 'moe_glu', 16: 'gate_add', 20: 'hc_pre', 21: 'hc_act', 22: 'hc_mix',
       23: 'hc_add', 24: 'ple_rows', 25: 'ple_mix', 17: 'scale', 26: 'qsa_index',
       18: 'norm_add', 19: 'softcap', 27: 'geglu', 28: 'add_bias', 29: 'norm_mul', 30: 'sgate',
       32: 'conv_ssm', 33: 'ssm_scan', 34: 'ssm_norm', 35: 'relu2', 36: 'addto', 37: 'copy', 38: 'hc_cat', 39: 'norm_mix', 40: 'lane',
       31: 'res_mix', 41: 'res_ctl', 42: 'conv_res', 43: 'heads', 44: 'attn_rel', 45: 'ple_in', 46: 'ple_gate', 47: 'steer'}
# field kinds: 1 u32, 2 f32, 3 W0, 4 W1, 5 W2, 6 tensor, 7 activation, 8 state, 9 RoPE
COMMON = {8: ('w', 3), 272: ('w1', 4), 288: ('w2', 5), 20: ('m', 1), 24: ('k', 1),
          28: ('add', 1), 44: ('ldy', 1), 300: ('rows', 1), 32: ('in', 7), 36: ('in2', 7), 40: ('out', 7),
          208: ('a3', 7), 212: ('a4', 7), 216: ('a5', 7), 220: ('a6', 7), 224: ('a7', 7)}
ATT = {48: ('qnorm', 6), 56: ('knorm', 6), 64: ('kcache', 8), 72: ('vcache', 8),
       80: ('cos', 9), 88: ('sin', 9), 96: ('nh', 1), 100: ('nkv', 1), 104: ('hdim', 1),
       108: ('kvstride', 1), 112: ('scale', 2), 116: ('eps', 2), 120: ('flags', 1),
       124: ('rot', 1), 152: ('maxseq', 1), 128: ('bq', 6), 136: ('bk', 6), 144: ('bv', 6),
       156: ('kpool', 1), 160: ('window', 1), 164: ('kvof', 1), 168: ('sink', 6)}
HC = {48: ('hc', 1), 52: ('eps', 2), 56: ('flags', 1)}
DELTA = {48: ('state', 8), 56: ('nqk', 1), 60: ('nv', 1), 64: ('dk', 1), 68: ('dv', 1)}
PER_OP = {'norm': {48: ('weight', 6), 56: ('eps', 2), 60: ('flags', 1)},
          'rope_kv': ATT, 'attention': ATT, 'conv_l2': {**DELTA, 72: ('eps', 2), 76: ('ldx', 1)},
          'delta': DELTA, 'gated_norm': {56: ('eps', 2), 60: ('hdim', 1), 64: ('flags', 1), 68: ('ldz', 1)},
          'moe_route': {48: ('used', 1), 52: ('flags', 1), 64: ('bias', 6), 92: ('scale', 2), 96: ('ds', 6)},
          'moe_glu': {48: ('used', 1), 52: ('flags', 1), 56: ('nexp', 1), 64: ('bg', 6), 72: ('bu', 6), 80: ('bd', 6),
                      88: ('act', 1), 96: ('ds', 6), 104: ('sum', 1),
                      112: ('gs', 6), 120: ('beta', 2), 124: ('beta2', 2)},
          'hc_pre': HC, 'hc_act': {**HC, 64: ('ldx', 1)}, 'hc_mix': HC, 'hc_cat': HC,
          'hc_add': {**HC, 60: ('col', 1), 64: ('ldx', 1)},
          'ple_rows': {48: ('state', 8), 56: ('n', 1), 60: ('per', 1), 64: ('eos', 1)},
          'ple_mix': {48: ('conv', 6), 56: ('state', 8), 64: ('hc', 1), 68: ('eps', 2), 72: ('n', 1),
                      76: ('kern', 1)},
          'qsa_index': {48: ('raw', 8), 56: ('pool', 8), 64: ('nh', 1), 68: ('hd', 1), 72: ('top', 1),
                        76: ('kpool', 1), 80: ('eps', 2), 84: ('rot', 1), 88: ('theta', 2)},
          'conv_ssm': {48: ('state', 8), 56: ('ldx', 1), 60: ('col', 1)},
          'ssm_scan': {48: ('state', 8), 56: ('nh', 1), 60: ('hdim', 1), 64: ('n', 1), 68: ('groups', 1),
                       72: ('ldz', 1), 76: ('col', 1)},
          'ssm_norm': {48: ('weight', 6), 56: ('eps', 2), 60: ('hdim', 1), 64: ('ldx', 1)},
          'res_mix': {48: ('n', 1), 52: ('first', 1), 56: ('slots', 1), 60: ('eps', 2)},
          'res_ctl': {48: ('eps', 2)},
          'conv_res': {48: ('state', 8), 56: ('c', 2), 60: ('hdim', 1)},
          'heads': {48: ('scale', 6), 56: ('tau', 9), 64: ('cache', 8), 72: ('nh', 1), 76: ('hdim', 1), 80: ('ring', 1), 84: ('max', 2), 88: ('eps', 2)},
          'ple_in': {48: ('weight', 6), 56: ('eps', 2), 60: ('c', 2), 64: ('c2', 2), 68: ('n', 1)}, 'ple_gate': {48: ('col', 1), 52: ('ldx', 1)},
          'attn_rel': {64: ('kcache', 8), 72: ('vcache', 8), 96: ('nh', 1), 100: ('nkv', 1), 104: ('hdim', 1), 108: ('kvstride', 1), 112: ('scale', 2), 160: ('window', 1), 164: ('ring', 1)},
          'scale': {48: ('c', 2)}, 'softcap': {48: ('c', 2)},
          'norm_mul': {48: ('weight', 6), 56: ('eps', 2), 64: ('c', 2)},
          'norm_mix': {48: ('weight', 6), 56: ('eps', 2), 60: ('c', 2), 64: ('scale', 6), 72: ('wa', 6), 80: ('wb', 6), 88: ('wf', 6),
                       96: ('wr', 6), 104: ('we', 6)},
          'norm_add': {48: ('weight', 6), 56: ('eps', 2), 64: ('scale', 6)}, 'steer': {64: ('scale', 6), 72: ('place', 1), 76: ('copies', 1)}}
GTYPES = {0: 'f32', 1: 'f16', 2: 'q4_0', 5: 'nvfp4', 6: 'q5_0', 7: 'q5_1', 8: 'q8_0', 11: 'q3_k', 12: 'q4_k', 13: 'q5_k', 14: 'q6_k', 20: 'iq4_nl', 21: 'iq3_s', 23: 'iq4_xs', 30: 'bf16', 31: 'mxfp4'}
BIN = {0x10: '+', 0x11: '-', 0x12: '*', 0x13: '/', 0x14: '%', 0x15: '==', 0x16: '!=',
       0x17: '<', 0x18: '<=', 0x19: '>', 0x1a: '>=', 0x1b: '&&', 0x1c: '||', 0x21: '<<',
       0x22: '>>', 0x30: '+.', 0x31: '-.', 0x32: '*.', 0x33: '/.', 0x37: '<.', 0x38: '>.'}
NONE = 0xffffffff


class Bad(Exception):
    pass


def need(c, what):
    if not c:
        raise Bad(what)


class Prog:
    def __init__(self, b):
        self.b = b
        need(len(b) >= 160 and b[:8] == MAGIC, 'not a TIEOPG1 program')
        need(len(b) % 8 == 0, 'length %d not a multiple of 8' % len(b))
        self.h = dict(zip(HDR, struct.unpack_from('<35I', b, 8)))
        h = self.h
        need(h['version'] == 1, 'version %d' % h['version'])
        self.ext = struct.unpack_from('<I', b, 148)[0]
        need(not any(b[152:160]), 'header padding not zero')
        self.secs = []
        self.strtab = self.table('str_tab', h['nstr'], '<I')
        self.exprtab = self.table('expr_tab', h['nexpr'], '<I')
        self.scalars = self.table('scalars', h['nscalar'], '<II')
        self.tensors = self.table('tensors', h['ntensor'], '<III')
        self.trefs = self.table('trefs', h['ntref'], '<ii')
        self.acts = self.table('acts', h['nact'], '<III')
        self.states = self.table('states', h['nstate'], '<III')
        self.ropes = self.table('ropes', h['nrope'], '<III')
        self.arch = self.table('arch', h['narch'], '<I')
        self.tmask = self.table('tmask', h['ntensor'], '<I')
        # the extensions: a count of offsets, then the RoPE tables' extras (rot,
        # freqs, factor) and the tensors' row orders (kind, hd, rot, rows); a
        # count of 3: then the requirement's expression; of 7: that, the masks of
        # the types under test (0: none), the context's cache expression, the
        # check's expression and the tensors' shapes (weights per row, rows)
        self.rx = [(NONE, NONE, NONE)] * h['nrope']
        self.tx = [(0, NONE, NONE, NONE)] * h['ntensor']
        self.tt = [(0,)] * h['ntensor']
        self.sh = [(NONE, NONE)] * h['ntensor']
        self.extsecs = []
        if self.ext:
            h['ext'] = self.ext
            (n,) = self.table('ext', 1, '<I')[0:1][0]
            need(n in (2, 3, 7, 9), 'extension count %d' % n)
            h['rx'], h['tx'] = struct.unpack_from('<II', b, self.ext + 4)
            h['req'] = struct.unpack_from('<I', b, self.ext + 12)[0] if n >= 3 else NONE
            h['tt'], h['cache'], h['check'], h['sh'] = struct.unpack_from('<IIII', b, self.ext + 16) if n >= 7 else (0, NONE, NONE, 0)
            h['visits'], h['layer'] = struct.unpack_from('<II', b, self.ext + 32) if n == 9 else (NONE, NONE)
            self.secs[-1] = ('ext', self.ext, self.ext + 4 + 4 * n)
            need(h['rx'] or h['tx'] or h['req'] != NONE or h['tt'] or h['cache'] != NONE or h['check'] != NONE or h['sh'], 'an empty extension table')
            self.extsecs.append('ext')
            if h['tt']:
                self.tt = self.table('tt', h['ntensor'], '<I')
                self.extsecs.append('tt')
            if h['rx']:
                self.rx = self.table('rx', h['nrope'], '<III')
                self.extsecs.append('rx')
            if h['tx']:
                self.tx = self.table('tx', h['ntensor'], '<IIII')
                self.extsecs.append('tx')
            if h['sh']:
                self.sh = self.table('sh', h['ntensor'], '<II')
                self.extsecs.append('sh')
        sd = h['str_dat']
        self.strings = []
        end = sd
        for (o,) in self.strtab:
            p = sd + o
            q = b.find(b'\0', p)
            need(p < len(b) and q >= 0, 'string offset %d' % o)
            self.strings.append(b[p:q].decode())
            end = max(end, q + 1)
        self.secs.append(('str_dat', sd, end))
        ed = h['expr_dat']
        self.exprs = []
        end = ed
        for i, (o,) in enumerate(self.exprtab):
            s, n = self.expr(ed + o)
            self.exprs.append(s)
            end = max(end, ed + o + n)
        self.secs.append(('expr_dat', ed, end))
        for g in ('forward', 'head'):
            self.secs.append((g, h[g], h[g] + h[g + '_len']))
            need(h[g] + h[g + '_len'] <= len(b), '%s past the end' % g)
        self.check_layout()
        for n, most in (('scalars', 64), ('tensors', 64), ('acts', 48), ('states', 16), ('ropes', 4)):
            need(len(getattr(self, n)) <= most, '%s: more than the %d a runtime has room for (MAX_* in prog.asm, metal/prog.s)' % (n, most))
        for e, f in self.scalars:
            self.eref(e)
            need(f in (0, 1), 'scalar type %d' % f)
        for n, l, o in self.tensors:
            self.sref(n)
            need(l in (0, 1) and o in (0, 1), 'tensor flags')
        for t, f in self.trefs:
            need(0 <= t < len(self.tensors), 'reference to tensor %d' % t)
            need(f == -1 or 0 <= f < len(self.tensors), 'fallback tensor %d' % f)
        for i, (e, r, base) in enumerate(self.acts):
            self.eref(e)
            need(r in (0, 1, 2), 'activation kind %d' % r)
            need((r == 2 and base < i) or (r != 2 and base == NONE), 'activation base')
        for e, w, z in self.states:
            self.eref(e)
            if w != NONE:
                self.eref(w)
            need(z in (0, 1), 'state zero flag')
        for k, t, d in self.ropes:
            need(k in (1, 2, 3), 'rope kind %d' % k)
            self.eref(t)
            self.eref(d)
        for r, f, a in self.rx:
            for e in (r, a):
                if e != NONE:
                    self.eref(e)
            if f != NONE:
                self.tref(f)
        for (k, a, r, n) in self.tx:
            need(k in (0, 1, 2, 3, 4, 5), 'row order %d' % k)
            need((k in (0, 3, 5)) == (a == NONE) and (k == 2) == (r != NONE) and (k == 2) == (n != NONE),
                 'row order %d expressions' % k)
            for e in (a, r, n):
                if e != NONE:
                    self.eref(e)
        need(h['ntensor'] == 0 or self.ext and h['sh'], 'tensors without shapes')
        for k, m in self.sh:
            self.eref(k)
            if m != NONE:
                self.eref(m)
        if h.get('check', NONE) != NONE:
            self.eref(h['check'])
        for (a,) in self.arch:
            self.sref(a)
        for e in ('cap', 'per_pos', 'reserve'):
            self.eref(h[e])
        if h['scratch'] != NONE:
            self.eref(h['scratch'])
        self.sref(h['short'])
        self.code = {g: self.graph(h[g], h[g + '_len'], '  ') for g in ('forward', 'head')}

    def table(self, name, n, fmt):
        off = self.h[name]
        sz = struct.calcsize(fmt)
        need(off % 8 == 0 and off >= 160 and off + n * sz <= len(self.b), '%s at %d' % (name, off))
        self.secs.append((name, off, off + n * sz))
        return [struct.unpack_from(fmt, self.b, off + i * sz) for i in range(n)]

    def check_layout(self):
        order = ['str_tab', 'str_dat', 'expr_tab', 'expr_dat', 'scalars', 'tensors', 'trefs',
                 'acts', 'states', 'ropes', 'arch', 'tmask'] + self.extsecs + ['forward', 'head']
        by = dict((n, (a, z)) for n, a, z in self.secs)
        pos = 160
        for n in order:
            a, z = by[n]
            need(a == (pos + 7) & ~7, '%s at %d, expected %d' % (n, a, (pos + 7) & ~7))
            need(not any(self.b[pos:a]), 'padding before %s not zero' % n)
            pos = z
        need(len(self.b) == (pos + 7) & ~7 and not any(self.b[pos:]), 'trailing bytes')

    def sref(self, i):
        need(i < len(self.strings), 'string %d' % i)
        return '"%s"' % self.strings[i]

    def eref(self, i):
        need(i < len(self.exprs), 'expression %d' % i)
        return self.exprs[i]

    def tref(self, i):
        need(i < len(self.trefs), 'tensor reference %d' % i)
        t, f = self.trefs[i]
        return 't%d' % t + ('' if f == -1 else '|t%d' % f)

    def expr(self, p):
        b = self.b
        st = []
        p0 = p

        def imm():
            nonlocal p
            need(p + 4 <= len(b), 'expression past the end')
            v = struct.unpack_from('<I', b, p)[0]
            p += 4
            return v

        def pop(n):
            need(len(st) >= n, 'expression stack underflow at %d' % p0)
            out = st[-n:]
            del st[-n:]
            return out
        while True:
            need(p < len(b), 'expression past the end')
            c = b[p]
            p += 1
            if c == 0:
                break
            elif c == 1:
                st.append(str(imm()))
            elif c == 2:
                st.append(repr(struct.unpack('<f', struct.pack('<I', imm()))[0]))
            elif c == 3:
                st.append('meta(%s)' % self.sref(imm())[1:-1])
            elif c in (0x24, 0x25):
                st.append('meta%s(%s)' % ({0x24: 'max', 0x25: 'sum'}[c], self.sref(imm())[1:-1]))
            elif c == 4:
                (d,) = pop(1)
                st.append('meta_or(%s, %s)' % (self.sref(imm())[1:-1], d))
            elif c == 5:
                v = imm()
                need(v < len(self.scalars), 'scalar %d' % v)
                st.append('s%d' % v)
            elif c in (7, 8, 9):
                st.append('%s(%s)' % ({7: 'rows', 8: 'cols', 9: 'has'}[c], self.tref(imm())))
            elif c in (6, 10, 11, 12, 13, 14):
                st.append({6: 'L', 10: 'B', 11: 'WTS', 12: 'MAXSEQ', 13: 'EXACT', 14: 'CHUNK'}[c])
            elif c == 15:
                st.append('count(%s)' % self.sref(imm()))
            elif c == 0x29:
                st.append('V')
            elif c == 0x27:
                st.append('DRAFT')
            elif c == 0x2b:
                st.append('STEER')
            elif c == 0x28:
                n = imm()
                need(n in OPS, 'serves: no op %d' % n)
                st.append('serves(%s)' % OPS[n])
            elif c == 0x26:
                x = self.sref(imm())
                st.append('ends(%s, %s)' % (x, self.sref(imm())))
            elif c in BIN:
                x, y = pop(2)
                st.append('(%s %s %s)' % (x, BIN[c], y))
            elif c == 0x1d:
                (x,) = pop(1)
                st.append('!' + x)
            elif c == 0x1e:
                x, y, z = pop(3)
                st.append('(%s ? %s : %s)' % (x, y, z))
            elif c in (0x1f, 0x20):
                x, y = pop(2)
                st.append('%s(%s, %s)' % ('min' if c == 0x1f else 'max', x, y))
            elif c == 0x23:
                (x,) = pop(1)
                st.append('ring(%s)' % x)
            elif c == 0x39:
                x, y, z = pop(3)
                st.append('fdiv64(%s, %s, %s)' % (x, y, z))
            elif c in (0x34, 0x35, 0x36):
                (x,) = pop(1)
                st.append('%s(%s)' % ({0x34: 'f32', 0x35: 'u32', 0x36: 'sqrt'}[c], x))
            else:
                raise Bad('expression byte code 0x%x at %d' % (c, p - 1))
        need(len(st) == 1, 'expression leaves %d values' % len(st))
        return st[0], p - p0

    def graph(self, p, n, ind):
        b = self.b
        end = p + n
        out = []
        while p < end:
            k = b[p]
            if k == 1:
                op, nf = b[p + 1], struct.unpack_from('<H', b, p + 2)[0]
                need(op in OPS, 'op %d' % op)
                name = OPS[op]
                p += 4
                need(p + 8 * nf <= end, 'op fields past the graph')
                fields = []
                order = []
                for i in range(nf):
                    off, kind, z, v = struct.unpack_from('<HBBI', b, p + 8 * i)
                    need(z == 0, 'field padding')
                    key = PER_OP.get(name, {}).get(off) or COMMON.get(off)
                    need(key is not None and key[1] == kind, '%s has no field at %d of kind %d' % (name, off, kind))
                    order.append(0 if kind in (3, 4, 5) else 1)
                    if kind in (3, 4, 5, 6):
                        val = self.tref(v)
                    elif kind == 7:
                        need(v < len(self.acts), 'activation %d' % v)
                        val = 'a%d' % v
                    elif kind == 8:
                        need(v < len(self.states), 'state %d' % v)
                        val = 'st%d' % v
                    elif kind == 9:
                        need((v & 0x7fffffff) < len(self.ropes), 'rope %d' % v)
                        need(bool(v >> 31) == (key[0] == 'sin'), 'rope sine bit')
                        val = 'r%d' % (v & 0x7fffffff)
                    else:
                        val = self.eref(v)
                    fields.append('%s=%s' % (key[0], val))
                need(order == sorted(order), '%s: weights not first' % name)
                p += 8 * nf
                out.append(ind + name + ' ' + ' '.join(fields))
            elif k == 2:
                need(b[p + 1:p + 4] == b'\0\0\0', 'for padding')
                e, ln = struct.unpack_from('<II', b, p + 4)
                need(p + 12 + ln <= end, 'for body past its graph')
                out.append(ind + 'for L in ' + self.eref(e))
                out += self.graph(p + 12, ln, ind + '  ')
                out.append(ind + 'end')
                p += 12 + ln
            elif k == 3:
                need(b[p + 1:p + 4] == b'\0\0\0', 'if padding')
                e, lt, le = struct.unpack_from('<III', b, p + 4)
                need(p + 16 + lt + le <= end, 'if bodies past their graph')
                out.append(ind + 'if ' + self.eref(e))
                out += self.graph(p + 16, lt, ind + '  ')
                if le:
                    out.append(ind + 'else')
                    out += self.graph(p + 16 + lt, le, ind + '  ')
                out.append(ind + 'end')
                p += 16 + lt + le
            else:
                raise Bad('graph record %d at %d' % (k, p))
        need(p == end, 'graph record past its end')
        return out

    def dump(self):
        h = self.h
        o = []
        o.append('family %d  tokenizer %d  weights %s  flags %d  short %s  %d bytes' % (
            h['family'], h['tokenizer'], {0: 'pack', 1: 'gguf'}.get(h['layout'], h['layout']),
            h['flags'], self.sref(h['short']), len(self.b)))
        o.append('arch ' + ' '.join(self.strings[a] for (a,) in self.arch))
        o.append('context cap=%s per_pos=%s reserve=%s' % tuple(self.eref(h[k]) for k in ('cap', 'per_pos', 'reserve'))
                 + ('' if h.get('cache', NONE) == NONE else ' cache=' + self.eref(h['cache'])))
        o.append('scratch ' + ('-' if h['scratch'] == NONE else self.eref(h['scratch'])))
        if h.get('req', NONE) != NONE:
            o.append('requires ' + self.eref(h['req']))
        if h.get('check', NONE) != NONE:
            o.append('check ' + self.eref(h['check']))
        if h.get('visits', NONE) != NONE:
            o.append('visits count=%s layer=%s' % (self.eref(h['visits']), self.eref(h['layer'])))
        o.append('strings ' + ' '.join('%d:"%s"' % x for x in enumerate(self.strings)))
        for i, (e, f) in enumerate(self.scalars):
            o.append('%s s%d = %s' % ('f32' if f else 'u32', i, self.eref(e)))
        for i, ((n, l, opt), (m,), (pk, pa, pr, pn), (tt,), (sk, sm)) in enumerate(zip(self.tensors, self.tmask, self.tx, self.tt, self.sh)):
            ty = [GTYPES.get(t, str(t)) for t in range(32) if (m & ~tt) >> t & 1]
            if tt:
                ty += ['test'] + [GTYPES.get(t, str(t)) for t in range(32) if tt >> t & 1]
            perm = ''
            if pk == 1:
                perm = ' perm pairs hd=%s' % self.eref(pa)
            elif pk == 2:
                perm = ' perm partial hd=%s rot=%s rows=%s' % (self.eref(pa), self.eref(pr), self.eref(pn))
            elif pk == 3:
                perm = ' perm experts'
            elif pk == 5:
                perm = ' perm floats'
            elif pk == 4:
                perm = ' perm pad to=%s' % self.eref(pa)
            shape = ' shape k=%s%s' % (self.eref(sk), '' if sm == NONE else ' m=' + self.eref(sm))
            o.append('%s t%d %s%s%s%s%s' % ('ltensor' if l else 'tensor', i, self.sref(n),
                                             ' optional' if opt else '', (' types ' + ' '.join(ty)) if ty else '', perm, shape))
        for i, (e, r, base) in enumerate(self.acts):
            if r == 2:
                o.append('view a%d = a%d + %s' % (i, base, self.eref(e)))
            else:
                o.append('act a%d %s%s' % (i, self.eref(e), ' rows' if r else ''))
        for i, (e, w, z) in enumerate(self.states):
            o.append('state st%d %s%s%s' % (i, self.eref(e), '' if w == NONE else ' when ' + self.eref(w),
                                             ' zero' if z else ''))
        for i, ((k, t, d), (rr, rf, ra)) in enumerate(zip(self.ropes, self.rx)):
            x = ''.join(s for s in ((' rot=' + self.eref(rr)) if rr != NONE else '',
                                    (' freqs=' + self.tref(rf)) if rf != NONE else '',
                                    (' factor=' + self.eref(ra)) if ra != NONE else ''))
            o.append('rope r%d %s theta=%s dims=%s%s' % (i, {1: 'static', 2: 'angles', 3: 'logscale'}[k], self.eref(t), self.eref(d), x))
        for g in ('forward', 'head'):
            o.append('graph ' + g)
            o += self.code[g]
            o.append('end')
        return '\n'.join(o)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) != 1:
        raise SystemExit(__doc__)
    try:
        p = Prog(open(args[0], 'rb').read())
    except (Bad, struct.error, UnicodeDecodeError, KeyError) as e:
        raise SystemExit('opdump: %s: %s' % (args[0], e))
    if '--check' not in sys.argv:
        print(p.dump())


if __name__ == '__main__':
    main()
