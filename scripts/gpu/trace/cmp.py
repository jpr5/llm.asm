#!/usr/bin/env python3
"""cmp.py OLDBIN OLDTRACE NEWBIN NEWTRACE [options] -- two engines' launch
streams (scripts/gpu/trace/trace_nvrm.asm), launch by launch: kernel (by its
symbol in each binary), grid, block, registers, shared memory, carveout,
prefetch, and the constant bank's parameters dword by dword.

Pointers must map one to one between the traces, learned as they appear
(the weights: the same offset from each trace's weight allocation, the one
the most DMA bytes went to). A new 0 where the old value equals the old
previous launch's at that dword, and no launch of that kernel has one in the
new trace, is the old engine's stale argument (not written for that launch): counted per (kernel, dword), not a difference.
Upstream's k_embed_* arguments it does not write are skipped the same way.

  --all          every submit (default: all but the first, a load-time one)
  --max N        differences printed (30)
  --n N          compare the first N launches only
  --skip-old K / --skip-new K   drop the first K launches of a stream
  --reset I,J    forget the pointer map at these launches (graphs that
                 reuse buffers differently)
  --wshift       the weights may sit at a constant other offset
  --same         two programs of the same code: every dword that is no pointer
                 is the same, nothing is stale, and allocations map one to
                 one, too
  --alike        and they ask for their memory in the same order and sizes: a
                 pointer is the same place in the same allocation
  --names        the new stream's kernels too, each once
Status 1: a difference, or not as many launches.
"""
import struct, sys, subprocess, bisect, collections
args = sys.argv
MAX = int(args[args.index('--max') + 1]) if '--max' in args else 30
def opt(n, d):
    return int(args[args.index(n) + 1]) if n in args else d
def load(binp, trp):
    syms = []
    if binp.endswith('.syms'): nm = open(binp).read()       # (cmp_test.py's)
    else: nm = subprocess.run(['nm', binp], capture_output=True, text=True).stdout
    for l in nm.split('\n'):
        p = l.split()
        if len(p) == 3: syms.append((int(p[0], 16), p[2]))
    symd = dict((n, a) for a, n in syms); syms.sort(); sa = [a for a, _ in syms]
    b = open(trp, 'rb').read(); p = 0
    allocs = []; dmas = []; subs = []
    while p < len(b):
        t = chr(b[p])
        if t in 'ADSWH':
            x, y, z = struct.unpack_from('<QQQ', b, p + 8); p += 32
            if t == 'A': allocs.append((x, y))
            elif t == 'D': dmas.append((x, y))
            elif t == 'S': subs.append([]); p += 4 * x      # the pushbuffer follows
        elif t == 'L':
            q = b[p + 16:p + 16 + 256]; c = b[p + 16 + 256:p + 16 + 1024]; p += 16 + 1024
            subs[-1].append((q, c))
        else:
            sys.exit('cmp.py: %s: a record %r at %d that it does not know (a trace with TRACE_DATA?)' % (trp, t, p))
    starts = [a for a, s in allocs]
    def alloc_of(v):
        i = bisect.bisect_right(starts, v) - 1
        if i >= 0 and v < allocs[i][0] + allocs[i][1]: return i
        return None
    dmad = collections.Counter()
    for d, n in dmas:
        i = alloc_of(d)
        if i is not None: dmad[i] += n
    wid = max(dmad, key=lambda i: dmad[i])
    ends = {'sass_begin': 'sass_end', 'sass_kernels_start': 'sass_kernels_end',
            'q35_sass_begin': 'q35_sass_end', 'pack_code_start': 'pack_code_end',
            'ma_sass_kernels_start': 'ma_sass_kernels_end', 'ma_k_gemv_f32_4w': 'ma_sass_moe_end', 'kq128_start': 'kq128_end', 'cut_code_start': 'cut_code_end'}
    def kname(q):
        d = struct.unpack_from('<64I', q)
        return d[48] | ((d[49] & 0x1ffff) << 32)
    progs = collections.Counter(alloc_of(kname(q)) for s in subs for q, c in s)
    img_of = {}
    for i in progs:
        best = None
        for st, en in ends.items():
            if st not in symd or en not in symd: continue
            size = symd[en] - symd[st]
            # (the image whose bytes were copied there; else the largest that fits)
            if allocs[i][1] >= size and allocs[i][1] - size < 0x100000 and (
                    best is None or (size == dmad[i], size) > (best[1] == dmad[i], best[1])):
                best = (st, size)
        img_of[i] = best[0]
    def kernel(q):
        pa = kname(q); i = alloc_of(pa); a = symd[img_of[i]] + pa - allocs[i][0]
        j = bisect.bisect_right(sa, a) - 1
        n = syms[j][1]; o = a - syms[j][0]
        if n.startswith('q35_'): n = n[4:]
        return n if o == 0 else '%s+%x' % (n, o)
    flat = []
    for s in (subs if "--all" in args else subs[1:]):
        for q, c in s:
            d = struct.unpack_from('<64I', q)
            shape = 'g(%d,%d,%d) b%d r%d s%d c%d pf%x' % (d[12], d[13] & 0xffff, d[14] & 0xffff, (d[18] >> 16) & 0xffff,
                    (d[20] >> 8) & 0x1ff, d[17] & 0x3ffff, (d[17] >> 18) & 0x3f, (d[51] >> 9) & 0x7fff)
            flat.append((kernel(q), shape, struct.unpack_from('<64I', c[0x160:0x260]), (d[33] >> 18) & 1))
    return flat, alloc_of, allocs, wid
A, aof, aal, aw = load(args[1], args[2]); B, bof, bal, bw = load(args[3], args[4])
A = A[opt('--skip-old', 0):]; B = B[opt('--skip-new', 0):]
print('launches: old %d, new %d' % (len(A), len(B)))
if '--names' in args: print('kernels: ' + ' '.join(sorted({x[0] for x in B})))
WSH = [0 if '--wshift' not in args else None]
o2n = {}; n2o = {}; a2b = {}; b2a = {}; nd = 0; stale = collections.Counter(); invd = 0
ALIKE = '--alike' in args; SAME = ALIKE or '--same' in args
def ptr_ok(vo, vn):
    io = aof(vo) if vo > 0x100000 else None; inn = bof(vn) if vn > 0x100000 else None
    if ALIKE: return None if io is None and inn is None else io == inn and vo - aal[io][0] == vn - bal[inn][0]
    if io is None or inn is None: return None
    if SAME:                                                # (an allocation is another one's place, always the same)
        if a2b.setdefault(io, inn) != inn or b2a.setdefault(inn, io) != io: return False
    elif (io == aw) != (inn == bw): return False            # (the weights for something else)
    if io == aw and inn == bw:
        d = (vo - aal[aw][0]) - (vn - bal[bw][0])
        if WSH[0] is None: WSH[0] = d
        return d == WSH[0]
    if vo in o2n: return o2n[vo] == vn
    if vn in n2o: return False
    o2n[vo] = vn; n2o[vn] = vo; return True
LIVE = {(x[0], i) for x in B for i in range(64) if x[2][i]}     # what the new engine writes for some launch of that kernel is no leftover
HIGH = [{a >> 32 for a, _ in al} for al in (aal, bal)]
def low_ok(vo, vn):
    return any(ptr_ok(h << 32 | vo, g << 32 | vn) for h in HIGH[0] for g in HIGH[1])
resets = [int(x) for x in args[args.index('--reset') + 1].split(',')] if '--reset' in args else []
for li in range(min(len(A), len(B), opt('--n', 1 << 30))):
    if li in resets: o2n.clear(); n2o.clear()
    ka, sa_, pa, ia = A[li]; kb, sb, pb, ib = B[li]
    bad = []
    if ka != kb: bad.append('kernel %s vs %s' % (ka, kb))
    if sa_ != sb: bad.append('shape %s vs %s' % (sa_, sb))
    if SAME and ia != ib: bad.append('invalidate %d vs %d' % (ia, ib))
    invd += ia != ib
    i = 0
    while i < 64:
        if i % 2 == 0:
            vo = pa[i] | (pa[i + 1] << 32); vn = pb[i] | (pb[i + 1] << 32)
            r = ptr_ok(vo, vn) if vo != vn or ALIKE else True
            if r is None and vo == vn: r = True
            if r is True: i += 2; continue
            if r is False: bad.append('p@%x ptr %x vs %x' % (i * 4, vo, vn)); i += 2; continue
        if pa[i] != pb[i]:
            if not SAME and pb[i] == 0 and li > 0 and pa[i] == A[li - 1][2][i] and (kb, i) not in LIVE: stale[(ka, i * 4)] += 1
            elif low_ok(pa[i], pb[i]): pass     # (a pointer's lower half, left where another argument wrote over the upper one)
            elif not SAME and pb[i] == 0 and ka.startswith('k_embed_') and (2 <= i < 4 or i >= 12): stale[(ka, i * 4)] += 1
            else: bad.append('d@%x %x vs %x' % (i * 4, pa[i], pb[i]))
        i += 1
    if bad:
        nd += 1
        if nd <= MAX: print('launch %d %s: %s' % (li, ka, '; '.join(bad)))
print('launch differences: %d (cbuf-invalidate bit differs on %d)' % (nd, invd))
ks = collections.defaultdict(list)
for (k, off), n in stale.items(): ks[k].append(off)
for k in sorted(ks): print('  stale skipped %-34s %s' % (k, ' '.join('%x' % o for o in sorted(ks[k]))))
sys.exit(nd > 0 or not A or len(A) != len(B) and '--n' not in args)
