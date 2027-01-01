"""casefile.py -- reads a .case file (kcase.py writes them) for the programs here that run one"""
import struct


def read(b):
    """(name, [launch], [buffer]) as dicts; ValueError where a part isn't in the file or names what there isn't"""
    def need(ok, what):
        if not ok:
            raise ValueError("a case file that can't be read: " + what)

    def take(p, n, what):
        need(p + n <= len(b), what + " past its end")
        return b[p:p + n], (p + n + 7) & ~7
    need(b[:8] == b"G11CASE2" and len(b) >= 24, "no G11CASE2")
    nl, nb, nn = struct.unpack_from("<III", b, 8)
    name, p = take(24, nn, "its name")
    launches, bufs = [], []
    for _ in range(nl):
        head, p = take(p, 32, "a launch")
        kd, gx, gy, gz, blk, lds, nk, nr = struct.unpack("<8I", head)
        karg, p = take(p, nk, "a launch's arguments")
        rel, p = take(p, 8 * nr, "relocations")
        rel = [struct.unpack_from("<II", rel, 8 * i) for i in range(nr)]
        need(all(o + 8 <= nk and i < nb for o, i in rel), "a relocation of what there isn't")
        launches.append(dict(kd=kd, grid=(gx, gy, gz), block=blk, lds=lds, karg=bytearray(karg), rel=rel))
    for _ in range(nb):
        head, p = take(p, 16, "a buffer")
        fl, fill, n = struct.unpack("<IIQ", head)
        data = exp = None
        if fl & 1:
            data, p = take(p, n, "a buffer's bytes")
        if fl & 2:
            exp, p = take(p, n, "a buffer's expected bytes")
        bufs.append(dict(flags=fl, fill=fill, n=n, data=data, exp=exp))
    return name.decode(), launches, bufs
