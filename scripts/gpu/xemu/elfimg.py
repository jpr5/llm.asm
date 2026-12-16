"""elfimg.py -- a section's bytes and its symbols from an ELF64 relocatable
object (NASM elf64 output), for running upstream's kernel objects in xemu."""
import struct


def load(path, section=".rodata"):
    """-> (bytes of the section, {symbol: offset in it})"""
    b = open(path, "rb").read()
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3a)
    secs = []
    for i in range(shnum):
        name, typ, flags, addr, off, size, link, info, align, entsize = struct.unpack_from(
            "<IIQQQQIIQQ", b, shoff + i * shentsize)
        secs.append(dict(name=name, type=typ, off=off, size=size, link=link, entsize=entsize))
    sstr = secs[shstrndx]

    def nm(tab, o):
        s = b[tab["off"] + o:]
        return s[:s.index(b"\0")].decode()
    for s in secs:
        s["sname"] = nm(sstr, s["name"])
    idx = next(i for i, s in enumerate(secs) if s["sname"] == section)
    data = b[secs[idx]["off"]:secs[idx]["off"] + secs[idx]["size"]]
    syms = {}
    for s in secs:
        if s["type"] != 2:              # SHT_SYMTAB
            continue
        strtab = secs[s["link"]]
        for j in range(s["size"] // 24):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                "<IBBHQQ", b, s["off"] + j * 24)
            if st_shndx == idx and st_name:
                syms[nm(strtab, st_name)] = st_value
    return data, syms
