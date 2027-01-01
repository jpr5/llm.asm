#!/usr/bin/env python3
"""Host side of shared/net/tokxfer.asm: keeps one blob per 32-bit key as DIR/<key>.tok.

    tools/tokhost.py [--dir DIR] [--bind ADDR] [--port 5555] [--allow ADDR]... [--drop P]

--bind is the address of this machine to listen on (default 127.0.0.1, so by default
only this machine can talk to it). For a board on the LAN give this machine's LAN
address and the board's address: --bind 192.168.1.10 --allow 192.168.1.200.
Listening on all interfaces (--bind 0.0.0.0) is refused unless --allow is given.

--drop P discards a fraction P of the datagrams in each direction, to exercise
the guest's retries. A new upload replaces the stored blob only when it is complete.
There is no authentication and nothing is encrypted: anyone who can reach the port
can read or replace the stored logs. Run it on a trusted network only, and use
--allow with the guest's address to ignore everyone else (an address can be forged).

DIR must not be writable by every user of this machine. The files in it are created
readable by their owner only, and a name that is a link, or is not a plain file, is
neither read nor written. It holds at most 4,096 logs, finished or not, and 4 GiB: what would
go past that isn't taken, so nobody can fill the disk. Delete old ones by hand.
"""
import argparse, os, random, socket, stat, struct, sys, time

MAGIC = b"TKXF"
GET, PUT, DATA, NONE, ACK = 1, 2, 3, 4, 5
HDR = struct.Struct("<4sB3sIIII")  # magic, type, transfer id, key, offset, total, len
MAX_BLOB = 64 << 20  # largest upload accepted
MAX_NAMES, MAX_STORE = 4096, 4 << 30  # what all of them take together
STALE = 300  # seconds after which an unfinished upload of another transfer is dropped
done = {}  # key -> ids of the last uploads that completed, newest last (a repeated chunk is not stored again)
taken = {}  # directory -> bytes in it, counted when an upload begins, and what was written since


def open_blob(path, flags):
    """A file object for a plain file with one name, or None if there is none. Never follows a link."""
    try:
        fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    except FileNotFoundError:
        return None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        os.close(fd)
        raise OSError(f"{path} is not a plain file with one name")
    return os.fdopen(fd, "rb" if flags & os.O_ACCMODE == os.O_RDONLY else "r+b")


def check_store(directory):
    """Why this directory can't be the store, or None."""
    try:
        st = os.stat(directory)
    except OSError as e:
        return str(e)
    if not stat.S_ISDIR(st.st_mode):
        return f"{directory} is not a directory"
    if st.st_mode & stat.S_IWOTH:
        return f"{directory} is writable by every user of this machine: give --dir a private one"
    return None


def in_store(directory):
    """How many logs there are, finished or not, and their bytes."""
    with os.scandir(directory) as d:
        sizes = [e.stat(follow_symlinks=False).st_size for e in d if ".tok" in e.name]
    return len(sizes), sum(sizes)


def drop_stale(directory, key):
    """Remove the unfinished uploads of this key that nobody has touched for STALE seconds."""
    now = time.time()
    for name in os.listdir(directory):
        if name.startswith(f"{key:08x}.tok.") and name.endswith(".part"):
            p = os.path.join(directory, name)
            try:
                if now - os.lstat(p).st_mtime > STALE:
                    os.remove(p)
            except OSError:
                pass


def handle(pkt, directory, log=print):
    """One request datagram -> reply datagram (bytes) or None."""
    if len(pkt) < HDR.size:
        return None
    magic, typ, tid, key, off, total, n = HDR.unpack_from(pkt)
    if magic != MAGIC:
        return None
    path = os.path.join(directory, f"{key:08x}.tok")

    def reply(rtyp, rtotal, data=b""):
        return HDR.pack(MAGIC, rtyp, tid, key, off, rtotal, len(data)) + data

    if typ == GET:
        f = open_blob(path, os.O_RDONLY)
        if f is None:
            log(f"GET {key:08x} -> none")
            return reply(NONE, 0)
        with f:
            size = os.fstat(f.fileno()).st_size
            f.seek(off)
            chunk = f.read(min(n, 1024))
        log(f"GET {key:08x} off {off} -> {len(chunk)}/{size}")
        return reply(DATA, size, chunk)
    if typ == PUT:
        data = pkt[HDR.size:HDR.size + n]
        if len(data) != n or total > MAX_BLOB or off + n > total:
            return None
        # An upload is staged under its own transfer id, so two clients (or an old and a new
        # upload of one client) never mix their chunks, and a repeated chunk is answered only
        # for the transfer that sent it.
        part = f"{path}.{tid.hex()}.part"
        f = open_blob(part, os.O_RDWR)
        if f is None:
            if tid in done.get(key, ()):
                # a chunk of an upload that is complete (its ACK was lost): never store it again,
                # and acknowledge it only while that upload is the stored blob
                f = open_blob(path, os.O_RDONLY) if done[key][-1] == tid else None
                if f is None:
                    return None
                with f:
                    if os.fstat(f.fileno()).st_size != total:
                        return None
                    f.seek(off)
                    return reply(ACK, total) if f.read(n) == data else None
            if off != 0:
                return None
            drop_stale(directory, key)
            names, taken[directory] = in_store(directory)
            if names >= MAX_NAMES or taken[directory] + total > MAX_STORE:
                log(f"PUT {key:08x} refused: the store is full ({names} logs, {taken[directory]} bytes)")
                return None
            f = open_blob(part, os.O_RDWR | os.O_CREAT | os.O_EXCL)
        with f:
            have = os.fstat(f.fileno()).st_size
            f.seek(off)
            if off + n <= have and have:
                # a chunk that is already stored (its ACK was lost): same bytes, same ACK
                return reply(ACK, total) if f.read(n) == data else None
            if off > have:
                return None  # a gap: stop-and-wait never skips ahead
            if directory not in taken:
                taken[directory] = in_store(directory)[1]
            if taken[directory] + n > MAX_STORE:
                log(f"PUT {key:08x} refused: the store is full")
                return None
            taken[directory] += n
            f.write(data)
        if off + n == total:
            os.replace(part, path)
            done[key] = (done.get(key, []) + [tid])[-16:]
        log(f"PUT {key:08x} off {off} len {n}/{total}")
        return reply(ACK, total)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=".")
    ap.add_argument("--bind", default="127.0.0.1", metavar="ADDR",
                    help="this machine's address to listen on (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--allow", action="append", metavar="ADDR",
                    help="answer only this client address (repeatable; default: anyone who can reach --bind)")
    a = ap.parse_args()
    # the addresses as the socket will use them, not as they were typed: 0, 0.0 and 0x0 are 0.0.0.0 too
    try:
        bind = socket.gethostbyname(a.bind) if a.bind else "0.0.0.0"
        allow = {socket.gethostbyname(x) for x in a.allow or ()}
    except OSError as e:
        ap.error(f"--bind and --allow want an IPv4 address: {e}")
    if bind == "0.0.0.0" and not allow:
        ap.error("--bind 0.0.0.0 listens on every interface: give --allow ADDR too, or a --bind address")
    bad = check_store(a.dir)
    if bad:
        ap.error(f"--dir: {bad}")
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind((bind, a.port))
    print(f"tokhost: udp/{bind}:{a.port}, blobs in {os.path.abspath(a.dir)}", flush=True)
    while True:
        pkt, addr = s.recvfrom(2048)
        if allow and addr[0] not in allow:
            continue
        if random.random() < a.drop:
            continue
        try:
            rep = handle(pkt, a.dir, lambda m: print(m, flush=True))
        except OSError as e:
            print(f"refused: {e}", file=sys.stderr, flush=True)
            continue
        if rep is None or random.random() < a.drop:
            continue
        s.sendto(rep, addr)


if __name__ == "__main__":
    main()
