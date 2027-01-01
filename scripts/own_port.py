"""own_port.py -- a port for a program that a test starts in a while.

Not one that the system chooses (bind to port 0): between the look and the program's start it gives the same one to
somebody's outgoing connection, or to the next who asks.  One of LISTEN, below those that the system gives away, tried, let go
and lent to this process until it ends: the name tie-port-N in the kernel's own list of socket names (Linux), which no two
hold at a time, whoever they are, and which goes with its holder.  So of the tests that ask here no two get the same one, however
long a program takes to start.  FROM is for the numbers that a test's own connections come from: free_port gives none of it."""
import random
import socket
import sys

LISTEN, FROM = range(10240, 20000), range(20000, 32000)
LENT = []                                       # (the names, for as long as this process lives)


def lend(port, kind):
    """True: nobody else who asks here gets it"""
    if not sys.platform.startswith("linux"):
        return True
    s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    try:
        s.bind("\0tie-port-%d-%d" % (kind, port))
    except OSError:
        s.close()
        return False
    LENT.append(s)
    return True


def free_port(kind=socket.SOCK_STREAM):
    try:
        with open("/proc/sys/net/ipv4/ip_local_port_range") as f:
            low = int(f.read().split()[0])
    except OSError:
        low = 32768
    for _ in range(4 * len(LISTEN)):
        p = random.SystemRandom().choice(LISTEN) if low >= LISTEN.stop else 0
        with socket.socket(socket.AF_INET, kind) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", p))
            except OSError:
                continue
            p = s.getsockname()[1]
            if lend(p, kind):
                return p
    raise RuntimeError("no free port")
