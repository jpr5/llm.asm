"""Shared publication of generated binary artifacts."""
import contextlib
import os
import stat
from typing import Optional

ACL = "system.posix_acl_access"         # (Linux. macOS has access lists too, which Python can't read)


def acl_of(path):
    """A file's access list as Linux keeps it, or None"""
    try:
        return os.getxattr(path, ACL)
    except (AttributeError, OSError):
        return None


def keep_access(fd: int, old: os.stat_result, acl: Optional[bytes]):
    """Give the open file the owner, the group, the access bits and the access list of the file that it replaces.  Where that
    can't be done it's its owner's alone: nobody may read the new file who couldn't read the old one."""
    os.fchmod(fd, stat.S_IMODE(old.st_mode) & 0o600)
    now = os.fstat(fd)
    try:
        if (now.st_uid, now.st_gid) != (old.st_uid, old.st_gid):
            os.fchown(fd, old.st_uid, old.st_gid)
        if acl is not None:
            os.setxattr(fd, ACL, acl)
        elif acl_of(fd) is not None:    # one that the folder gives to what is made in it
            os.removexattr(fd, ACL)
    except OSError as e:
        print("note: %s: the new file is its owner's alone, because it can't have the old one's group or access list" % e)
        return
    os.fchmod(fd, stat.S_IMODE(old.st_mode) & 0o777)


@contextlib.contextmanager
def atomic_output(out_path: str, *, preserve: Optional[os.stat_result] = None):
    """Replace a destination after a complete write to a sibling file.

    A file that is there already keeps its owner, group and access; preserve is its
    state if the caller has read that before.  A new one gets what the umask says.
    """
    tmp_path = f"{out_path}.tmp{os.getpid()}"
    acl = None
    if preserve is None:
        with contextlib.suppress(OSError):
            preserve = os.stat(out_path)
    if preserve is None:
        out = open(tmp_path, "xb")
    else:
        acl = acl_of(out_path)
        out = open(tmp_path, "xb", opener=lambda path, flags: os.open(path, flags, preserve.st_mode & 0o600))
    try:
        with out:
            yield out
            out.flush()
            fd = out.fileno()
            if preserve is not None:
                keep_access(fd, preserve, acl)
            os.fsync(fd)
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_path)
        raise
