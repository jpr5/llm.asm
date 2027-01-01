"""at_once(GIB): how many processes of GIB gigabytes each a test may run at a time: as many as this job has CPUs, and no more than
fit into its memory.  A job's memory isn't the machine's: where a control group limits it (a runner with 64 CPUs that gives a job
4 of them and 16 GB, a container), the kernel ends a process of the job when that is full, however much the machine has free."""
import os


def _number(path):
    try:
        with open(path) as f:
            return int(f.read())            # ("max": no limit, ValueError)
    except (OSError, ValueError):
        return None


def free_bytes(root=""):
    """what this process and its children can still have (root: a folder that stands for /, to try this)"""
    free = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    try:
        with open(root + "/proc/meminfo") as f:
            free = min(free, next(int(line.split()[1]) << 10 for line in f if line.startswith("MemAvailable")))
        with open(root + "/proc/self/cgroup") as f:
            group = next((line.rstrip("\n").split("::", 1)[1] for line in f if line.startswith("0::")), "/")
    except (OSError, StopIteration):        # (a Mac)
        return free
    while True:                             # its group's limit, and those of the groups that this one is in
        at = root + "/sys/fs/cgroup" + group.rstrip("/")
        most, used = _number(at + "/memory.max"), _number(at + "/memory.current")
        if most is not None and used is not None:
            try:                            # (what files left in memory goes when it is needed)
                with open(at + "/memory.stat") as f:
                    used -= next(int(line.split()[1]) for line in f if line.startswith("inactive_file "))
            except (OSError, StopIteration):
                pass
            free = min(free, max(0, most - used))
        if group in ("", "/"):
            return free
        group = os.path.dirname(group)


def at_once(gib):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(cpus, int(free_bytes() / (gib * (1 << 30)))))
