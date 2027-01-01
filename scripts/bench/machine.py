"""What the bench tools know about the machine that they run on: its cores and GPU, the mode in which TIE's server starts the
engine there (server/promptmode.go), and every llama.cpp build that can be its fastest there."""
import os, re, shutil, subprocess

AVX512 = {"avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512_vnni"}
NOSVE = "-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.%d-a+dotprod+fp16%s"
OWN = " -DGGML_OPENMP=OFF"          # (llama.cpp's own threads)


def said(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def flags():
    """the CPU's features, as Linux names them"""
    try:
        with open("/proc/cpuinfo") as f:
            m = re.search(r"^(?:flags|Features)\s*:\s*(.*)$", f.read(), re.M)
    except OSError:
        return set()
    return set(m[1].split()) if m else set()


def architecture(model):
    """general.architecture of a GGUF file: writers put it first"""
    with open(model, "rb") as f:
        h = f.read(1 << 16)
    m = re.search(rb"general\.architecture\x08\0\0\0(.)\0{7}", h, re.S)
    return h[m.end():m.end() + m[1][0]].decode() if m else ""


def server_mode(model=None):
    """the mode that TIE's server takes on this CPU (server/promptmode.go), for this file if one is named"""
    if os.uname().machine != "x86_64":
        return "--fast"
    f = flags()
    if model and architecture(model) == "qwen35":
        return "--exact"
    if not AVX512 <= f:
        return "--fast-native" if {"avx2", "fma", "f16c"} <= f else "--exact"
    if {"amx_int8", "amx_tile"} <= f:
        return "--fast-prompt"
    with open("/proc/cpuinfo") as c:
        return "--fast-native" if "AuthenticAMD" in c.read() else "--exact"


def machine():
    """-> {name, kind: cpu | cuda | rocm | metal, cpus, cores, nodes, gpu}"""
    u = os.uname()
    if u.sysname == "Darwin":
        n = int(said("sysctl", "-n", "hw.perflevel0.physicalcpu") or os.cpu_count())
        return dict(name=said("sysctl", "-n", "machdep.cpu.brand_string").strip(), kind="metal", cpus=os.cpu_count(), cores=n, nodes=1, gpu="Metal")
    cpus = len(os.sched_getaffinity(0))
    cores = len({l for l in said("lscpu", "-p=CORE,SOCKET").splitlines() if l and l[0] != "#"}) or cpus
    nodes = len([d for d in os.listdir("/sys/devices/system/node") if re.fullmatch(r"node\d+", d)]) if os.path.isdir("/sys/devices/system/node") else 1
    m = re.search(r"^Model name:\s*(.*)$", said("lscpu"), re.M)
    gpu, kind = said("nvidia-smi", "--query-gpu=name", "--format=csv,noheader").strip().split("\n")[0], "cuda"
    if not gpu and shutil.which("rocminfo"):
        g = re.findall(r"Marketing Name:\s*(.*?)\s*\n(?:.*\n)*?\s*Device Type:\s*(\w+)", said("rocminfo"))
        gpu, kind = next((n for n, t in g if t == "GPU"), ""), "rocm"
    return dict(name=gpu or (m[1] if m else u.machine), kind=kind if gpu else "cpu", cpus=cpus, cores=min(cores, cpus), nodes=nodes, gpu=gpu)


def builds(m):
    """every build of llama.cpp that may be its fastest on this machine -> {name: cmake's options}.  A CPU's native build isn't always:
    on ARM servers with SVE it reads up to 4.6 times slower than one without"""
    f, arm = flags(), os.uname().machine in ("aarch64", "arm64")
    if m["kind"] == "metal":
        return {"metal": "-DGGML_METAL=ON"}
    if m["kind"] == "cuda":
        return {"cuda": "-DGGML_CUDA=ON"}
    if m["kind"] == "rocm":
        return {"hip": "-DGGML_HIP=ON", "vulkan": "-DGGML_VULKAN=ON"}
    r = {"native": "-DGGML_NATIVE=ON", "native-own": "-DGGML_NATIVE=ON" + OWN}
    if arm:
        plain = NOSVE % ((6, "+i8mm") if "i8mm" in f else (2, "")) if "sve" in f else "-DGGML_NATIVE=ON"
        if "sve" in f:
            r.update({"nosve": plain, "nosve-own": plain + OWN})
        r["kleidi-own"] = plain + OWN + " -DGGML_CPU_KLEIDIAI=ON"
    return r
