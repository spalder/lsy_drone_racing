"""Thermal watchdog for the overnight jobs. Freezes night.slice long before 90 C, kills it if needed.

Only touches processes inside night.slice (our own). Soft limit -> freeze, resume after a sustained
cool-down that doubles with every trip. Hard limit, or still too hot while frozen -> SIGKILL the slice.
Unreadable sensors count as too hot. heartbeat is refreshed every loop; trainers stop without it.
"""
import argparse, csv, glob, os, signal, subprocess, time
from datetime import datetime
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cpu_soft", type=float, default=85.0); ap.add_argument("--cpu_hard", type=float, default=88.5)
ap.add_argument("--gpu_soft", type=float, default=82.0); ap.add_argument("--gpu_hard", type=float, default=87.0)
ap.add_argument("--cpu_ok", type=float, default=68.0); ap.add_argument("--gpu_ok", type=float, default=62.0)
ap.add_argument("--cool", type=float, default=45.0); ap.add_argument("--min_free_gb", type=float, default=3.0)
ap.add_argument("--slice", default="night.slice"); ap.add_argument("--tag", default="watchdog")
a = ap.parse_args()
HERE = Path(__file__).parent
CG = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service") / a.slice
HW = next(h for h in glob.glob("/sys/class/hwmon/hwmon*") if open(h + "/name").read().strip() == "k10temp")
CPU = sorted(glob.glob(HW + "/temp*_input"))
smi = None

def log(msg):
    line = f"{datetime.now():%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(HERE / "logs" / f"{a.tag}_events.log", "a") as f: f.write(line + "\n")

def gpu_reader():
    """One long-lived nvidia-smi printing a sample per second (cheap)."""
    return subprocess.Popen(["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used,fan.speed",
        "--format=csv,noheader,nounits", "-lms", "700"], stdout=subprocess.PIPE, text=True, bufsize=1)

def pids():
    out = []
    for f in CG.rglob("cgroup.procs"):
        try: out += [int(x) for x in f.read_text().split()]
        except OSError: pass
    return out

def freeze(on):
    try: (CG / "cgroup.freeze").write_text("1" if on else "0")
    except OSError as e:
        if CG.exists(): log(f"cgroup freeze failed ({e}), using signals")
        for p in pids():
            try: os.kill(p, signal.SIGSTOP if on else signal.SIGCONT)
            except OSError: pass

def kill_all(why):
    log(f"KILL slice: {why}")
    try: (CG / "cgroup.kill").write_text("1")
    except OSError:
        for p in pids():
            try: os.kill(p, signal.SIGKILL)
            except OSError: pass

def mem_free_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 2**20

smi = gpu_reader(); os.set_blocking(smi.stdout.fileno(), False)
gpu, gpu_t, buf = None, 0.0, ""
frozen, since_ok, trips, frozen_at, last_csv, hot_frozen = False, None, 0, 0.0, 0.0, 0
mx = [0.0, 0.0]; mxall = [0.0, 0.0]
path = HERE / "logs" / f"{a.tag}_temps.csv"; new = not path.exists()
out = open(path, "a", newline=""); w = csv.writer(out)
if new: w.writerow(["time", "cpu_max", "gpu_max", "gpu_w", "gpu_util", "gpu_mem", "fan", "mem_free_gb", "frozen", "trips"])
freeze(False); log(f"start {vars(a)} slice={CG}")
while True:
    t = time.time()
    try: chunk = smi.stdout.read() or ""
    except (TypeError, BlockingIOError): chunk = ""
    buf = (buf + chunk)[-2000:]
    lines = buf.split("\n")
    if len(lines) > 1:
        try: gpu, gpu_t = [float(x) if x.strip()[0].isdigit() else 0.0 for x in lines[-2].split(",")], t
        except (ValueError, IndexError): pass
        buf = lines[-1]
    if smi.poll() is not None or t - gpu_t > 15:
        try: smi.kill()
        except OSError: pass
        smi = gpu_reader(); os.set_blocking(smi.stdout.fileno(), False); gpu_t = max(gpu_t, t - 9)
    try: cpu = max(int(open(c).read()) / 1000 for c in CPU)
    except OSError: cpu = 999.0
    g = gpu[0] if gpu and t - gpu_t < 8 else (999.0 if t - gpu_t > 8 and gpu else 0.0)
    mx = [max(mx[0], cpu), max(mx[1], g)]; mxall = [max(mxall[0], cpu), max(mxall[1], g)]
    free = mem_free_gb()
    if free < a.min_free_gb and pids(): kill_all(f"only {free:.1f} GB RAM available")
    if not frozen and (cpu >= a.cpu_soft or g >= a.gpu_soft):
        freeze(True); frozen, since_ok, frozen_at = True, None, t; trips += 1; hot_frozen = 0
        log(f"FREEZE #{trips}: cpu {cpu:.1f} gpu {g:.1f}")
    elif frozen:
        if cpu >= a.cpu_hard or (g >= a.gpu_hard and g < 900): hot_frozen += 1
        if hot_frozen >= 4 and t - frozen_at > 2 and pids(): kill_all(f"still hot while frozen: cpu {cpu:.1f} gpu {g:.1f}"); hot_frozen = 0
        ok = cpu < a.cpu_ok and g < a.gpu_ok
        since_ok = (since_ok or t) if ok else None
        need = a.cool * 2 ** min(trips - 1, 4)
        if since_ok and t - since_ok >= need:
            freeze(False); frozen = False; log(f"RESUME after {t - frozen_at:.0f} s: cpu {cpu:.1f} gpu {g:.1f}")
    (HERE / "logs" / "heartbeat").write_text(f"{t} {int(frozen)} {trips} {mxall[0]:.1f} {mxall[1]:.1f}")
    if t - last_csv >= 10:
        w.writerow([f"{datetime.now():%m-%d %H:%M:%S}", f"{mx[0]:.1f}", f"{mx[1]:.1f}", *(gpu[1:] if gpu else [""] * 4), f"{free:.1f}", int(frozen), trips])
        out.flush(); last_csv = t; mx = [0.0, 0.0]
    time.sleep(max(0.05, 0.5 - (time.time() - t)))
