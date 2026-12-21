"""Final judge: the numpy controller on the OFFICIAL env with the unmodified level3.toml (attitude mode), ground starts.
python official_eval.py runs/<name>/best.pkl [n=2048] [seed=100]"""
import os, sys, pickle; os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
from pathlib import Path
import numpy as np, jax, jax.numpy as jp
from lsy_drone_racing.control.night_racer import NightPolicy
from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
from lsy_drone_racing.utils import load_config
HERE = Path(__file__).parent

def export(pkl, out):
    d = pickle.load(open(pkl, "rb")); L = d["P"]["pi"]; c = d["cfg"]
    np.savez(out, n_layers=len(L), mean=d["on"][0], std=np.sqrt(np.asarray(d["on"][1]) + 1e-5), tilt=c["tilt"], cscale=c["cscale"], feat=c.get("feat", 0),
             **{f"W{i}": np.asarray(w) for i, (w, _) in enumerate(L)}, **{f"b{i}": np.asarray(b) for i, (_, b) in enumerate(L)})

def run(npz, n=2048, seed=100, device="gpu"):
    c = load_config(HERE.parent / "config" / os.environ.get("CFG", "level3.toml"))
    if os.environ.get("DYN"): c.sim.dynamics = os.environ["DYN"]; print("dynamics:", c.sim.dynamics)  # stress test only
    env = VecDroneRaceEnv(num_envs=n, freq=c.env.freq, sim_config=c.sim, track=c.env.track, sensor_range=c.env.sensor_range, control_mode="attitude",
                          disturbances=c.env.get("disturbances"), randomizations=c.env.get("randomizations"), seed=seed, device=device)
    obs, _ = env.reset(seed=seed); pol = NightPolicy(npz); pol.reset(n)
    from lsy_drone_racing.envs.race_core import obs as robs
    done = np.zeros(n, bool); fin = np.zeros(n, bool); lap = np.full(n, np.nan); k = np.zeros(n, int); zmax = np.zeros(n); ill = np.zeros(n, bool); ext = np.zeros((n, 2))
    gp, gq = np.asarray(env.data.gates_pos), np.asarray(env.data.gates_quat)
    from lsy_drone_racing.control.night_racer import _mat
    gR = _mat(gq); last = np.asarray(obs["pos"])
    for t in range(1500):
        o = {k_: np.asarray(v) for k_, v in obs.items()}; obs, _, term, trunc, _ = env.step(jp.asarray(pol(o)))
        L = ~done; p, kn = np.asarray(obs["pos"]), np.asarray(obs["n_gates_passed"]); term = np.asarray(term); f = (kn >= 5) & L
        a = np.einsum("ngji,ngj->ngi", gR, last[:, None] - gp); b = np.einsum("ngji,ngj->ngi", gR, p[:, None] - gp); al = (-a[..., 0] / np.where(a[..., 0] == b[..., 0], 1, b[..., 0] - a[..., 0]))[..., None]
        cross = (np.sign(a[..., 0]) != np.sign(b[..., 0])) & (np.abs(al * b[..., 1:] + (1 - al) * a[..., 1:]) < .225).all(-1)
        ill |= L & ~term & (cross.sum(-1) > (kn > k)); last = p
        alive = L & ~term; zmax[alive] = np.maximum(zmax, p[:, 2])[alive]; ext[alive] = np.maximum(ext, np.abs(p[:, :2]))[alive]
        fin |= f; lap[f] = (t + 1) / 50; k[L] = kn[L]; done |= f | term
        if done.all(): break
    env.close(); se = np.sqrt(fin.mean() * (1 - fin.mean()) / n)
    strict = fin & ~ill & (zmax < 1.55); box = strict & (ext[:, 0] < 2.5) & (ext[:, 1] < 1.5)
    print(f"OFFICIAL {npz}: finished {fin.mean():.2%} +- {se:.2%} (n={n}, seed {seed}) | crashed {(done & ~fin).mean():.2%} timeout {(~done).mean():.2%} | strict {strict.mean():.2%}, inside safety box {box.mean():.2%} (illegal gate {(ill).mean():.2%}, above poles {(zmax>1.55).mean():.2%})")
    print(f"   lap median {np.nanmedian(lap) if fin.any() else np.nan:.2f} s, 90% {np.nanquantile(lap,.9) if fin.any() else np.nan:.2f} s, best {np.nanmin(lap) if fin.any() else np.nan:.2f} s | fails by pass {np.bincount(k[~fin], minlength=5)[:5].tolist()} | max |x| {ext[:,0].max():.2f} |y| {ext[:,1].max():.2f} z {zmax.max():.2f}")
    return fin

if __name__ == "__main__":
    src = Path(sys.argv[1]); kw = {a.split("=")[0]: int(a.split("=")[1]) for a in sys.argv[2:]}
    out = src.with_suffix(".npz") if src.suffix == ".pkl" else src
    if src.suffix == ".pkl": export(src, out)
    run(out, **kw)
