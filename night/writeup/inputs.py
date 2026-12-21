"""Data of input_vector.html: one flight of the shipped controller in the official simulator.
Run in night/:  . ./env.sh; ./run.sh $PY writeup/inputs.py [seed=2026] [track=0]"""
import os, sys, json; os.environ["JAX_PLATFORMS"] = "cpu"
from pathlib import Path
import numpy as np, jax.numpy as jp
from lsy_drone_racing.control.night_racer import NightPolicy, _mat, network_path
from lsy_drone_racing.envs.drone_race import VecDroneRaceEnv
from lsy_drone_racing.utils import load_config
A = dict(a.split("=") for a in sys.argv[1:]); seed, n = int(A.get("seed", 2026)), 8; HERE = Path(__file__).parent
c = load_config(HERE.parents[1] / "config" / "level3.toml")
env = VecDroneRaceEnv(num_envs=n, freq=c.env.freq, sim_config=c.sim, track=c.env.track, sensor_range=c.env.sensor_range, control_mode="attitude",
                      disturbances=c.env.get("disturbances"), randomizations=c.env.get("randomizations"), seed=seed, device="cpu")
obs, _ = env.reset(seed=seed); pol = NightPolicy(network_path()); pol.reset(n)
tr = dict(g=np.asarray(env.data.gates_pos), gq=np.asarray(env.data.gates_quat), o=np.asarray(env.data.obstacles_pos)); S = []; done = np.zeros(n, bool); T = np.zeros(n, int); ok = done.copy()
for t in range(700):
    o = {k: np.array(v) for k, v in obs.items()}; x, F = pol.observe(o); assert x.shape[1] == 112
    S.append(dict(o=o, x=x, z=np.clip((x - pol.mean) / pol.std, -8, 8), F=F)); obs, _, term, trunc, _ = env.step(jp.asarray(pol(o)))
    k = np.asarray(obs["n_gates_passed"]); e = (np.asarray(term) | np.asarray(trunc) | (k >= 5)) & ~done; T[e] = t + 1; ok |= e & (k >= 5); done |= e
    if done.all(): break
print("finished", ok, "laps", T / 50)
i = int(A.get("track", 0)); R = lambda a, d=3: np.round(np.asarray(a, float), d).tolist(); fr = []
yaw = lambda q: np.arctan2(_mat(q)[..., 1, 0], _mat(q)[..., 0, 0])
for s in S[:T[i]]:
    o = {k: v[i] for k, v in s["o"].items()}; tg = o["gate_sequence"][min(o["n_gates_passed"], 4)]
    d = np.linalg.norm(o["gates_pos"] - o["pos"], axis=-1); d[tg] += 1e3; e = np.linalg.norm(o["obstacles_pos"][:, :2] - o["pos"][:2], axis=-1)
    fr.append(dict(x=R(s["x"][i]), z=R(s["z"][i], 2), p=R(o["pos"]), v=R(o["vel"]), h=R(np.arctan2(s["F"][i][1, 0], s["F"][i][0, 0])), nose=R(yaw(o["quat"])), k=int(o["n_gates_passed"]), tg=int(tg),
                   g=R(np.c_[o["gates_pos"], yaw(o["gates_quat"])]), gv=o["gates_visited"].astype(int).tolist(), o=R(o["obstacles_pos"][:, :2]), ov=o["obstacles_visited"].astype(int).tolist(),
                   gi=np.argsort(d, kind="stable")[:3].tolist(), oi=np.argsort(e, kind="stable").tolist()))
D = dict(seq=[int(v) for v in S[0]["o"]["gate_sequence"][i]], lap=T[i] / 50, true=dict(g=R(np.c_[tr["g"][i], yaw(tr["gq"][i])]), o=R(tr["o"][i, :, :2])), frames=fr)
html = (HERE / "input_vector.template.html").read_text() if (HERE / "input_vector.template.html").exists() else "/*DATA*/"
(HERE / "input_vector.html").write_text(html.replace("/*DATA*/", json.dumps(D, separators=(",", ":"))))
