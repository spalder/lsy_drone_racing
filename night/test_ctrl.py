"""The numpy controller must compute exactly what the JAX policy computes (CPU)."""
import os; os.environ["JAX_PLATFORMS"] = "cpu"
import sys, pickle, tempfile, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo, official_eval as oe
from scipy.spatial.transform import Rotation as Ro
from lsy_drone_racing.control.night_racer import NightPolicy
f = sys.argv[1]; d = pickle.load(open(f, "rb")); ppo.configure(d["cfg"]); tmp = tempfile.mkdtemp() + "/t.npz"; oe.export(f, tmp); pol = NightPolicy(tmp); n = 512
s = fe.sample_resets(jax.random.key(3), n, 0.2, .5); s["act"] = jax.random.normal(jax.random.key(1), (n, 3)) * .5; s["ah"] = jp.concatenate([s["act"][:, None], jax.random.normal(jax.random.key(2), (n, 3, 3)) * .5], 1)
vis = np.asarray(s["gv"])[..., None]; mq = lambda R: Ro.from_matrix(np.asarray(R).reshape(-1, 3, 3)).as_quat().reshape(n, 4, 4)
o = dict(pos=s["pos"], quat=s["quat"], vel=s["vel"], ang_vel=s["w"], n_gates_passed=s["k"], gate_sequence=jp.tile(fe.SEQ, (n, 1)),
         gates_pos=np.where(vis, s["gpos"], s["ngpos"]), gates_quat=np.where(vis, mq(s["gR"]), mq(s["ngR"])), gates_visited=s["gv"],
         obstacles_pos=np.where(np.asarray(s["ov"])[..., None], s["opos"], s["nopos"]), obstacles_visited=s["ov"])
o = {k: np.asarray(v) for k, v in o.items()}; pol.reset(n); pol.act = np.asarray(s["act"]); pol.old = np.asarray(s["ah"][:, 1:]); x, _ = pol.observe(o); xj = np.asarray(ppo.observe(s)); cmd = pol(o); s2 = ppo.push_act(s, jp.asarray(pol.act)); assert np.allclose(pol.old, np.asarray(s2["ah"])[:, 1:]), "memory order"
a = jp.clip(ppo.policy(d["P"], d["on"], ppo.observe(s)), -1.5, 1.5); cj = np.array(ppo.command(a, ppo.frame(s)[0], d["cfg"]["tilt"], d["cfg"]["cscale"]))
cj[:, 3] = np.clip(cj[:, 3], 4 * fe.TMIN, .8)
print("max obs difference", np.abs(x - xj).max(), " max command difference", np.abs(cmd - cj).max())
