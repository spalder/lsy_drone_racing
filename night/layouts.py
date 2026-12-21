"""Check the new layouts and score a policy on level 3, level 2 and tight ones: python layouts.py a.pkl ..."""
import sys, pickle, jax, numpy as np, fastenv as fe, ppo
n = 4096; S = {nm: fe.sample_resets(jax.random.key(7), n, 1.0, mix=m) for nm, m in (("level 3", (0., 0.)), ("level 2", (1., 0.)), ("tight", (0., 1.)))}
for nm, s in S.items():
    g, o, p = np.asarray(s["gpos"])[..., :2], np.asarray(s["opos"])[..., :2], np.asarray(s["pos"])[:, None, :2]; d = lambda a, b: np.linalg.norm(a[:, :, None] - b[:, None], axis=-1)
    _, sg, dp = fe.clearances(s["pos"], fe.q2m(s["quat"]), s["gpos"], s["gR"], s["opos"]); print(f"{nm}: closest gates {np.quantile((d(g,g)+9*np.eye(4)).min((1,2)),[0,.05,.5]).round(2)} gate-pole {np.quantile(d(g,o).min((1,2)),[0,.05,.5]).round(2)} start-gate min {d(p,g).min():.2f} start in collision {np.mean((np.asarray(sg).min((-1,-2))<0)|(np.asarray(dp).min(-1)<0)):.4f}")
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c)
    for nm, s in S.items(): e = ppo.summarize({k: np.asarray(v) for k, v in ppo.evaluate(d["P"], d["on"], jax.random.key(1), n, 1500, c["tilt"], c["cscale"], s0=s)[0].items()}); print(f"{f} {nm}: fin {e['fin']:.4f} box {e['box']:.4f} lap {e['lap']:.2f} finish speed {e['vf']:.1f} (90% {e['vf90']:.1f}) fails {e['fail_pass']}")
