"""Longest spell with the body-z specific force below 0.5 g (the firmware's tumble rule watches this) and lowest values. python lowthrust.py a.pkl"""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
n = 4096; s = fe.sample_resets(jax.random.key(556), n, 1.0); d = pickle.load(open(sys.argv[1], "rb")); c = d["cfg"]; ppo.configure(c)
@jax.jit
def fly(s, key):
    def body(cy, i):
        s, done, run, best, tilt = cy; a = jp.clip(ppo.policy(d["P"], d["on"], ppo.observe(s)), -1.5, 1.5); s1, ev = fe.env_step(s, ppo.command(a, ppo.frame(s)[0], c["tilt"], c["cscale"]), jax.random.fold_in(key, i)); L = ~done; R = fe.q2m(s1["quat"])
        # specific force along body z from the velocity change of this step (includes drag and disturbances)
        f = ((s1["vel"] - s["vel"]) * fe.FREQ + jp.array([0., 0., fe.G])); az = (f * R[:, :, 2]).sum(-1) / fe.G; air = s1["pos"][:, 2] > .1
        run = jp.where(L & air & (az < .5), run + 1, 0); best = jp.maximum(best, run); tilt = jp.maximum(tilt, jp.where(L, jp.arccos(jp.clip(R[:, 2, 2], -1, 1)), 0)); done = done | ev["finished"] | ev["crash"]
        return (jax.tree.map(lambda x, y: jp.where(L.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s1 | ppo.push_act(s, a), s), done, run, best, tilt), None
    return jax.lax.scan(body, (s, jp.zeros(n, bool), jp.zeros(n, jp.int32), jp.zeros(n, jp.int32), jp.zeros(n)), jp.arange(900))[0]
_, _, _, b, tilt = fly(s, jax.random.key(1)); b = np.asarray(b) / 50; print(f"longest spell below 0.5 g: median {np.median(b):.2f} s, 99% {np.quantile(b,.99):.2f} s, max {b.max():.2f} s; flights over 1 s: {np.mean(b>1):.2%} | largest tilt: median {np.degrees(np.median(tilt)):.0f}, max {np.degrees(np.max(tilt)):.0f} deg")
