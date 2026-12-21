"""Break the policy on purpose: python stress.py a.pkl [b.pkl ...] [n=2048]. Prints completion (inside all rules) for one disturbance at a time."""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
from functools import partial
files = [a for a in sys.argv[1:] if "=" not in a]; n = int(dict(a.split("=") for a in sys.argv[1:] if "=" in a).get("n", 2048)); DMAX = 6

@partial(jax.jit, static_argnames=("tilt", "cscale", "steps"))
def fly(P, on, s, key, q, tilt, cscale, steps=900):
    """q: dict of scalars: gain, delay (steps), wind (N, random horizontal direction), gust (N, changes every 0.5 s), noise level, off (rad attitude bias)."""
    m = s["pos"].shape[0]; kw, kl = jax.random.split(key); th = jax.random.uniform(kw, (m,), maxval=2 * jp.pi); dirn = jp.stack([jp.cos(th), jp.sin(th), 0 * th], -1)
    buf = jp.tile(ppo.HOV * jp.array([1., 1., 1., .2]), (DMAX + 1, m, 1)); bias = q["off"] * jp.stack([jp.sin(3 * th), jp.cos(5 * th), 0 * th, 0 * th], -1)
    def body(cy, i):
        s, buf, done, fin, bad = cy; k = jax.random.fold_in(kl, i); k1, k2, k3 = jax.random.split(k, 3)
        a = jp.clip(ppo.policy(P, on, ppo.observe(ppo.noisy(s, k3, q["noise"]))), -1.5, 1.5); F, _, _ = ppo.frame(s); cmd = ppo.command(a, F, tilt, cscale)
        buf = jp.concatenate([cmd[None], buf[:-1]]); c = buf[q["delay"].astype(int)]; c = (c + bias) * jp.array([1., 1., 1., 0.]) + c * jp.array([0., 0., 0., 1.]) * q["gain"]; lo, hi = 4 * fe.TMIN, 4 * fe.TMAX
        g = jax.random.normal(jax.random.fold_in(kw, i // 25), (m, 3)) * q["gust"]; f = jax.random.uniform(k2, (fe.SUB, m, 3), minval=-.1, maxval=.1) + dirn * q["wind"] + g
        s1, ev = fe.advance(s, c.at[:, 3].set(jp.clip(c[:, 3], lo, hi)), f); L = ~done; p = s1["pos"]
        bad = bad | (L & (ev["illegal"] | (p[:, 2] > 1.55) | (jp.abs(p[:, 0]) > 2.5) | (jp.abs(p[:, 1]) > 1.5))); fin = fin | (L & ev["finished"]); done = done | ev["finished"] | ev["crash"]
        s1 = s1 | ppo.push_act(s, a); return (jax.tree.map(lambda x, y: jp.where(L.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s1, s), buf, done, fin, bad), None
    (_, _, _, fin, bad), _ = jax.lax.scan(body, (s, buf, jp.zeros(m, bool), jp.zeros(m, bool), jp.zeros(m, bool)), jp.arange(steps)); return fin.mean(), (fin & ~bad).mean()

base = dict(gain=1., delay=0., wind=0., gust=0., noise=0., off=0.); s0 = fe.sample_resets(jax.random.key(2025), n, 1.0)
def shifted(f):
    """Scale the hidden displacement of every object (1 = official +-0.15 m)."""
    return s0 | dict(gpos=s0["ngpos"] + f * (s0["gpos"] - s0["ngpos"]), opos=s0["nopos"] + f * (s0["opos"] - s0["nopos"]))
T = [("official conditions", {}, None)] + [(f"thrust x{g}", dict(gain=g), None) for g in (.8, .9, 1.1, 1.2)] + [(f"delay {d*20} ms", dict(delay=float(d)), None) for d in (1, 2, 3)]
T += [(f"steady wind {w*1000:.0f} mN", dict(wind=w), None) for w in (.03, .06, .1)] + [(f"gusts {w*1000:.0f} mN", dict(gust=w), None) for w in (.03, .06, .1)] + [(f"sensor noise x{w}", dict(noise=w), None) for w in (1., 3., 6.)]
T += [(f"tilt bias {w} rad", dict(off=w), None) for w in (.05, .1)] + [(f"hidden shifts x{f}", {}, f) for f in (1.5, 2.)]
R = {}
for f in files:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c); out = []
    for nm, q, sh in T: out.append(float(fly(d["P"], d["on"], s0 if sh is None else shifted(sh), jax.random.key(8), {k: jp.float32(v) for k, v in (base | q).items()}, c["tilt"], c["cscale"])[1]))
    R[f] = out
print(f"{'completion, all rules (n=' + str(n) + ')':34s}" + "".join(f"{f.split('/')[-1][:-4] if 'bank' in f else f.split('/')[1]:>10s}" for f in files))
for i, (nm, _, _) in enumerate(T): print(f"{nm:34s}" + "".join(f"{R[f][i]:10.1%}" for f in files))
