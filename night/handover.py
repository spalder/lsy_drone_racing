"""After the last gate deploy.py calls return_to_start: go_to(pos + 1 m along velocity, z = 1.75, 3 s). Is that path clear, and how far outside the box does it lead? python handover.py a.pkl ... (L2=1: level 2)"""
import os, sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
n = 4096; L2 = bool(os.environ.get("L2")); s0 = fe.sample_resets(jax.random.key(777), n, 1.0, mix=(float(L2), 0.)); T = 3.0
M = np.array([[t**k * 1.0 for k in range(8)] if d == 0 else [np.prod([k - j for j in range(d)]) * (t ** (k - d) if k >= d else 0.) for k in range(8)] for t in (0., T) for d in range(4)]); Mi = np.linalg.inv(M)
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c)
    @jax.jit
    def fly(s, key):
        def body(cy, i):
            s, done, fin = cy; a = jp.clip(ppo.policy(d["P"], d["on"], ppo.observe(s)), -1.5, 1.5); s1, ev = fe.env_step(s, ppo.command(a, ppo.frame(s)[0], c["tilt"], c["cscale"]), jax.random.fold_in(key, i)); L = ~done; s1 = s1 | ppo.push_act(s, a)
            fin = fin | (L & ev["finished"]); done = done | ev["finished"] | ev["crash"]; return (jax.tree.map(lambda x, y: jp.where(L.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s1, s), done, fin), None
        return jax.lax.scan(body, (s, jp.zeros(n, bool), jp.zeros(n, bool)), jp.arange(900))[0]
    s, _, fin = fly(s0, jax.random.key(1)); fin = np.asarray(fin); p, v = np.asarray(s["pos"], float)[fin], np.asarray(s["vel"], float)[fin]
    tgt = p + v / np.linalg.norm(v, axis=1, keepdims=True); tgt[:, 2] = 1.75; z = np.zeros_like(p)
    C = np.einsum("kb,bnd->knd", Mi, np.stack([p, v, z, z, tgt, z, z, z])); g = {k: jp.asarray(np.asarray(s[k])[fin]) for k in ("gpos", "gR", "opos")}; I = jp.tile(jp.eye(3), (len(p), 1, 1)); hg = np.zeros(len(p), bool); hp = hg.copy(); out = np.zeros(len(p))
    clr = jax.jit(lambda q: fe.clearances(q, I, g["gpos"], g["gR"], g["opos"])[1:])
    for t in np.linspace(0.04, T, 60):
        q = np.einsum("knd,k->nd", C, t ** np.arange(8.)); sg, dp = clr(jp.asarray(q, jp.float32)); hg |= np.asarray(sg).reshape(len(p), -1).min(1) < 0; hp |= (np.asarray(dp).reshape(len(p), -1).min(1) < 0) & (q[:, 2] < 1.6); out = np.maximum(out, np.maximum(np.abs(q[:, 0]) - 2.5, np.abs(q[:, 1]) - 1.5))
    print(f"{f} level {2 if L2 else 3}: finished {fin.mean():.4f}, speed {np.median(np.linalg.norm(v,axis=1)):.1f} m/s | planned path hits a gate {hg.mean():.1%}, a pole {hp.mean():.1%} | leaves the box {np.mean(out>0):.0%}, by median {np.median(out[out>0]):.2f} m, 95% {np.quantile(out[out>0],.95):.2f} m, max {out.max():.2f} m")
