"""How much does the policy depend on measured body rates? One change to the ang_vel input at a time."""
import sys, pickle, jax, jax.numpy as jp, fastenv as fe, ppo
n = 4096; s0 = fe.sample_resets(jax.random.key(2026), n, 1.0)
modes = ["exact", "zero (not measured)", "20 ms late", "40 ms late", "noise 0.5 rad/s", "noise 1 rad/s", "sign flipped", "wrong frame (world)"]
def fly(P, on, c, mode):
    @jax.jit
    def go(s, key):
        def body(cy, i):
            s, w1, w2, done, fin, bad = cy; k1, k2 = jax.random.split(jax.random.fold_in(key, i)); w = s["w"]; R = fe.q2m(s["quat"]); e = jax.random.normal(k2, w.shape)
            wm = [w, 0 * w, w1, w2, w + .5 * e, w + e, -w, jp.einsum("nij,nj->ni", R, w)][mode]
            a = jp.clip(ppo.policy(P, on, ppo.observe(s | dict(w=wm))), -1.5, 1.5); s1, ev = fe.env_step(s, ppo.command(a, ppo.frame(s)[0], c["tilt"], c["cscale"]), k1); L = ~done; p = s1["pos"]
            bad = bad | (L & (ev["illegal"] | (p[:, 2] > 1.55) | (jp.abs(p[:, 0]) > 2.5) | (jp.abs(p[:, 1]) > 1.5))); fin = fin | (L & ev["finished"]); done = done | ev["finished"] | ev["crash"]
            s1 = s1 | ppo.push_act(s, a); return (jax.tree.map(lambda x, y: jp.where(L.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s1, s), w, w1, done, fin, bad), None
        z = jp.zeros(n, bool); return jax.lax.scan(body, (s, s["w"], s["w"], z, z, z), jp.arange(900))[0]
    r = go(s0, jax.random.key(3)); return float((r[4] & ~r[5]).mean())
fs = sys.argv[1:]; D = [pickle.load(open(f, "rb")) for f in fs]; res = []
for d in D: ppo.configure(d["cfg"]); res.append([fly(d["P"], d["on"], d["cfg"], m) for m in range(len(modes))])
print("body-rate input".ljust(24) + "".join(f.split("/")[-2 if "runs" in f else -1][:8].rjust(10) for f in fs))
for i, m in enumerate(modes): print(m.ljust(24) + "".join(f"{r[i]:10.2%}" for r in res))
