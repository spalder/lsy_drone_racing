"""Speed and room to stop at the finish: python finish.py a.pkl ... Braking bound: constant horizontal deceleration."""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
n = 4096; s0 = fe.sample_resets(jax.random.key(555), n, 1.0)
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c)
    @jax.jit
    def fly(s, key):
        def body(cy, i):
            s, done, fin, vt = cy; a = jp.clip(ppo.policy(d["P"], d["on"], ppo.observe(s)), -1.5, 1.5); s1, ev = fe.env_step(s, ppo.command(a, ppo.frame(s)[0], c["tilt"], c["cscale"]), jax.random.fold_in(key, i)); L = ~done; s1 = s1 | ppo.push_act(s, a)
            vt = jp.maximum(vt, jp.where(L, jp.linalg.norm(s1["vel"], axis=-1), 0)); fin = fin | (L & ev["finished"]); done = done | ev["finished"] | ev["crash"]
            return (jax.tree.map(lambda x, y: jp.where(L.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), s1, s), done, fin, vt), None
        return jax.lax.scan(body, (s, jp.zeros(n, bool), jp.zeros(n, bool), jp.zeros(n)), jp.arange(900))[0]
    s, _, fin, vt = fly(s0, jax.random.key(1)); fin = np.asarray(fin); p, v = np.asarray(s["pos"])[fin], np.asarray(s["vel"])[fin]; sp = np.linalg.norm(v[:, :2], axis=1); u = v[:, :2] / sp[:, None]
    room = np.min((np.array([2.5, 1.5]) * np.sign(u) - p[:, :2]) / np.where(np.abs(u) < 1e-6, 1e-6, u), axis=1); need = sp ** 2 / (2 * room)
    print(f"{f}: finished {fin.mean():.4f} | speed at finish median {np.median(sp):.1f}, 90% {np.quantile(sp,.9):.1f}, max {sp.max():.1f} m/s | top speed in flight median {np.median(np.asarray(vt)[fin]):.1f} | room ahead median {np.median(room):.2f} m | deceleration needed to stop inside the box: median {np.median(need)/9.81:.1f} g; more than 1 g: {np.mean(need>9.81):.0%}, more than 1.5 g: {np.mean(need>14.7):.0%}")
