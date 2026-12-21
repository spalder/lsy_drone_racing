"""Choose a policy per track before take-off by simulating guesses of the true track. python select_test.py <guesses> a.pkl b.pkl ...
The chooser sees only the first observation: nominal poses, and true poses of objects already in sensor range."""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
G = int(sys.argv[1]); files = sys.argv[2:]; n = 1024; s = fe.sample_resets(jax.random.key(99), n, 1.0)
def guess(s, key):
    """Replace every unseen pose by a random draw around its nominal pose (+-0.15 m, yaw +-0.2)."""
    k = jax.random.split(key, 4); m = s["pos"].shape[0]; U = lambda i, sh, h: jax.random.uniform(k[i], sh, minval=-h, maxval=h)
    g = s["ngpos"] + U(0, (m, 4, 3), .15) * jp.array([1., 1., 1.]); o = s["nopos"] + U(1, (m, 4, 3), .15) * jp.array([1., 1., 0.])
    y = U(2, (m, 4), .2); Rz = fe.rpy2m(0 * y, 0 * y, y); gR = jp.einsum("nkij,nkjl->nkil", Rz, s["ngR"])
    return s | dict(gpos=jp.where(s["gv"][..., None], s["gpos"], g), gR=jp.where(s["gv"][..., None, None], s["gR"], gR), opos=jp.where(s["ov"][..., None], s["opos"], o), mass=jp.full(m, fe.MASS))
rep = jax.tree.map(lambda q: jp.repeat(q, G, 0), s); gs = guess(rep, jax.random.key(1)); S, T = [], []
for f in files:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c)
    run = lambda s0, k, m: {a: np.asarray(b) for a, b in ppo.evaluate(d["P"], d["on"], jax.random.key(k), m, 1500, c["tilt"], c["cscale"], s0=s0)[0].items()}
    box = lambda r: r["fin"] & ~r["ill"] & ~r["over"] & (r["ymax"] < 1.5) & (r["xmax"] < 2.5)
    a = run(gs, 3, n * G); b = run(s, 4, n); S.append(np.stack([a["fin"], box(a)]).reshape(2, n, G).mean(-1)); T.append(np.stack([b["fin"], box(b)])); print(f"{f}: finish {T[-1][0].mean():.4f} in box {T[-1][1].mean():.4f} | on guessed tracks {S[-1][0].mean():.4f}", flush=True)
S, T = np.array(S), np.array(T); r = np.arange(n)
for q, nm in enumerate(("finish", "in box")):
    pick = S[:, q].argmax(0); print(f"{nm}: chosen by simulation {T[pick, q, r].mean():.4f} | perfect choice {T[:, q].max(0).mean():.4f} | random choice {T[:, q].mean():.4f}")
