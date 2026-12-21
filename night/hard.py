"""What do the always-failing tracks have in common? python hard.py runs/x/last.pkl [n]. Saves their indices' states to hard.npz."""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
d = pickle.load(open(sys.argv[1], "rb")); n = int(sys.argv[2]) if len(sys.argv) > 2 else 8192; c = d["cfg"]; ppo.configure(c)
s = fe.sample_resets(jax.random.key(99), n, 1.0); R = []
for i in range(5):
    r, _, _ = ppo.evaluate(d["P"], d["on"], jax.random.fold_in(jax.random.key(31337), i), n, 1500, c["tilt"], c["cscale"], s0=s); R.append({k: np.asarray(v) for k, v in r.items()})
F = np.array([~r["fin"] for r in R]); K = np.array([r["k"] for r in R]); P = np.array([r["pos"] for r in R]); hard = F.sum(0) >= 4; seq = np.array(fe.SEQ)
print(f"finish {1-F.mean():.4f}, always-failing tracks {hard.mean():.2%}")
g, gx, o = np.asarray(s["gpos"]), np.asarray(s["gR"])[..., 0], np.asarray(s["opos"]); start = np.asarray(s["pos"]); rows = np.arange(n)
def leg(k):
    """Geometry of the leg that ends in pass k, for every track."""
    a = start if k == 0 else g[:, seq[k-1]]; b = g[:, seq[k]]; ax = gx[:, seq[k]]; out = np.zeros_like(ax) if k == 0 else gx[:, seq[k-1]]
    u = (b - a)[:, :2]; L = np.linalg.norm(u, axis=1); u = u / L[:, None]; ang = lambda p, q: np.degrees(np.arccos(np.clip((p[:, :2] * q[:, :2]).sum(1) / (np.linalg.norm(p[:, :2], axis=1) * np.linalg.norm(q[:, :2], axis=1) + 1e-9), -1, 1)))
    def clear(pt, w):  # smallest distance of other objects to a point
        gd = np.linalg.norm(g[:, :, :2] - pt[:, None, :2], axis=-1) + 9 * (np.arange(4) == seq[k]) ; od = np.linalg.norm(o[:, :, :2] - pt[:, None, :2], axis=-1); return gd.min(1) if w == "g" else od.min(1)
    pre = b - ax * .35; post = b + ax * .35; wall = lambda p: np.minimum(2.5 - np.abs(p[:, 0]), 1.5 - np.abs(p[:, 1]))
    X = dict(length=L, approach_angle=ang(u, ax), exit_angle=ang(u, out) if k else np.zeros(n), dz=np.abs(b - a)[:, 2], height=b[:, 2], before_gate_to_gate=clear(pre, "g"), before_gate_to_pole=clear(pre, "o"), after_gate_to_gate=clear(post, "g"), after_gate_to_pole=clear(post, "o"), wall_before=wall(pre), wall_after=wall(post))
    if k < 4: X["next_turn"] = ang(g[:, seq[k+1]] - b, ax)
    return X
km = np.array([np.bincount(K[F[:, i], i], minlength=6).argmax() if F[:, i].any() else -1 for i in rows]); print("failing pass of hard tracks:", np.bincount(km[hard], minlength=5))
for k in range(1, 5):
    X = leg(k); m = hard & (km == k)
    if m.sum() < 5: continue
    print(f"pass {k}, {m.sum()} tracks   [hard median | all: 5% 50% 95%]   share of hard tracks beyond the 5%/95% tail")
    for q, v in X.items(): lo, me, hi = np.percentile(v, [5, 50, 95]); print(f"   {q:20s} {np.median(v[m]):7.2f} | {lo:7.2f} {me:7.2f} {hi:7.2f}   low {np.mean(v[m] < lo):4.0%} high {np.mean(v[m] > hi):4.0%}")
np.savez("hard.npz", hard=hard, km=km, P=P, K=K, F=F)
