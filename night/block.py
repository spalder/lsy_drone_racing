"""Is the straight line of hard legs blocked? Uses hard.npz of hard.py (same key and n)."""
import os; os.environ["JAX_PLATFORMS"] = "cpu"
import jax, numpy as np, fastenv as fe
z = np.load("hard.npz"); n = len(z["hard"]); s = fe.sample_resets(jax.random.key(99), n, 1.0); seq = np.array(fe.SEQ); g, gx, o, gR = np.asarray(s["gpos"]), np.asarray(s["gR"])[..., 0], np.asarray(s["opos"]), np.asarray(s["gR"])
allm, hm = [], []
for k in range(1, 5):
    a = g[:, seq[k-1]] + gx[:, seq[k-1]] * .3; b = g[:, seq[k]] - gx[:, seq[k]] * .3; u = (b - a)[:, :2]; L = np.linalg.norm(u, axis=1)[:, None]; u = u / L
    obs = np.concatenate([g, o], 1)[:, :, :2] - a[:, None, :2]; al = (obs * u[:, None]).sum(-1); cr = np.abs(obs[..., 0] * u[:, None, 1] - obs[..., 1] * u[:, None, 0]); cr = np.where((al > 0) & (al < L), cr, 9)
    m = z["hard"] & (z["km"] == k); gmin, pmin = cr[:, :4].min(1), cr[:, 4:].min(1); allm.append(np.c_[gmin, pmin]); hm.append(np.c_[gmin, pmin][m])
    print(f"pass {k}: gate within 0.3 m of the line: hard {np.mean(gmin[m]<.3):.0%} all {np.mean(gmin<.3):.0%} | pole within 0.2 m: hard {np.mean(pmin[m]<.2):.0%} all {np.mean(pmin<.2):.0%}")
# where do hard tracks crash, relative to the object that is hit
h = np.where(z["hard"])[0]; p = z["P"][0][h]; dg = np.linalg.norm(g[h][:, :, :2] - p[:, None, :2], axis=-1); dp = np.linalg.norm(o[h][:, :, :2] - p[:, None, :2], axis=-1); isg = dg.min(1) < dp.min(1) + .15
j = dg.argmin(1); k = np.minimum(z["K"][0][h], 4); rel = np.einsum("nji,nj->ni", gR[h, j], p - g[h, j])
role = np.where(j == seq[k], "target", np.where((k > 0) & (j == seq[np.maximum(k-1, 0)]), "previous", "other")); print("hit a gate:", isg.mean().round(2), {r: int((role[isg] == r).sum()) for r in np.unique(role)})
for r in ("target", "previous", "other"): q = rel[isg & (role == r)]; print(f"  {r}: |sideways| median {np.median(np.abs(q[:,1])):.2f}, height offset percentiles {np.percentile(q[:,2],[10,50,90]).round(2)}")
sd = z["P"][:, h].std(0)[:, :2].max(1); print("spread of crash positions over 5 repeats, median [m]:", np.median(sd).round(3))
