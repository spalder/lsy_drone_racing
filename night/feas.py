"""How hard are the random level-3 tracks? Geometry of 50k tracks (CPU)."""
import os; os.environ["JAX_PLATFORMS"] = "cpu"
import jax, jax.numpy as jp, numpy as np, fastenv as fe
n = 20000; s = jax.jit(lambda k: fe.sample_resets(k, n, 1.0))(jax.random.key(5)); g = {k: np.asarray(v) for k, v in s.items()}
gp, gR, op = g["gpos"], g["gR"], g["opos"]
d = np.linalg.norm(gp[:, :, None, :2] - gp[:, None, :, :2], axis=-1) + 9 * np.eye(4); dm = d.min((1, 2))
print("closest gate pair [m] quantiles 0.1/1/5/25/50%:", np.quantile(dm, [.001, .01, .05, .25, .5]).round(2))
dp = np.linalg.norm(gp[:, :, None, :2] - op[:, None, :, :2], axis=-1).min((1, 2)); print("closest gate-pole [m]:", np.quantile(dp, [.001, .01, .05, .25, .5]).round(2))
ds = np.linalg.norm(gp[:, :, :2] - g["pos"][:, None, :2], axis=-1).min(1); print("start-gate [m]:", np.quantile(ds, [.001, .01, .05, .25, .5]).round(2))
# Corridor check: a straight tube through each gate, 0.25 m before to 0.25 m after, must be clear of poles and other gates
xs = np.linspace(-.25, .25, 11); bad = np.zeros((n, 4), bool); I = jp.tile(jp.eye(3), (n, 1, 1)); C = jax.jit(fe.clearances)
for k in range(4):
    hit = np.zeros(n, bool)
    best = np.full(n, False)
    for y in (-.08, 0, .08):
        h = np.zeros(n, bool)
        for x in xs:
            p = gp[:, k] + np.einsum("nij,j->ni", gR[:, k], np.array([x, y, 0.])); h |= np.asarray(C(jp.asarray(p), I, s["gpos"], s["gR"], s["opos"])[0])
        best |= ~h
    bad[:, k] = ~best
print("gate openings blocked within 0.25 m, per gate:", bad.mean(0).round(4), " tracks with any:", bad.any(1).mean().round(4))
# angle the path has to turn at each pass (from previous gate/start to this gate, relative to the gate axis)
P = np.concatenate([g["pos"][:, None], gp[:, np.array([0, 1, 2, 3, 1])]], 1); R = gR[:, np.array([0, 1, 2, 3, 1])][..., 0]
v = P[:, 1:, :2] - P[:, :-1, :2]; c = (v * R[..., :2]).sum(-1) / np.linalg.norm(v, axis=-1); ang = np.degrees(np.arccos(np.clip(c, -1, 1)))
for k in range(5): print(f"pass {k}: approach angle median {np.median(ang[:,k]):.0f}, 95% {np.quantile(ang[:,k],.95):.0f} deg; behind the gate (>90): {(ang[:,k]>90).mean():.3f}; leg length median {np.median(np.linalg.norm(v[:,k],axis=-1)):.2f} m")
