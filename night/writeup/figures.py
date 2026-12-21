"""Figures of controller.typ: python figures.py (run in night/ with PYTHONPATH=.)"""
import os; os.environ["JAX_PLATFORMS"] = "cpu"
import pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
import matplotlib; matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
OUT = Path(__file__).parent; INK, SEC, GRID, BLUE, GRAY = "#191919", "#666666", "#e4e4e4", "#257de0", "#a8a8a8"
plt.rcParams.update({"font.family": "Noto Sans", "font.size": 7.5, "svg.fonttype": "path", "text.color": INK, "axes.labelcolor": SEC, "xtick.color": SEC, "ytick.color": SEC, "axes.linewidth": .6})

# ---- flights: the first three tracks of a fixed seed, not selected
d = pickle.load(open("bank/v7_F1.pkl", "rb")); c = d["cfg"]; ppo.configure(c); n = 3; s = fe.sample_resets(jax.random.key(2026), n, 1.0); s0 = s
@jax.jit
def step(s, k):
    a = jp.clip(ppo.policy(d["P"], d["on"], ppo.observe(s)), -1.5, 1.5); F, _, _ = ppo.frame(s)
    s1, ev = fe.env_step(s, ppo.command(a, F, c["tilt"], c["cscale"]), k); return s1 | ppo.push_act(s, a), ev
done, P, V, T, res = np.zeros(n, bool), [np.asarray(s["pos"])], [np.zeros(n)], np.zeros(n, int), [""] * n
for t in range(600):
    s, ev = step(s, jax.random.fold_in(jax.random.key(1), t)); P.append(np.asarray(s["pos"])); V.append(np.linalg.norm(np.asarray(s["vel"]), axis=-1))
    for i in range(n):
        if not done[i] and (ev["finished"][i] or ev["crash"][i]): done[i], T[i], res[i] = True, t + 1, "finished" if ev["finished"][i] else "crashed"
    if done.all(): break
P, V = np.array(P), np.array(V); print("laps", T / 50, res, "top speed", [round(float(V[:T[i] + 1, i].max()), 2) for i in range(n)])
cm = LinearSegmentedColormap.from_list("b", ["#b9d6f7", "#257de0", "#0b2f5e"]); vm = 7.0
fig, ax = plt.subplots(1, 3, figsize=(6.9, 1.62), sharey=True); fig.subplots_adjust(left=.045, right=.925, top=.9, bottom=.1, wspace=.06)
for i, a in enumerate(ax):
    a.add_patch(plt.Rectangle((-2.5, -1.5), 5, 3, fill=False, ec=GRAY, lw=.7, ls=(0, (4, 3)))); p = P[:T[i] + 1, i, :2]
    lc = LineCollection(np.stack([p[:-1], p[1:]], 1), cmap=cm, norm=plt.Normalize(0, vm), lw=1.7, capstyle="round", zorder=3); lc.set_array(V[1:T[i] + 1, i]); a.add_collection(lc)
    g, R, o = np.asarray(s0["gpos"])[i], np.asarray(s0["gR"])[i], np.asarray(s0["opos"])[i]
    for j in range(4):
        y, x = R[j][:2, 1], R[j][:2, 0]
        for q in (-1, 1): a.plot(*zip(g[j, :2] + q * .2 * y, g[j, :2] + q * .36 * y), color=INK, lw=3, solid_capstyle="butt", zorder=4)
        # label: the spot around the gate that is farthest from path, poles, other gates and walls
        C = [g[j, :2] + r * np.array([np.cos(q), np.sin(q)]) for r in (.3, .42, .55, .7) for q in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
        bars = np.concatenate([g[m, :2] + np.linspace(-.36, .36, 9)[:, None] * R[m][:2, 1] for m in range(4)])
        score = lambda z: min(np.linalg.norm(p - z, axis=1).min(), np.linalg.norm(bars - z, axis=1).min(), np.linalg.norm(o[:, :2] - z, axis=1).min(), np.linalg.norm(p[0] - z), 2.5 - abs(z[0]), 1.5 - abs(z[1]), .24) - .12 * np.linalg.norm(z - g[j, :2])
        a.text(*max(C, key=score), str(j + 1), ha="center", va="center_baseline", fontsize=8, fontweight="bold", zorder=6)
    a.scatter(o[:, 0], o[:, 1], s=16, fc="white", ec="#c4471b", lw=1.3, zorder=5); a.scatter(*p[0], marker="s", s=18, color=INK, zorder=5); w = p[-1] - p[-4]; a.annotate("", p[-1] + .2 * w / np.linalg.norm(w), p[-1] - .02 * w, arrowprops=dict(arrowstyle="-|>,head_width=.22,head_length=.42", color="#0b2f5e", lw=1.7), zorder=7)
    a.set(xlim=(-2.65, 2.65), ylim=(-1.65, 1.65), aspect="equal", xticks=(-2, 0, 2), yticks=(-1, 0, 1)); a.tick_params(length=0, pad=2); a.set_title(f"Track {i + 1}: {res[i]} in {T[i] / 50:.2f} s", fontsize=7.5, loc="left", pad=3)
    for q in a.spines.values(): q.set_visible(False)
cb = fig.colorbar(lc, cax=fig.add_axes([.94, .14, .009, .7])); cb.outline.set_visible(False); cb.ax.tick_params(length=0, pad=2); cb.set_ticks([0, 2, 4, 6]); cb.set_label("speed (m/s)", labelpad=3)
fig.savefig(OUT / "flights.svg"); fig.savefig(OUT / "_flights.png", dpi=200)

# ---- robustness: numbers of stress.py (2,048 tracks per condition)
def read(f): return {l[:34].strip(): float(l[34:].strip().rstrip("%")) for l in open(f).read().splitlines()[1:] if l.strip()}
a4, a7 = read("logs/st4.txt"), read("logs/st7.txt")
rows = [("Normal conditions", "official conditions"), ("Motors 20 % weaker", "thrust x0.8"), ("Motors 20 % stronger", "thrust x1.2"), ("Command delay 40 ms", "delay 40 ms"), ("Command delay 60 ms", "delay 60 ms"), ("Steady wind 60 mN", "steady wind 60 mN"),
        ("Steady wind 100 mN *", "steady wind 100 mN"), ("Gusts 60 mN *", "gusts 60 mN"), ("Gusts 100 mN *", "gusts 100 mN"), ("Sensor noise 6x *", "sensor noise x6.0"), ("Objects displaced twice as far *", "hidden shifts x2.0")]
fig, a = plt.subplots(figsize=(6.9, 2.3)); fig.subplots_adjust(left=.26, right=.97, top=.9, bottom=.12)
for i, (nm, k) in enumerate(rows):
    y = -i; u, w = a4[k], a7[k]; a.plot([u, w], [y, y], color="#cfcfcf", lw=1.6, zorder=2); a.scatter(u, y, s=26, fc="white", ec="#7d7d7d", lw=1.3, zorder=3); a.scatter(w, y, s=30, color=BLUE, ec="white", lw=.8, zorder=4)
    if w - u > 4: a.text(u - 1.6, y, f"{u + 1e-6:.0f}", ha="right", va="center", color=SEC)
    a.text(101.6, y, f"{w:.1f}", ha="left", va="center", fontweight="bold" if w >= 95 else "normal")
a.set(xlim=(0, 106), ylim=(-len(rows) + .4, .6), yticks=[-i for i in range(len(rows))], yticklabels=[r[0] for r in rows], xticks=(0, 25, 50, 75, 100)); a.set_xticklabels(["0 %", "25", "50", "75", "100 %"]); a.tick_params(length=0); a.tick_params(axis="y", labelcolor=INK)
a.grid(axis="x", color=GRID, lw=.6); a.set_axisbelow(True); [q.set_visible(False) for q in a.spines.values()]
a.scatter([], [], s=26, fc="white", ec="#7d7d7d", lw=1.3, label="before robustness training"); a.scatter([], [], s=30, color=BLUE, label="final controller"); a.legend(loc="lower left", bbox_to_anchor=(-.01, .985), ncol=2, frameon=False, handletextpad=.3, columnspacing=1.6, borderaxespad=0)
fig.savefig(OUT / "robustness.svg"); fig.savefig(OUT / "_robustness.png", dpi=200)
if os.environ.get("CHECK"):
    i = int(np.argmax([V[:T[i] + 1, i].max() for i in range(n)])); j = int(V[:T[i] + 1, i].argmax())
    for t in range(max(j - 12, 0), min(j + 8, T[i] + 1), 2): print(t, P[t, i].round(2), "speed", V[t, i].round(2), "from positions", (np.linalg.norm(P[t, i] - P[t - 1, i]) * 50).round(2) if t else "")
