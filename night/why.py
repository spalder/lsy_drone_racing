"""Why does a policy still crash? python why.py runs/x/last.pkl [n]
oracle: true poses visible from the start | repeats: same tracks, other disturbances -> are failures tied to tracks or to luck?"""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
d = pickle.load(open(sys.argv[1], "rb")); n = int(sys.argv[2]) if len(sys.argv) > 2 else 4096; c = d["cfg"]; ppo.configure(c)
key = jax.random.key(31337); s = fe.sample_resets(jax.random.key(99), n, 1.0)
def run(s0, i=0):
    r, _, _ = ppo.evaluate(d["P"], d["on"], jax.random.fold_in(key, i), n, 1500, c["tilt"], c["cscale"], s0=s0)
    r = {k: np.asarray(v) for k, v in r.items()}; return ppo.summarize(r), r
show = lambda t, e: print(f"{t:26s} fin {e['fin']:.4f} strict {e['strict']:.4f} box {e['box']:.4f} lap {e['lap']:.2f} fails {e['fail_pass']}", flush=True)
F = []
for i in range(8):
    e, r = run(s, i); F.append(r["fin"])
    if i == 0: show("normal", e)
one = jp.ones_like(s["gv"]), jp.ones_like(s["ov"])
show("oracle (all poses known)", run(s | dict(gv=one[0], ov=one[1]))[0])
show("nominal = true, unflagged", run(s | dict(ngpos=s["gpos"], ngR=s["gR"], nopos=s["opos"]))[0])
F = np.array(F); m = F.mean(0); print("finish rate over 8 repeats:", F.mean().round(4), "| tracks by number of failures 0..8:", np.bincount((8 - F.sum(0)).astype(int), minlength=9))
hard = m < .5; print(f"tracks failing more than half the time: {hard.mean():.2%}, they cause {(1-F)[:, hard].sum()/(1-F).sum():.0%} of all failures")
# geometry of hard tracks
def feats(s):
    g, o = np.asarray(s["gpos"]), np.asarray(s["opos"]); gg = np.linalg.norm(g[:, :, None, :2] - g[:, None, :, :2], axis=-1) + 9 * np.eye(4); go = np.linalg.norm(g[:, :, None, :2] - o[:, None, :, :2], axis=-1)
    return dict(closest_gates=gg.min((1, 2)), closest_gate_pole=go.min((1, 2)), shift=np.linalg.norm(np.asarray(s["gpos"] - s["ngpos"])[..., :2], axis=-1).max(1))
for k, v in feats(s).items(): print(f"  {k}: hard tracks median {np.median(v[hard]):.2f}, others {np.median(v[~hard]):.2f}")
