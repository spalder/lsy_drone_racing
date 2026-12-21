"""What kills a policy: python autopsy.py runs/x/best.pkl [n]. Ground starts in fastenv."""
import sys, pickle, jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
d = pickle.load(open(sys.argv[1], "rb")); n = int(sys.argv[2]) if len(sys.argv) > 2 else 8192; c = d["cfg"]; DR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.; ppo.configure(c)
r, s, _ = ppo.evaluate(d["P"], d["on"], jax.random.key(4242), n, 1500, c["tilt"], c["cscale"], dr=DR)
r = {k: np.asarray(v) for k, v in r.items()}; s = {k: np.asarray(v) for k, v in s.items()}; e = ppo.summarize(r)
print({k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()})
f = r["crash"]; p = r["pos"]; seq = np.array(fe.SEQ); tg = seq[np.minimum(r["k"], 4)]; rows = np.arange(n)
l = np.einsum("ngji,ngj->ngi", s["gR"], p[:, None] - s["gpos"])
near = np.abs(l[..., 0]) < .25; g = np.argmin(np.where(near, np.maximum(np.abs(l[..., 1]), np.abs(l[..., 2]) * .7), 9) + np.abs(l[..., 0]), 1)
pole = f & (r["sep_p"] < 0.0); gate = f & ~pole & (r["sep_g"] < .02); other = f & ~pole & ~gate; lg = l[rows, g]
stand = gate & (lg[:, 2] < -.38); frame = gate & ~stand; tgt = g == tg; prev = (r["k"] > 0) & (g == seq[np.maximum(r["k"] - 1, 0)])
print(f"of {f.sum()} crashes ({f.mean():.1%}): pole {pole.sum()/max(f.sum(),1):.1%} | target frame {(frame&tgt).sum()/f.sum():.1%}, just-passed gate {(frame&prev&~tgt).sum()/f.sum():.1%}, other gate {(frame&~tgt&~prev).sum()/f.sum():.1%} | stand {stand.sum()/f.sum():.1%} | floor/out of bounds {other.sum()/f.sum():.1%}")
for k in range(5):
    m = f & (r["k"] == k); t = max(m.sum(), 1); reached = (r["k"] >= k).sum()
    print(f"  pass {k}: dies here {m.sum()/max(reached,1):6.2%} of arrivals | pole {(m&pole).sum()/t:.0%} target frame {(m&frame&tgt).sum()/t:.0%} passed gate {(m&frame&prev&~tgt).sum()/t:.0%} other gate {(m&frame&~tgt&~prev).sum()/t:.0%} stand {(m&stand).sum()/t:.0%} floor/oob {(m&other).sum()/t:.0%}")
