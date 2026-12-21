"""Do policies fail on the same tracks? python overlap.py a.pkl b.pkl ..."""
import sys, pickle, jax, numpy as np, fastenv as fe, ppo
n = 4096; s = fe.sample_resets(jax.random.key(99), n, 1.0); M = []
for f in sys.argv[1:]:
    d = pickle.load(open(f, "rb")); c = d["cfg"]; ppo.configure(c); r = [np.asarray(ppo.evaluate(d["P"], d["on"], jax.random.fold_in(jax.random.key(5), i), n, 1500, c["tilt"], c["cscale"], s0=s)[0]["fin"]) for i in range(3)]; M.append(np.mean(r, 0)); print(f, M[-1].mean().round(4), "always fails", (M[-1] == 0).mean().round(4), flush=True)
M = np.array(M); print("best policy per track:", M.max(0).mean().round(5), "| nobody ever finishes:", (M.max(0) == 0).mean().round(5))
for k in range(2, len(M) + 1): print(f"  first {k} policies, best per track: {M[:k].max(0).mean():.5f}")
