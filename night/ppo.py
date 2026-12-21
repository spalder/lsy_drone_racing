"""End-to-end JAX PPO for the level-3 racer. python ppo.py name=... key=value ...   (see Cfg)."""
from __future__ import annotations
import os; os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import dataclasses, json, pickle, sys, time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import jax, jax.numpy as jp, numpy as np
import fastenv as fe
from fastenv import NP, SEQ, q2m, mv, mtv, target

HERE = Path(__file__).parent
OPT = dict(feat=0, enc=0)  # observation/network variant of the current process, see configure()
def configure(c):
    g = (lambda k: c.get(k, 0)) if isinstance(c, dict) else (lambda k: getattr(c, k)); OPT.update(feat=g("feat"), enc=g("enc"))
BF16 = os.environ.get('BF16', '0') == '1'

@dataclass(frozen=True)
class Cfg:
    name: str = "test"; seed: int = 0; init: str = ""
    n: int = 16384; T: int = 32; steps: float = 1e12; minutes: float = 1e9
    hidden: tuple = (512, 512, 256); chidden: tuple = (512, 512, 256)
    lr: float = 5e-4; kl: float = 0.01; epochs: int = 4; mbs: int = 8; clip: float = 0.2; lr_max: float = 2e-3; lr_min: float = 1e-5
    gamma: float = 0.995; lam: float = 0.95; ent: float = 0.003; vf: float = 1.0; vclip: float = 1e9; rscale: float = 0.1; gn: float = 1.0; std0: float = 0.5; std_min: float = 0.05
    # reward
    prog: float = 3.0; gate: float = 5.0; fin: float = 10.0; crash: float = 10.0; illegal_crash: bool = True; ceiling: float = 1.55
    rate: float = 0.003; smooth: float = 0.02; near: float = 0.05; near_d: float = 0.08; tcost: float = 0.0; stall: int = 400
    vmax: float = 0.0; vcost: float = 0.0
    # resets
    p_ground: float = 0.4; p_after: float = 0.5; p_replay: float = 0.3; pool: int = 16384
    tilt: float = 0.9; cscale: float = 0.6
    mirror: bool = False; ema: float = 0.0; cheat_mass: bool = False; anneal_to: float = 1.0; anneal_from: float = 0.5; feat: int = 0; enc: int = 0; safe: bool = False; dr: float = 0.0
    p_l2: float = 0.0; p_tight: float = 0.0; fvel: float = 0.0; fv0: float = 1.0  # level-2 / tight layouts; cost per m/s above fv0 at the finish
    p_hard: float = 0.0; mine_every: int = 100; mine_n: int = 65536; hpool: int = 16384  # tracks the deterministic policy fails, mined from fresh ones
    eval_every: int = 100; eval_n: int = 4096

def parse(argv):
    kw = {}
    for a in argv:
        k, v = a.split("=", 1); f = {f.name: f for f in dataclasses.fields(Cfg)}[k]; d = f.default
        kw[k] = (v.lower() in ("1", "true")) if isinstance(d, bool) else tuple(int(x) for x in v.split(",")) if isinstance(d, tuple) else type(d)(float(v)) if isinstance(d, (int, float)) else v
    return Cfg(**kw)

# ---------------------------------------------------------------- observation / action
def frame(s):
    """Horizontal frame of the (observed) target gate: yaw rotation matrix (N,3,3), gate pose as observed."""
    gp, gR = target(s, true=False); h = gR[:, :2, 0]; h = h / (jp.linalg.norm(h, axis=-1, keepdims=True) + 1e-9)
    z = jp.zeros_like(h[:, 0])
    F = jp.stack([jp.stack([h[:, 0], -h[:, 1], z], -1), jp.stack([h[:, 1], h[:, 0], z], -1), jp.stack([z, z, z + 1], -1)], -2)
    return F, gp, gR

def observe(s):
    n = s["pos"].shape[0]; rows = jp.arange(n); p = s["pos"]; R = q2m(s["quat"]); F, gp, gR = frame(s)
    loc = lambda x: mtv(F, x)
    rel = loc(gp - p); tg = SEQ[jp.clip(s["k"], 0, NP - 1)]; f = lambda x: x.astype(jp.float32)
    o = [rel, jp.tanh(rel / .25), loc(s["vel"]), loc(R[:, :, 2]), loc(R[:, :, 0])[:, :2], loc(mv(R, s["w"])) * .2,
         loc(gR[:, :, 0])[:, 2:], gR[:, 2, 1:2], f(s["gv"][rows, tg])[:, None], p[:, 2:], s["act"], jax.nn.one_hot(s["k"], NP)]
    for j in (1, 2):
        has = (s["k"] + j < NP)[:, None]; q, qR = target(s, s["k"] + j, true=False); g = SEQ[jp.clip(s["k"] + j, 0, NP - 1)]
        o += [jp.where(has, jp.concatenate([loc(q - p), loc(qR[:, :, 0])[:, :2], f(s["gv"][rows, g])[:, None]], -1), 0.)]
    gpo = jp.where(s["gv"][..., None], s["gpos"], s["ngpos"]); ax = jp.where(s["gv"][..., None], s["gR"][..., 0], s["ngR"][..., 0])
    d = jp.linalg.norm(gpo - p[:, None], axis=-1) + 1e3 * jax.nn.one_hot(tg, 4); idx = jp.argsort(d, -1)[:, :3]; r = rows[:, None]
    gr = jp.einsum("nji,nkj->nki", F, gpo[r, idx] - p[:, None]); ga = jp.einsum("nji,nkj->nki", F, ax[r, idx])
    sg = jp.sign(ga[..., :1] + 1e-6)  # a frame is the same obstacle from both sides
    o += [jp.concatenate([gr, ga[..., :2] * sg, f(s["gv"][r, idx])[..., None]], -1).reshape(n, -1)]
    po = jp.where(s["ov"][..., None], s["opos"], s["nopos"]); o += [poles(s, po, s["ov"], F, p)]
    if OPT["feat"] > 1: o += [s["ah"][:, 1:].reshape(n, -1)]
    return jp.concatenate(o, -1)

def poles(s, po, flag, F, p):
    n = p.shape[0]; r = jp.arange(n)[:, None]; pr = po[..., :2] - p[:, None, :2]; d = jp.linalg.norm(pr, axis=-1); i = jp.argsort(d, -1)
    pl = jp.einsum("nji,nkj->nki", F[:, :2, :2], pr[r, i]); d = d[r, i][..., None]
    x = [pl, pl / (d + 1e-6) * jp.exp(-d / .4), flag[r, i].astype(jp.float32)[..., None]]
    if OPT["feat"]:  # miss distance / distance along the current velocity and along the line to the target gate
        v = mtv(F, s["vel"])[:, :2]; g = mtv(F, target(s, true=False)[0] - p)[:, :2]
        for u, eps in ((v, .3), (g, .1)):
            sp = jp.sqrt((u * u).sum(-1, keepdims=True) + eps ** 2); h = (u / sp)[:, None]; al = (pl * h).sum(-1, keepdims=True); cr = pl[..., 1:] * h[..., :1] - pl[..., :1] * h[..., 1:]
            x += [cr, jp.exp(-jp.abs(cr) / .15) * jp.sign(cr) * (al > 0) * jp.exp(-jp.maximum(al, 0) / 1.0), al]
    return jp.concatenate(x, -1).reshape(n, -1)

def mirror_signs():
    v, w, ax2 = [1, -1, 1], [-1, 1, -1], [1, -1]
    o = v + v + v + v + ax2 + w + [1] + [-1] + [1] + [1] + [1, -1, 1] + [1] * NP + (v + ax2 + [1]) * 2 + (v + ax2 + [1]) * 3 + ([1, -1, 1, -1, 1] + ([-1, -1, 1] * 2 if OPT['feat'] else [])) * 4 + ([1, -1, 1] * 3 if OPT['feat'] > 1 else [])
    return jp.array(o, jp.float32)

def critic_extra(s):
    n = s["pos"].shape[0]; p = s["pos"]; F, _, _ = frame(s); loc = lambda x: mtv(F, x); o = []
    for j in (0, 1):
        q, qR = target(s, s["k"] + j); o += [loc(q - p), loc(qR[:, :, 0])]
    d = s["gpos"] - p[:, None]; o += [jp.einsum("nji,nkj->nki", F, d).reshape(n, -1), jp.einsum("nji,nkj->nki", F, s["gR"][..., 0])[..., :2].reshape(n, -1)]
    o += [poles(s, s["opos"], s["ov"], F, p), (s["mass"][:, None] - fe.MASS) * 200, s["t"][:, None] / 1500., s["since"][:, None] / 400., s["rotor"] / fe.HOVER_RPM - 1, p[:, :2]]
    if "dr" in s: d = s["dr"]; o += [(d["gain"][:, None] - 1) * 5, d["dly"][:, None] / 3., d["off"] * 10, loc(d["wind"] + s["gust"]) * 10]
    return jp.concatenate(o, -1)

def command(a, F, tilt, cscale):
    """Action in the target-gate frame -> attitude command [roll, pitch, yaw=0, thrust N]."""
    xy = a[:, :2]; m = jp.linalg.norm(xy, axis=-1, keepdims=True); th = jp.minimum(m, 1.) * tilt
    b = jp.concatenate([xy / (m + 1e-6) * jp.sin(th), jp.cos(th)], -1); b = mv(F, b)
    roll = -jp.arcsin(jp.clip(b[:, 1], -1, 1)); pitch = jp.arctan2(b[:, 0], b[:, 2])
    return jp.stack([roll, pitch, 0 * roll, fe.MASS * 9.81 * (1 + cscale * a[:, 2])], -1)

def dr_init(key, n, lv):
    """Hidden per-episode imperfections; level 1: thrust +-20 %, delay 0..60 ms, tilt bias 0.04 rad, wind up to 60 mN."""
    k = jax.random.split(key, 7); th = jax.random.uniform(k[3], (n,), maxval=2 * jp.pi); w = .06 * lv * jax.random.uniform(k[4], (n,)); u = jax.random.uniform(k[6], (n,))  # u: severity of this episode
    return dict(gain=1 + u * lv * jax.random.uniform(k[0], (n,), minval=-.2, maxval=.2), dly=jax.random.randint(k[1], (n,), 0, 4 if lv >= .99 else 2), off=u[:, None] * lv * .04 * jax.random.normal(k[2], (n, 2)),
                wind=jp.stack([w * jp.cos(th), w * jp.sin(th), .2 * w * jax.random.normal(k[5], (n,))], -1))

def noisy(s, key, lv):
    """State as a real estimator would report it."""
    k = jax.random.split(key, 4); N = lambda i, x, sd: x + lv * sd * jax.random.normal(k[i], x.shape); q = N(2, s["quat"], .006)
    return s | dict(pos=N(0, s["pos"], .005), vel=N(1, s["vel"], .05), quat=q / jp.linalg.norm(q, axis=-1, keepdims=True), w=N(3, s["w"], .15))

def step_dr(s, cmd, key, lv):
    """env_step with the imperfections of s["dr"]: delayed, biased command, wind and gusts (slowly varying, 25 mN at level 1)."""
    k1, k2 = jax.random.split(key); d = s["dr"]; buf = jp.concatenate([cmd[:, None], s["cbuf"][:, :-1]], 1); c = buf[jp.arange(cmd.shape[0]), d["dly"]]
    c = c * jp.stack([jp.ones_like(d["gain"])] * 3 + [d["gain"]], -1) + jp.concatenate([d["off"], jp.zeros_like(d["off"])], -1)
    g = .96 * s["gust"] + .28 * lv * .025 * jax.random.normal(k2, s["gust"].shape); s1, ev = fe.env_step(s, c, k1, d["wind"] + g); return s1 | dict(cbuf=buf, gust=g), ev

def with_dr(s, key, lv):
    n = s["pos"].shape[0]; return s if not lv else s | dict(dr=dr_init(key, n, lv), cbuf=jp.tile(HOV * jp.array([1., 1., 1., 0.2]), (n, 4, 1)), gust=jp.zeros((n, 3)))

def push_act(s, a): return dict(act=a, ah=jp.concatenate([a[:, None], s["ah"][:, :-1]], 1))
def n_obs(): return 79 + 24 * (OPT["feat"] > 0) + 9 * (OPT["feat"] > 1)

HOV = jp.array([0., 0., 0., fe.MASS * 9.81])
# ---------------------------------------------------------------- reward
def dist_to_go(p, gp, gR):
    """Path length to the gate center; behind the gate it goes around the nearer side of the frame."""
    l = mtv(gR, p - gp); a = jp.abs(l[:, 1])
    around = jp.hypot(l[:, 0], a - .5) + .5
    h = jp.where(l[:, 0] > 0, around, jp.hypot(l[:, 0], a))
    return jp.hypot(h, l[:, 2])

def step_reward(c, s0, s1, ev, a):
    gp, gR = target(s0); prog = dist_to_go(s0["pos"], gp, gR) - dist_to_go(s1["pos"], gp, gR)
    ceil = (s1["pos"][:, 2] > c.ceiling) if c.ceiling > 0 else jp.zeros_like(ev["crash"])
    ill = ev["illegal"] & c.illegal_crash
    stall = s1["since"] >= c.stall
    if c.safe: ceil = ceil | (jp.abs(s1["pos"][:, 0]) > 2.5) | (jp.abs(s1["pos"][:, 1]) > 1.5)  # the lab's safety box
    fail = ev["crash"] | ceil | ill | stall | ev["timeout"]
    near = jp.exp(-jp.maximum(ev["sep_g"], 0) / c.near_d) + jp.exp(-jp.maximum(ev["sep_p"], 0) / c.near_d)
    sp = jp.linalg.norm(s1["vel"], axis=-1)
    r = c.prog * jp.where(ev["passed"], dist_to_go(s0["pos"], gp, gR), prog) + c.gate * ev["passed"] + c.fin * ev["finished"] - c.fvel * ev["finished"] * jp.maximum(sp - c.fv0, 0.)
    r = r - c.rate * jp.linalg.norm(s1["w"], axis=-1) - c.smooth * ((a - s0["act"]) ** 2).sum(-1) - c.near * near - c.tcost
    r = r - c.vcost * jp.maximum(sp - c.vmax, 0.) ** 2
    r = jp.where(fail & ~ev["finished"], -c.crash, r)
    return r, fail & ~ev["finished"], dict(ceil=ceil, ill=ill, stall=stall)

# ---------------------------------------------------------------- networks
def mlp_init(key, sizes, last):
    P = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key); P.append((jax.nn.initializers.orthogonal(last if i == len(sizes) - 2 else 1.4)(k, (a, b)), jp.zeros(b)))
    return P

def mlp(P, x):
    if BF16: x = x.astype(jp.bfloat16); P = [(W.astype(jp.bfloat16), b.astype(jp.bfloat16)) for W, b in P[:-1]] + [P[-1]]
    for W, b in P[:-1]: x = jax.nn.elu(x @ W + b)
    return x.astype(jp.float32) @ P[-1][0] + P[-1][1]

def norm(st, x): return jp.clip((x - st[0]) / jp.sqrt(st[1] + 1e-5), -8, 8)
def rms_update(st, x):
    m, v, n = st; bm, bv, bn = x.mean(0), x.var(0), x.shape[0]; n1 = jp.minimum(n, 2e8); t = n1 + bn; d = bm - m
    return (m + d * bn / t, (v * n1 + bv * bn + d * d * n1 * bn / t) / t, t)

NCORE = 79 - 20
def policy(P, st, o):
    if not OPT["enc"]: return mlp(P["pi"], norm(st, o))
    w = 5 + 6 * (OPT["feat"] > 0); x = norm(st, o); core, pl = x[:, :NCORE], x[:, NCORE:NCORE + 4 * w].reshape(-1, 4, w)
    ctx = jp.concatenate([x[:, :3], x[:, 6:9], x[:, 9:11]], -1)[:, None]; tok = jp.concatenate([pl, jp.broadcast_to(ctx, (x.shape[0], 4, 8))], -1)
    E = P["pi"][:2]; tok = tok.astype(jp.bfloat16) if BF16 else tok; e = tok
    for W, b in E: e = jax.nn.elu(e @ W.astype(e.dtype) + b.astype(e.dtype))
    e = jp.concatenate([e.sum(1), e.max(1)], -1).astype(jp.float32); return mlp(P["pi"][2:], jp.concatenate([x, e], -1))
def logp(mu, ls, a): return (-.5 * ((a - mu) / jp.exp(ls)) ** 2 - ls - .9189385).sum(-1)

# ---------------------------------------------------------------- training
def build(c: Cfg):
    act_lim = lambda a: jp.clip(a, -1.5, 1.5)
    def env_tr(s, a, key):
        F, _, _ = frame(s); cmd = command(a, F, c.tilt, c.cscale)
        s1, ev = step_dr(s, cmd, key, c.dr) if c.dr else fe.env_step(s, cmd, key); return s1 | push_act(s, a), ev
    add_dr = lambda s, k: with_dr(s, k, c.dr)
    obs_tr = (lambda s: jp.concatenate([observe(s), (s["mass"][:, None] - fe.MASS) * 200], -1)) if c.cheat_mass else observe
    def rollout(ts, key):
        kpool, kro = jax.random.split(key); pool = add_dr(fe.sample_resets(kpool, c.pool, c.p_ground, c.p_after, (c.p_l2, c.p_tight)), jax.random.fold_in(kpool, 5)); P = ts["P"]
        def body(carry, k):
            s, init, rep, ptr, nrep = carry; ka, ke, kr = jax.random.split(k, 3)
            o = obs_tr(noisy(s, jax.random.fold_in(ka, 3), c.dr) if c.dr else s); x = jp.concatenate([o, critic_extra(s)], -1); mu = policy(P, ts["on"], o); ls = P["ls"]
            raw = mu + jp.exp(ls) * jax.random.normal(ka, mu.shape); a = act_lim(raw); lp = logp(mu, ls, raw); v = mlp(P["v"], norm(ts["cn"], x))[:, 0]
            s1, ev = env_tr(s, a, ke); bad = ~(jp.isfinite(s1["pos"]).all(-1) & jp.isfinite(s1["vel"]).all(-1) & jp.isfinite(s1["w"]).all(-1) & jp.isfinite(s1["quat"]).all(-1) & jp.isfinite(s1["rotor"]).all(-1) & (jp.abs(s1["w"]) < 200).all(-1))
            r, fail, why = step_reward(c, s, s1, ev, a); r = jp.where(bad, -c.crash, r) * c.rscale; fail = fail | bad; done = fail | ev["finished"]
            s1 = jax.tree.map(lambda q: jp.nan_to_num(q) if q.dtype == jp.float32 else q, s1)
            # failed episodes' initial conditions go to the replay ring; resets draw from pool or ring
            k1, k2, k3 = jax.random.split(kr, 3); j = jax.random.randint(k1, (c.n,), 0, c.pool); fresh = jax.tree.map(lambda q: q[j], pool)
            j2 = jax.random.randint(k2, (c.n,), 0, c.pool); old = jax.tree.map(lambda q: q[j2], rep)
            use = (jax.random.uniform(k3, (c.n,)) < c.p_replay) & (nrep >= c.pool)
            k4, k5 = jax.random.split(k3); uh = (jax.random.uniform(k4, (c.n,)) < c.p_hard) & (ts["nh"] > 0); j3 = jax.random.randint(k5, (c.n,), 0, jp.maximum(ts["nh"], 1))
            sel = lambda m, q, w: jp.where(m.reshape((-1,) + (1,) * (q.ndim - 1)), q, w)
            new = jax.tree.map(lambda q, w: sel(use, q, w), old, fresh) | dict(rp=use)
            if c.p_hard: new = jax.tree.map(lambda q, w: sel(uh, q[j3], w), ts["hard"], {k: new[k] for k in ts["hard"]}) | dict(rp=use | uh)
            push = fail & ~init["rp"]; slot = (ptr + jp.cumsum(push) - 1) % c.pool; slot = jp.where(push, slot, c.pool)
            rep = jax.tree.map(lambda q, w: q.at[slot].set(w, mode="drop"), rep, {k: init[k] for k in rep})
            m = dict(ground=~init["air"] & ~init["rp"], done=done, fin=ev["finished"], crash=ev["crash"], ceil=why["ceil"], ill=why["ill"], stall=why["stall"], bad=bad,
                     rp=init["rp"], k=s1["k"], t=s1["t"], sp=jp.linalg.norm(s1["vel"], axis=-1))
            s = jax.tree.map(lambda q, w: sel(done, q, w), {k: new[k] for k in s1}, s1); init = jax.tree.map(lambda q, w: sel(done, q, w), new, init)
            return (s, init, rep, (ptr + push.sum()) % c.pool, nrep + push.sum()), dict(o=o, x=x, a=raw, lp=lp, v=v, r=r, d=done, mu=mu, m=m)
        carry, tr = jax.lax.scan(body, (ts["s"], ts["init"], ts["rep"], ts["ptr"], ts["nrep"]), jax.random.split(kro, c.T))
        s = carry[0]; vl = mlp(P["v"], norm(ts["cn"], jp.concatenate([obs_tr(s), critic_extra(s)], -1)))[:, 0]
        return dict(zip(("s", "init", "rep", "ptr", "nrep"), carry)), tr, vl
    sgn = mirror_signs()
    def loss(P, on, cn, b):
        if c.mirror:
            fl = (b["flip"][:, None] > 0); b = b | dict(o=jp.where(fl, b["o"] * jp.concatenate([sgn, jp.ones(b["o"].shape[-1] - len(sgn))]), b["o"]), a=jp.where(fl, b["a"] * jp.array([1., -1., 1.]), b["a"]), mu=jp.where(fl, b["mu"] * jp.array([1., -1., 1.]), b["mu"]))
        mu = policy(P, on, b["o"]); ls = P["ls"]; lp = logp(mu, ls, b["a"]); rat = jp.exp(lp - b["lp"]); A = b["adv"]
        pg = jp.maximum(-A * rat, -A * jp.clip(rat, 1 - c.clip, 1 + c.clip)).mean(); v = mlp(P["v"], norm(cn, b["x"]))[:, 0]
        vc = b["v"] + jp.clip(v - b["v"], -c.vclip, c.vclip); vl = .5 * jp.maximum((v - b["ret"]) ** 2, (vc - b["ret"]) ** 2).mean()
        bound = (jp.maximum(jp.abs(mu) - 1.2, 0) ** 2).sum(-1).mean()
        kl = (ls - b["ls0"] + (jp.exp(2 * b["ls0"]) + (b["mu"] - mu) ** 2) / (2 * jp.exp(2 * ls)) - .5).sum(-1).mean()
        return pg + c.vf * vl - c.ent * b["an"] * ls.sum() + .05 * bound, (pg, vl, kl)
    def adam(P, g, opt, lr):
        m, v, t = opt; t = t + 1
        def cl(q): gn = jp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(q))); return jax.tree.map(lambda x: x * jp.minimum(1., c.gn / (gn + 1e-8)), q)
        g = cl(dict(pi=g["pi"], ls=g["ls"])) | dict(v=cl(g["v"]))
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g); v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
        P = jax.tree.map(lambda p, a, b: p - lr * (a / (1 - .9 ** t)) / (jp.sqrt(b / (1 - .999 ** t)) + 1e-8), P, m, v); return P, (m, v, t)
    def iteration(ts, key):
        k1, k2 = jax.random.split(key); st, tr, vl = rollout(ts, k1)
        def gae(cy, x):
            adv, vn = cy; r, d, v = x; nd = 1. - d; de = r + c.gamma * nd * vn - v; adv = de + c.gamma * c.lam * nd * adv; return (adv, v), adv
        _, adv = jax.lax.scan(gae, (jp.zeros(c.n), vl), (tr["r"], tr["d"].astype(jp.float32), tr["v"]), reverse=True)
        ret = adv + tr["v"]; A = (adv - adv.mean()) / (adv.std() + 1e-8)
        D = dict(o=tr["o"], x=tr["x"], a=tr["a"], lp=tr["lp"], v=tr["v"], mu=tr["mu"], adv=A, ret=ret)
        ls0 = ts["P"]["ls"]; an = c.anneal_to ** jp.clip((ts["frac"] - c.anneal_from) / (1 - c.anneal_from), 0, 1)
        if c.mirror: D["flip"] = jax.random.bernoulli(jax.random.fold_in(k2, 1), .5, tr["r"].shape).astype(jp.float32)
        def mb(cy, idx):
            P, opt, lr = cy; b = jax.tree.map(lambda q: q[:, idx].reshape((-1,) + q.shape[2:]), D) | dict(ls0=ls0, an=an)
            (_, aux), g = jax.value_and_grad(loss, has_aux=True)(P, ts["on"], ts["cn"], b); fin = jp.isfinite(sum(jp.abs(x).sum() for x in jax.tree.leaves(g)))
            Pn, on2 = adam(P, g, opt, lr); P, opt = jax.tree.map(lambda a, b: jp.where(fin, a, b), (Pn, on2), (P, opt)); P["ls"] = jp.clip(P["ls"], jp.log(c.std_min), 0.)
            return (P, opt, lr), jp.stack(aux + (1. - fin,))
        idx = jp.concatenate([jax.random.permutation(k, c.n).reshape(c.mbs, -1) for k in jax.random.split(k2, c.epochs)])
        (P, opt, lr), aux = jax.lax.scan(mb, (ts["P"], ts["opt"], ts["lr"]), idx)
        kl = jp.nan_to_num(aux[-c.mbs:, 2].mean(), nan=1.); tk = c.kl * an; lr = jp.clip(jp.where(kl > 1.5 * tk, lr / 1.3, jp.where(kl < tk / 1.5, lr * 1.15, lr)), c.lr_min * an, c.lr_max * an)
        on = rms_update(ts["on"], tr["o"].reshape(-1, tr["o"].shape[-1])); cn = rms_update(ts["cn"], tr["x"].reshape(-1, tr["x"].shape[-1]))
        m = tr["m"]; dn = m["done"]; g = dn & m["ground"]; cnt = lambda q: q.sum().astype(jp.float32); D1 = jp.maximum(cnt(dn), 1.)
        met = dict(eps=cnt(dn), g_eps=cnt(g), g_fin=cnt(g & m["fin"]) / jp.maximum(cnt(g), 1), fin=cnt(m["fin"]) / D1, crash=cnt(dn & m["crash"]) / D1, ceil=cnt(dn & m["ceil"]) / D1,
                   ill=cnt(dn & m["ill"]) / D1, stall=cnt(dn & m["stall"]) / D1, rp_fin=cnt(m["rp"] & m["fin"]) / jp.maximum(cnt(m["rp"] & dn), 1), speed=m["sp"].mean(),
                   lap=(m["t"] * (g & m["fin"])).sum() / 50 / jp.maximum(cnt(g & m["fin"]), 1), r=tr["r"].mean(), kl=aux[:, 2].mean(), vl=aux[:, 1].mean(), lr=lr,
                   ev=1 - (ret - tr["v"]).var() / (ret.var() + 1e-8), std=jp.exp(P["ls"]).mean(), bad=cnt(m["bad"]), gskip=aux[:, 3].sum())
        e = ts["ema"]; e = jax.tree.map(lambda a, b: c.ema * a + (1 - c.ema) * b, e, P["pi"]) if c.ema > 0 else P["pi"]
        return ts | st | dict(P=P, opt=opt, lr=lr, on=on, cn=cn, ema=e), met
    return jax.jit(iteration, donate_argnums=0)

# ---------------------------------------------------------------- evaluation: deterministic policy, ground starts, held-out tracks
@partial(jax.jit, static_argnames=("n", "steps", "tilt", "cscale", "fixed", "dr"))
def evaluate(P, on, key, n, steps=1500, tilt=.9, cscale=.6, fixed=True, s0=None, dr=0.):
    observe_ = observe if len(on[0]) == n_obs() else (lambda s: jp.concatenate([observe(s), (s["mass"][:, None] - fe.MASS) * 200], -1))
    k0, k1 = jax.random.split(key); s = fe.sample_resets(k0, n, 1.0) if s0 is None else s0; s = s if "dr" in s else with_dr(s, jax.random.fold_in(k0, 9), dr)
    res = dict(done=jp.zeros(n, bool), fin=jp.zeros(n, bool), crash=jp.zeros(n, bool), ill=jp.zeros(n, bool), over=jp.zeros(n, bool), t=jp.zeros(n, jp.int32), k=jp.zeros(n, jp.int32),
               pos=jp.zeros((n, 3)), zmax=jp.zeros(n), ymax=jp.zeros(n), xmax=jp.zeros(n), vf=jp.zeros(n), vmax=jp.zeros(n), sep_g=jp.zeros(n), sep_p=jp.zeros(n))
    def cond(c): return (c[2] < steps) & ~c[1]["done"].all()
    def body(c):
        s, r, i, k = c; k, ke = jax.random.split(k); a = jp.clip(policy(P, on, observe_(noisy(s, jax.random.fold_in(ke, 3), dr) if dr else s)), -1.5, 1.5); F, _, _ = frame(s); cmd = command(a, F, tilt, cscale)
        s1, ev = step_dr(s, cmd, ke, dr) if dr else fe.env_step(s, cmd, ke); s1 = s1 | push_act(s, a); L = ~r["done"]; end = ev["crash"] | ev["finished"]
        w = lambda new, old: jp.where(L, new, old)
        r = dict(done=r["done"] | end, fin=w(ev["finished"], r["fin"]), crash=w(ev["crash"], r["crash"]), ill=r["ill"] | (L & ev["illegal"]), over=r["over"] | (L & (s1["pos"][:, 2] > 1.55)),
                 t=w(s1["t"], r["t"]), k=w(s1["k"], r["k"]), pos=jp.where(L[:, None], s1["pos"], r["pos"]), zmax=w(jp.maximum(r["zmax"], s1["pos"][:, 2]), r["zmax"]),
                 ymax=w(jp.maximum(r["ymax"], jp.abs(s1["pos"][:, 1])), r["ymax"]), xmax=w(jp.maximum(r["xmax"], jp.abs(s1["pos"][:, 0])), r["xmax"]), vf=w(jp.where(ev["finished"], jp.linalg.norm(s1["vel"], axis=-1), 0.), r["vf"]), vmax=w(jp.maximum(r["vmax"], jp.linalg.norm(s1["vel"], axis=-1)), r["vmax"]), sep_g=w(ev["sep_g"], r["sep_g"]), sep_p=w(ev["sep_p"], r["sep_p"]))
        return s1, r, i + 1, k
    s1, r, _, _ = jax.lax.while_loop(cond, body, (s, res, 0, k1)); return r, s, s1

def summarize(r):
    r = {k: np.asarray(v) for k, v in r.items()}; f = r["fin"]; strict = f & ~r["ill"] & ~r["over"]
    t = r["t"][f] / 50 if f.any() else np.array([np.nan]); fp = np.bincount(r["k"][~f], minlength=6)[:5]
    box = strict & (r["ymax"] < 1.5) & (r["xmax"] < 2.5)
    vf = r["vf"][f] if f.any() else np.zeros(1)
    return dict(vf=float(np.median(vf)), vf90=float(np.quantile(vf, .9)), fin=float(f.mean()), strict=float(strict.mean()), box=float(box.mean()), crash=float(r["crash"].mean()), timeout=float((~r["done"]).mean()), ill=float((r["ill"]).mean()),
                lap=float(np.median(t)), lap90=float(np.quantile(t, .9)), best=float(t.min()), fail_pass=fp.tolist())

def beat():
    """Wait while the watchdog is frozen or silent: no training without thermal supervision."""
    while True:
        try:
            t, fr, *_ = (HERE / "logs/heartbeat").read_text().split()
            if time.time() - float(t) < 10 and fr == "0": return
        except (OSError, ValueError): pass
        time.sleep(1)

def save(path, ts, c, extra):
    d = jax.tree.map(np.asarray, {k: ts[k] for k in ("P", "on", "cn", "opt", "lr")} | dict(raw=ts["P"]["pi"])); d["P"]["pi"] = jax.tree.map(np.asarray, ts["ema"]); tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f: pickle.dump(d | dict(cfg=dataclasses.asdict(c), extra=extra), f)
    os.replace(tmp, path)

def init_state(c, key):
    ks = jax.random.split(key, 4); s = fe.sample_resets(ks[0], c.n, c.p_ground, c.p_after); s = with_dr(s, ks[3], c.dr)
    no = observe(s).shape[-1] + c.cheat_mass; nx = no + critic_extra(s).shape[-1]
    w = 5 + 6 * (c.feat > 0); pi = mlp_init(ks[1], (no + 128 * (c.enc > 0), *c.hidden, 3), .01)
    if c.enc: pi = mlp_init(jax.random.fold_in(ks[1], 7), (w + 8, 64, 64), 1.4) + pi
    hard = with_dr(fe.sample_resets(ks[3], c.hpool if c.p_hard else 1, 1.0), ks[2], c.dr)
    P = dict(pi=pi, v=mlp_init(ks[2], (nx, *c.chidden, 1), 1.), ls=jp.full(3, jp.log(c.std0)))
    z = jax.tree.map(jp.zeros_like, P); on, cn = ((jp.zeros(d), jp.ones(d), jp.float32(1e-4)) for d in (no, nx)); opt, lr = (z, jax.tree.map(jp.zeros_like, P), jp.float32(0)), jp.float32(c.lr)
    def grow(L, st, at, add, end):
        """Network surgery: `add` new inputs at index `at` and `end` at the end, all with zero weight."""
        W, b = L[0]; h = W.shape[1]; m, v, k = st; J = lambda x, f: jp.concatenate([x[:at], jp.full((add,) + x.shape[1:], f, x.dtype), x[at:], jp.full((end,) + x.shape[1:], f, x.dtype)])
        return [(J(W, 0.), b)] + list(L[1:]), (J(m, 0.), J(v, 1.), k)
    if c.init:
        d = pickle.load(open(HERE / "runs" / c.init, "rb")); P, on, cn = (jax.tree.map(jp.asarray, d[k]) for k in ("P", "on", "cn"))
        o0, x0 = len(on[0]), len(cn[0])
        if (o0, x0) != (no, nx):
            print(f"surgery: actor {o0}->{no}, critic {x0}->{nx}", flush=True); P["pi"], on2 = grow(P["pi"], on, o0, no - o0, 0); P["v"], cn = grow(P["v"], cn, o0, no - o0, (nx - no) - (x0 - o0)); on = on2; z = jax.tree.map(jp.zeros_like, P); opt = (z, jax.tree.map(jp.zeros_like, P), jp.float32(0))
    cp = lambda q: jax.tree.map(lambda x: x + 0 if x.dtype != bool else x | False, q)
    rep = with_dr(fe.sample_resets(ks[3], c.pool, 1.0), ks[2], c.dr)
    ts = dict(s=s, init=cp(s) | dict(rp=jp.zeros(c.n, bool)), rep=rep, ptr=jp.int32(0), nrep=jp.int32(0), P=P, on=on, cn=cn, opt=opt, lr=lr, ema=P["pi"], frac=jp.float32(0.), hard=hard, nh=jp.int32(0), hptr=jp.int32(0))
    return jax.tree.map(lambda x: jp.array(np.array(x)), ts)  # Distinct buffers (they are donated)

@partial(jax.jit, static_argnames=("size",))
def put_hard(hard, ptr, nh, s, fail, size):
    slot = jp.where(fail, (ptr + jp.cumsum(fail) - 1) % size, size); hard = jax.tree.map(lambda q, w: q.at[slot].set(w, mode="drop"), hard, {k: s[k] for k in hard})
    return hard, (ptr + fail.sum()) % size, jp.minimum(nh + fail.sum(), size)

def mine(c, ts, key):
    """Fly fresh tracks with the deterministic policy and keep those it fails."""
    k1, k2, k3 = jax.random.split(key, 3); s = with_dr(fe.sample_resets(k1, c.mine_n, 1.0, mix=(c.p_l2, c.p_tight)), k3, c.dr)
    r, _, _ = evaluate(ts["P"], ts["on"], k2, c.mine_n, 700, c.tilt, c.cscale, s0=s, dr=c.dr)
    ok = r["fin"] & ~r["ill"] & ~r["over"]; ok = ok & (r["ymax"] < 1.5) & (r["xmax"] < 2.5) if c.safe else ok
    ts["hard"], ts["hptr"], ts["nh"] = put_hard(ts["hard"], ts["hptr"], ts["nh"], s, ~ok, c.hpool); return float(1 - ok.mean())

def main():
    c = parse(sys.argv[1:]); configure(c); d = HERE / "runs" / c.name; d.mkdir(parents=True, exist_ok=True); (d / "cfg.json").write_text(json.dumps(dataclasses.asdict(c), indent=1))
    key = jax.random.key(c.seed + 1000, impl="rbg"); key, k = jax.random.split(key); ts = init_state(c, jax.random.key(c.seed)); it_fn = build(c)
    print(c, "obs", ts["on"][0].shape, "critic", ts["cn"][0].shape, flush=True)
    log = open(d / "log.jsonl", "a"); t0 = time.time(); B = c.n * c.T; n_it = int(c.steps // B); ek = jax.random.key(777); tl = t0; best = -1
    for i in range(1, n_it + 1):
        beat(); key, k = jax.random.split(key); ts["frac"] = jp.float32(max(i / n_it, (time.time() - t0) / 60 / c.minutes)); ts, m = it_fn(ts, k)
        if i == 1: jax.block_until_ready(ts["lr"]); print(f"compiled+first {time.time()-t0:.0f}s", flush=True); tl = time.time(); il = 1
        if c.p_hard and (i == 1 or i % c.mine_every == 0):
            tm = time.time(); key, k = jax.random.split(key); mf = mine(c, ts, k); print(f"MINE it {i}: {mf:.4f} of {c.mine_n} tracks fail, pool {int(ts['nh'])}, {time.time()-tm:.1f}s", flush=True)
        last = i == n_it or (time.time() - t0) / 60 > c.minutes
        if i % 20 == 0 or last:
            m = {k: float(v) for k, v in m.items()}; m |= dict(it=i, M=i * B / 1e6, min=(time.time() - t0) / 60, sps=(i - il) * B / max(time.time() - tl, 1e-6)); tl, il = time.time(), i
            if not np.isfinite(m["kl"]) or not np.isfinite(m["r"]): print("NaN, stopping", m); break
            log.write(json.dumps(m) + "\n"); log.flush()
            print(f"it {i} {m['M']:.0f}M {m['min']:.1f}m {m['sps']/1e6:.2f}Msps | gfin {m['g_fin']:.3f} fin {m['fin']:.2f} rp {m['rp_fin']:.2f} crash {m['crash']:.2f} ceil {m['ceil']:.2f} ill {m['ill']:.2f} stall {m['stall']:.2f} lap {m['lap']:.1f} v {m['speed']:.2f} | r {m['r']:.3f} ev {m['ev']:.2f} kl {m['kl']:.3f} lr {m['lr']:.1e} std {m['std']:.2f} bad {m['bad']:.0f} gs {m['gskip']:.0f}", flush=True)
        if i % c.eval_every == 0 or last:
            Pe = ts["P"] | dict(pi=ts["ema"]); r, _, _ = evaluate(Pe, ts["on"], ek, c.eval_n, 1500, c.tilt, c.cscale); e = summarize(r) | dict(it=i, M=i * B / 1e6, min=(time.time() - t0) / 60, eval=1)
            if c.p_l2 + c.p_tight > 0:
                for nm, mx in (("l2", (1., 0.)), ("ti", (0., 1.))): q = summarize(evaluate(Pe, ts["on"], ek, 4096, 1500, c.tilt, c.cscale, s0=fe.sample_resets(jax.random.fold_in(ek, 3), 4096, 1.0, mix=mx))[0]); e[nm + "_box"], e[nm + "_fin"], e[nm + "_lap"] = q["box"], q["fin"], q["lap"]
            if c.dr: e2 = summarize(evaluate(Pe, ts["on"], ek, c.eval_n, 1500, c.tilt, c.cscale, dr=c.dr)[0]); e["dr_box"], e["dr_fin"] = e2["box"], e2["fin"]
            log.write(json.dumps(e) + "\n"); log.flush(); print("EVAL", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in e.items()}), flush=True)
            save(d / "last.pkl", ts, c, e)
            sc = (e["box"] if c.safe else e["fin"]) + e.get("dr_box", 0.) + e.get("l2_box", 0.) + e.get("ti_box", 0.)
            if sc >= best: best = sc; save(d / "best.pkl", ts, c, e)
            tl, il = time.time(), i
        if last: break
    print("DONE", c.name, "best", best)

if __name__ == "__main__": main()
