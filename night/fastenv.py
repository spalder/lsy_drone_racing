"""Pure-JAX level-3 drone race, hand-written for training speed (one drone per world, batch-first arrays).

Same physics as crazyflow's first_principles + Mellinger attitude controller at 500 Hz, same track
generator, pass rule, sensor rule and limits as the official env; collisions are exact separating-axis
tests instead of MJX. test_fastenv.py checks it step by step against the official env.
"""
from __future__ import annotations
import jax, jax.numpy as jp, numpy as np
from lsy_drone_racing.envs.randomize import build_random_track_fn

G = 9.81; MASS = 0.0434; DT = 0.002; SUB = 10; FREQ = 50
J0 = jp.diag(jp.array([2.5e-5, 2.8e-5, 4.9e-5])); ARM = 0.035355; JP = 3.893e-8
KF1, KF2 = -3.133427287299859e-07, 4.407354891648379e-10
KT1, KT2 = 1.65886356219615e-09, 2.4693477924534137e-12
A1, A2, D1, D2 = 13.996001897562685, 0.00011093207920685363, 5.933168530682111, 0.00031951312393561264
MIX = jp.array([[-1., -1., 1., 1.], [-1., 1., 1., -1.], [-1., 1., -1., 1.]])
DRAG = jp.array([-0.021643637770852733, -0.021643637770852733, -0.02477138502714662])
TMIN, TMAX = 0.02136263065537499, 0.2; PWM_MIN, PWM_MAX = 7000.0, 65535.0
KR = jp.array([70000., 70000., 60000.]); KW = jp.array([20000., 20000., 12000.]); KIZ = 500.0; KDW = 200.0
IMAX = jp.array([1., 1., 1500.])
SEQ = jp.array([0, 1, 2, 3, 1]); NP = 5
SENSOR = 0.7; MAX_STEPS = 1500
HD = jp.array([0.07, 0.07, 0.02])  # drone collision box half size
GB_C = jp.array([[0, 0, -0.86], [0, 0, 0.28], [0, 0, -0.28], [0, -0.28, 0], [0, 0.28, 0]], dtype=jp.float32)
GB_H = jp.array([[0.05, 0.05, 0.5], [0.01, 0.36, 0.08], [0.01, 0.36, 0.08], [0.01, 0.08, 0.36], [0.01, 0.08, 0.36]])
POLE_R = 0.015
GZ = [0.7, 1.2, 0.7, 1.2]; OZ = [1.55] * 4
HOVER_RPM = float((-KF1 + np.sqrt(KF1**2 + 4 * KF2 * MASS * G / 4)) / (2 * KF2))
_track = jax.vmap(build_random_track_fn(GZ, OZ, np.array([-2.5, -1.5]), np.array([2.5, 1.5])))


def q2m(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jp.stack([jp.stack([1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)], -1),
                     jp.stack([2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)], -1),
                     jp.stack([2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)], -1)], -2)

def qmul(a, b):
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]; bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jp.stack([aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz], -1)

def rpy2m(r, p, y):
    """Rz(y) Ry(p) Rx(r), scipy from_euler('xyz')."""
    cr, sr, cp, sp, cy, sy = jp.cos(r), jp.sin(r), jp.cos(p), jp.sin(p), jp.cos(y), jp.sin(y)
    return jp.stack([jp.stack([cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr], -1),
                     jp.stack([sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr], -1),
                     jp.stack([-sp, cp*sr, cp*cr], -1)], -2)

def mv(m, v): return jp.einsum("...ij,...j->...i", m, v)
def mtv(m, v): return jp.einsum("...ji,...j->...i", m, v)


def physics(s, cmd, force):
    """SUB steps of 2 ms with the attitude command cmd (N,4) [roll, pitch, yaw, thrust]; force (SUB,N,3)."""
    Rdes = rpy2m(cmd[:, 0], cmd[:, 1], cmd[:, 2]); mass = s["mass"][:, None]; J, Ji = s["J"], s["Ji"]
    fpwm = (cmd[:, 3] / 4 / TMAX * PWM_MAX)[:, None]
    def sub(c, f):
        pos, q, v, w, rot, ri, pw = c
        R = q2m(q)
        Rd = jp.einsum("nji,njk->nik", Rdes, R); e = Rd - jp.swapaxes(Rd, -1, -2)
        eR = jp.stack([e[:, 2, 1], e[:, 0, 2], e[:, 1, 0]], -1)
        dw = -(w - pw) / DT * jp.array([1., 1., 0.])
        ri = jp.clip(ri - eR * DT, -IMAX, IMAX)
        tq = jp.clip(-KR * eR - KW * w + KIZ * ri * jp.array([0., 0., 1.]) + KDW * dw, -32000., 32000.)
        pwm = jp.clip(fpwm + (tq * jp.array([.5, .5, 1.])) @ MIX, PWM_MIN, PWM_MAX)
        mf = pwm / PWM_MAX * TMAX
        cmdr = (-KF1 + jp.sqrt(KF1**2 + 4 * KF2 * mf)) / (2 * KF2)
        up = cmdr > rot; dq = cmdr**2 - rot**2; dl = cmdr - rot
        rdot = jp.where(up, A1 * dl + A2 * dq, D1 * dl + D2 * dq)
        fm = KF1 * rot + KF2 * rot**2; tm = KT1 * rot + KT2 * rot**2
        Fw = R[:, :, 2] * fm.sum(-1, keepdims=True) + mv(R, DRAG * mtv(R, v))
        acc = (Fw + f) / mass - jp.array([0., 0., G])
        k = 2 * jp.pi / 60 * JP
        mom = (rot @ MIX[2]) * k; momd = (rdot @ MIX[2]) * k
        tx = (fm * ARM) @ MIX[:2].T; tz = tm @ MIX[2]
        T = jp.stack([tx[:, 0] + w[:, 1] * mom, tx[:, 1] - w[:, 0] * mom, tz + momd], -1) - jp.cross(w, mv(J, w))
        wd = mv(Ji, T)
        a = w * DT; th2 = (a * a).sum(-1, keepdims=True)
        dqv = jp.concatenate([a * (0.5 - th2 / 48), 1 - th2 / 8 + th2 * th2 / 384], -1)
        qn = qmul(q, dqv); qn = qn / jp.linalg.norm(qn, axis=-1, keepdims=True)
        pn = pos + v * DT; vn = v + acc * DT
        fl = pn[:, 2:] < -0.001
        pn = pn.at[:, 2].set(jp.maximum(pn[:, 2], -0.001)); vn = jp.where(fl, 0., vn)
        return (pn, qn, vn, w + wd * DT, rot + rdot * DT, ri, w), None
    c = (s["pos"], s["quat"], s["vel"], s["w"], s["rotor"], s["ri"], s["pw"])
    c, _ = jax.lax.scan(sub, c, force, unroll=5)
    return s | dict(zip(("pos", "quat", "vel", "w", "rotor", "ri", "pw"), c))


def clearances(pos, R, gpos, gR, opos):
    """Signed separations: (hit flag, gate separation (N,4,5) lower bound, pole distance minus radius (N,4))."""
    t = jp.einsum("ngji,ngj->ngi", gR, pos[:, None] - gpos)[:, :, None] - GB_C  # (N,G,5,3) drone center in box frame
    C = jp.einsum("ngji,njk->ngik", gR, R)[:, :, None]; aC = jp.abs(C) + 1e-6
    hb = GB_H
    sB = jp.abs(t) - hb - jp.einsum("...ij,j->...i", aC, HD)
    sA = jp.abs(jp.einsum("...i,...ij->...j", t, C)) - HD - jp.einsum("bi,...bij->...bj", hb, jp.broadcast_to(aC, t.shape[:-1] + (3, 3)))
    sep = jp.maximum(sB.max(-1), sA.max(-1))
    edge = jp.full(t.shape[:-1], -jp.inf)
    for i in range(3):
        i1, i2 = (i + 1) % 3, (i + 2) % 3
        for j in range(3):
            j1, j2 = (j + 1) % 3, (j + 2) % 3
            ra = HD[j1] * aC[..., i, j2] + HD[j2] * aC[..., i, j1]
            rb = hb[:, i1] * aC[..., i2, j] + hb[:, i2] * aC[..., i1, j]
            d = jp.abs(t[..., i2] * C[..., i1, j] - t[..., i1] * C[..., i2, j])
            edge = jp.maximum(edge, d - ra - rb)
    hit_g = (sep < 0) & (edge < 0)
    u = R[:, :2, :] * HD  # projected half edges (N,2,3)
    q = opos[..., :2] - pos[:, None, :2]  # (N,P,2)
    n = jp.stack([-u[:, 1], u[:, 0]], 1); n = n / (jp.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    ext = jp.abs(jp.einsum("nik,nij->nkj", u, n)).sum(1)  # (N,3)
    s3 = jp.abs(jp.einsum("npi,nij->npj", q, n)) - ext[:, None]
    vtx = jp.einsum("npk,nik->npi", jp.sign(jp.einsum("npi,nik->npk", q, u)), u)
    m = q - vtx; m = m / (jp.linalg.norm(m, axis=-1, keepdims=True) + 1e-9)
    s4 = (q * m).sum(-1) - jp.abs(jp.einsum("npi,nik->npk", m, u)).sum(-1)
    low = pos[:, 2] - jp.abs(R[:, 2] * HD).sum(-1)
    dz = low[:, None] - opos[..., 2]
    dp = jp.maximum(jp.maximum(s3.max(-1), s4), dz) - POLE_R
    return hit_g.any((-1, -2)) | (dp < 0).any(-1), sep, dp


L2 = dict(g=jp.array([[.5, .25, .7], [1.05, .75, 1.2], [-1., -.25, .7], [0., -.75, 1.2]]), yaw=jp.array([-.78, 2.35, 3.14, 0.]),
          o=jp.array([[0., .75, 1.55], [1., .25, 1.55], [-1.5, -.25, 1.55], [-.5, -.75, 1.55]]), start=jp.array([-1.5, .75, .01]))  # config/level2.toml

def _tight(key, K=16):
    """One tighter-than-official layout: half distorted level 2, half random. First of K candidates that leaves every gate flyable."""
    k = jax.random.split(key, 9); U = lambda i, sh, h: jax.random.uniform(k[i], (K,) + sh, minval=-h, maxval=h); box = jp.array([2.1, 1.1])
    half = jax.random.uniform(k[0], (K,)) < .5; pick = lambda a, b: jp.where(half.reshape((K,) + (1,) * (a.ndim - 1)), a, b); turn = jp.where(jax.random.uniform(k[1], (K,)) < .5, 1., -1.)
    lay = lambda x, i, h: jp.clip(x[None, ..., :2] * turn.reshape((K,) + (1,) * x.ndim) + U(i, x.shape[:-1] + (2,), h), -box, box)
    g = pick(lay(L2["g"], 2, .35), U(3, (4, 2), 1.) * box); o = pick(lay(L2["o"], 4, .35), U(5, (4, 2), 1.) * jp.array([2.2, 1.3])); s = pick(lay(L2["start"], 6, .35), U(7, (2,), 1.) * box)
    yaw = pick(L2["yaw"] + jp.where(turn < 0, jp.pi, 0.)[:, None] + U(8, (4,), .5), U(8, (4,), jp.pi)); ax = jp.stack([jp.cos(yaw), jp.sin(yaw)], -1)
    D = lambda a, b: jp.linalg.norm(a[:, :, None] - b[:, None], axis=-1); eye = 9. * jp.eye(4); pts = jp.concatenate([g - .35 * ax, g + .35 * ax], 1); st = s[:, None]
    wall = (jp.array([2.5, 1.5]) - jp.abs(pts)).min((1, 2)); own = jp.tile(eye, (2, 1))
    sc = jp.stack([(D(g, g) + eye).min((1, 2)) / .65, D(g, o).min((1, 2)) / .42, (D(o, o) + eye).min((1, 2)) / .3, D(st, g).min((1, 2)) / .55, D(st, o).min((1, 2)) / .4, D(pts, o).min((1, 2)) / .28, (D(pts, g) + own).min((1, 2)) / .42, wall / .2]).min(0)
    i = jp.where((sc >= 1).any(), jp.argmax(sc >= 1), jp.argmax(sc)); return g[i], yaw[i], o[i], s[i]

def sample_resets(key, n, p_ground=1.0, p_after=0.5, mix=(0., 0.)):
    """n initial states: competition ground starts, or mid-air (behind a passed gate / anywhere free)."""
    k = jax.random.split(key, 20); U = jax.random.uniform
    pos = U(k[0], (n, 3), minval=jp.array([-.1, -.1, 0.]), maxval=jp.array([.1, .1, .02]))
    rpy = U(k[1], (n, 3), minval=-.1, maxval=.1)
    mass = MASS + U(k[2], (n,), minval=-.005, maxval=.005)
    J = J0 + U(k[3], (n, 3, 3), minval=-1e-6, maxval=1e-6); Ji = jp.linalg.inv(J)
    ng, nq, no = _track(pos, jax.random.split(k[4], n))
    nyaw = 2 * jp.arctan2(nq[..., 2], nq[..., 3])
    if mix[0] + mix[1] > 0:  # shares of level-2 and tight layouts
        u = U(k[19], (n,)); l2, ti = u < mix[0], (u >= mix[0]) & (u < mix[0] + mix[1]); tg, ty, to, ts = jax.vmap(_tight)(jax.random.split(jax.random.fold_in(key, 77), n)); w = lambda m, a, b: jp.where(m.reshape((n,) + (1,) * (b.ndim - 1)), a, b)
        z = lambda a, b: jp.concatenate([a, b[..., 2:]], -1); ng = w(l2, L2["g"], w(ti, z(tg, ng), ng)); nyaw = w(l2, L2["yaw"], w(ti, ty, nyaw)); no = w(l2, L2["o"], w(ti, z(to, no), no))
        pos = w(l2, pos + L2["start"], w(ti, pos + jp.concatenate([ts, 0 * ts[:, :1]], -1), pos))
    gp = ng + U(k[5], ng.shape, minval=jp.array([-.15, -.15, -.1]), maxval=jp.array([.15, .15, .1]))
    dr = U(k[6], ng.shape, minval=jp.array([-.05, -.1, -.2]), maxval=jp.array([.05, .1, .2]))
    gR = rpy2m(dr[..., 0], dr[..., 1], nyaw + dr[..., 2]); ngR = rpy2m(0 * nyaw, 0 * nyaw, nyaw)
    op = no + U(k[7], no.shape, minval=jp.array([-.15, -.15, -.05]), maxval=jp.array([.15, .15, .05]))
    # mid-air variants
    rows = jp.arange(n); kk = jax.random.randint(k[8], (n,), 0, NP)
    after = (U(k[9], (n,)) < p_after) & (kk > 0); pg = SEQ[jp.maximum(kk - 1, 0)]
    l = U(k[10], (n, 3), minval=jp.array([.08, -.12, -.12]), maxval=jp.array([.6, .12, .12]))
    pa = gp[rows, pg] + mv(gR[rows, pg], l)
    va = gR[rows, pg][:, :, 0] * U(k[11], (n, 1), minval=0., maxval=2.0) + .2 * jax.random.normal(k[12], (n, 3))
    pf = U(k[13], (n, 3), minval=jp.array([-2.3, -1.4, .25]), maxval=jp.array([2.3, 1.4, 1.45]))
    vf = .7 * jax.random.normal(k[14], (n, 3)) * jp.array([1., 1., .5])
    pm, vm = jp.where(after[:, None], pa, pf), jp.where(after[:, None], va, vf)
    rm = jp.concatenate([.2 * jax.random.normal(k[15], (n, 2)), .05 * jax.random.normal(k[16], (n, 1))], -1)
    _, sg, dp = clearances(pm, rpy2m(rm[:, 0], rm[:, 1], rm[:, 2]), gp, gR, op)
    free = (sg.min((-1, -2)) > .05) & (dp.min(-1) > .05) & (pm[:, 2] < 1.5)
    air = (U(k[17], (n,)) >= p_ground) & free; a = air[:, None]
    pos = jp.where(a, pm, pos); vel = jp.where(a, vm, 0.); rpy = jp.where(a, rm, rpy)
    cr, sr, cp, sp, cy, sy = (f(rpy[:, i] / 2) for i in range(3) for f in (jp.cos, jp.sin))
    quat = jp.stack([sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy, cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy], -1)
    gv = jp.linalg.norm(gp[..., :2] - pos[:, None, :2], axis=-1) < SENSOR
    ov = jp.linalg.norm(op[..., :2] - pos[:, None, :2], axis=-1) < SENSOR
    k0 = jp.where(air, kk, 0)
    seen = ((jp.arange(NP)[None] < k0[:, None])[..., None] & (SEQ[:, None] == jp.arange(4))[None]).any(1)
    z3 = jp.zeros((n, 3))
    return dict(pos=pos, quat=quat, vel=vel, w=z3, rotor=jp.where(a, HOVER_RPM, 0.) * jp.ones((n, 4)), ri=z3, pw=z3,
                mass=mass, J=J, Ji=Ji, gpos=gp, gR=gR, ngpos=ng, ngR=ngR, opos=op, nopos=no,
                gv=gv | seen, ov=ov | (air[:, None] & (U(k[18], (n, 4)) < .4)), k=k0, t=jp.zeros(n, jp.int32),
                take=pos, air=air, act=jp.zeros((n, 3)), ah=jp.zeros((n, 4, 3)), since=jp.zeros(n, jp.int32))


def target(s, k=None, true=True):
    """Pose (pos, R) of the target gate of pass k."""
    rows = jp.arange(s["pos"].shape[0]); g = SEQ[jp.clip(s["k"] if k is None else k, 0, NP - 1)]
    gp, gR = s["gpos"][rows, g], s["gR"][rows, g]
    if true: return gp, gR
    v = s["gv"][rows, g]
    return jp.where(v[:, None], gp, s["ngpos"][rows, g]), jp.where(v[:, None, None], gR, s["ngR"][rows, g])


def env_step(s, cmd, key, wind=0.):
    """One 50 Hz step with the attitude command cmd. Returns (state, event dict). No reset."""
    k1, k2 = jax.random.split(key); n = cmd.shape[0]
    lo, hi = jp.array([-jp.pi/2, -jp.pi/2, -jp.pi, 4*TMIN]), jp.array([jp.pi/2, jp.pi/2, jp.pi, 4*TMAX])
    cmd = jp.clip(cmd, lo, hi) + .001 * jax.random.normal(k1, cmd.shape)
    return advance(s, cmd, wind + jax.random.uniform(k2, (SUB, n, 3), minval=-.1, maxval=.1))


def advance(s, cmd, force):
    last = s["pos"]; n = last.shape[0]
    s = physics(s, cmd, force); pos = s["pos"]; R = q2m(s["quat"])
    hit, sg, dp = clearances(pos, R, s["gpos"], s["gR"], s["opos"])
    off = (jp.abs(pos[:, :2] - s["take"][:, :2]) > .02).any(-1)
    floor = (pos[:, 2] < 0) & off
    oob = (jp.abs(pos[:, :2]) > 3).any(-1) | (pos[:, 2] > 2.5)
    crash = hit | floor | oob
    gv = s["gv"] | (jp.linalg.norm(s["gpos"][..., :2] - pos[:, None, :2], axis=-1) < SENSOR)
    ov = s["ov"] | (jp.linalg.norm(s["opos"][..., :2] - pos[:, None, :2], axis=-1) < SENSOR)
    a = jp.einsum("ngji,ngj->ngi", s["gR"], last[:, None] - s["gpos"]); b = jp.einsum("ngji,ngj->ngi", s["gR"], pos[:, None] - s["gpos"])
    fwd, bwd = (a[..., 0] < 0) & (b[..., 0] > 0), (a[..., 0] > 0) & (b[..., 0] < 0)
    al = (-a[..., 0] / jp.where(b[..., 0] == a[..., 0], 1., b[..., 0] - a[..., 0]))[..., None]
    yz = jp.abs(al * b[..., 1:] + (1 - al) * a[..., 1:])
    inbox = (yz < .225).all(-1); tgt = jax.nn.one_hot(SEQ[jp.clip(s["k"], 0, NP-1)], 4, dtype=bool)
    passed = (fwd & inbox & tgt).any(-1) & ~crash
    illegal = ((bwd & inbox) | (fwd & inbox & ~tgt)).any(-1) & ~crash
    k = s["k"] + passed
    s = s | dict(gv=gv, ov=ov, k=k, t=s["t"] + 1, since=jp.where(passed, 0, s["since"] + 1))
    return s, dict(crash=crash, hit=hit, floor=floor, oob=oob, passed=passed, illegal=illegal, finished=k >= NP,
                   timeout=(s["t"] >= MAX_STEPS) & (k < NP), sep_g=sg.min((-1, -2)), sep_p=dp.min(-1))
