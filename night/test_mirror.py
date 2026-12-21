"""Mirroring a state in the world must equal mirroring the observation by signs."""
import os; os.environ["JAX_PLATFORMS"]="cpu"
import jax, jax.numpy as jp, numpy as np, fastenv as fe, ppo
ppo.OPT.update(feat=2)
n=256; s=fe.sample_resets(jax.random.key(2),n,.2,.5); s["act"]=jax.random.normal(jax.random.key(1),(n,3)); s["w"]=jax.random.normal(jax.random.key(4),(n,3))
s["ah"]=jax.random.normal(jax.random.key(6),(n,4,3)); M=jp.diag(jp.array([1.,-1.,1.])); m=dict(s)
for k in ("pos","vel","gpos","ngpos","opos","nopos"): m[k]=s[k]@M
for k in ("gR","ngR"): m[k]=M@s[k]@M
q=s["quat"]; m["quat"]=q*jp.array([-1.,1.,-1.,1.]); m["w"]=s["w"]*jp.array([-1.,1.,-1.]); m["act"]=s["act"]*jp.array([1.,-1.,1.]); m["ah"]=s["ah"]*jp.array([1.,-1.,1.])
d=np.abs(np.asarray(ppo.observe(m)-ppo.observe(s)*ppo.mirror_signs())).max(0); print("obs",d.shape,"max mirror mismatch",d.max(),"at",np.where(d>1e-4)[0])
a=jax.random.normal(jax.random.key(9),(n,3)); c1=ppo.command(a,ppo.frame(s)[0],.9,.6); c2=ppo.command(a*jp.array([1.,-1.,1.]),ppo.frame(m)[0],.9,.6); print("cmd mismatch",float(jp.abs(c1*jp.array([-1.,1.,-1.,1.])-c2).max()))
