import time, jax, jax.numpy as jp, ppo, fastenv as fe
c = ppo.Cfg(); n = c.n; s = fe.sample_resets(jax.random.key(0), n, .4, .5)
def tm(name, f, *a, k=64):
    g = jax.jit(f); jax.block_until_ready(g(*a)); t = time.perf_counter()
    for _ in range(5): r = g(*a)
    jax.block_until_ready(r); dt = (time.perf_counter() - t) / 5 / k; print(f"{name:28s} {dt*1e3:7.2f} ms/step  {n/dt/1e6:6.2f} Msps", flush=True)
def loop(f, k=64): return lambda s, key: jax.lax.scan(lambda s, q: (f(s, q), None), s, jax.random.split(key, k))[0]
key = jax.random.key(1, impl="rbg"); cmd = jp.tile(jp.array([0., 0., 0., .4257]), (n, 1)); F0 = jp.zeros((fe.SUB, n, 3))
tm("physics", loop(lambda s, q: fe.physics(s, cmd, F0)), s, key)
tm("advance (phys+coll+rules)", loop(lambda s, q: fe.advance(s, cmd, F0)[0]), s, key)
tm("env_step (+noise)", loop(lambda s, q: fe.env_step(s, cmd, q)[0]), s, key)
tm("env_step + observe", loop(lambda s, q: (lambda o: fe.env_step(s, cmd + 1e-9 * o[:, :4], q)[0])(ppo.observe(s))), s, key)
tm("pool generation", lambda k: fe.sample_resets(k, n, .4, .5), key, k=1)
