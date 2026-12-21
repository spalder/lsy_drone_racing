"""Controller latency per step, one drone, one CPU thread."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import time, numpy as np
from lsy_drone_racing.control.night_racer import NightPolicy
from pathlib import Path
import lsy_drone_racing.control.night_racer as m
p = NightPolicy(m.network_path()); p.reset(1); r = np.random.default_rng(0); q = np.tile([0., 0, 0, 1], (1, 4, 1))
o = dict(pos=r.normal(size=(1, 3)), quat=q[:, 0], vel=r.normal(size=(1, 3)), ang_vel=r.normal(size=(1, 3)), n_gates_passed=np.array([1]), gate_sequence=np.array([[0, 1, 2, 3, 1]]), gates_pos=r.normal(size=(1, 4, 3)), gates_quat=q,
         gates_visited=np.zeros((1, 4), bool), obstacles_pos=r.normal(size=(1, 4, 3)), obstacles_visited=np.zeros((1, 4), bool)); T = []
for _ in range(3000): t = time.perf_counter(); p(o); T.append(time.perf_counter() - t)
print("latency ms: median %.2f, 99%% %.2f, max %.2f (budget 20)" % tuple(1e3 * x for x in (np.median(T), np.quantile(T, .99), max(T))))
