from __future__ import annotations

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
from scipy.integrate import solve_ivp

import arm_params as AP
from cosserat_local import LocalFrameRod

N_INT = 6


def make(payload):
    return LocalFrameRod(n_int=N_INT, length=AP.LENGTH, radius=AP.RAD,
                         density=AP.DENSITY_EFF, EI=AP.EI, damping_time=1e-3,
                         payload=payload)


def u_to_rest_xi(u, rod):
    B = u.shape[0]
    edges = np.linspace(0, rod.n + 1, AP.N_SEC + 1).astype(int)
    parts = []
    for j in range(AP.N_SEC):
        lo, hi = edges[j], edges[j + 1]
        blk = torch.zeros(B, hi - lo, 6, dtype=u.dtype)
        blk[..., 3] = u[:, 2 * j:2 * j + 1]
        blk[..., 4] = u[:, 2 * j + 1:2 * j + 2]
        parts.append(blk)
    return torch.cat(parts, dim=1)


def roll(rod, R0, x0, u, t_end, n_out):
    rx = u_to_rest_xi(u, rod)

    def f(t, y):
        return rod.rhs(torch.as_tensor(y)[None], rest_xi=rx, R0=R0)[0].numpy()

    sol = solve_ivp(f, (0, t_end), np.asarray(x0), method="BDF",
                    t_eval=np.linspace(0, t_end, n_out), rtol=1e-8, atol=1e-10)
    if not sol.success:
        return None
    return sol.y.T


def authority(payload, horizons_ms):
    rod = make(payload)
    R0 = rod.base_R()
    ua = torch.zeros(1, 2 * AP.N_SEC)
    ub = torch.zeros(1, 2 * AP.N_SEC)
    ub[0, 0] = AP.KAP_MAX
    ub[0, 2] = AP.KAP_MAX
    ub[0, 4] = AP.KAP_MAX
    out = []
    t_max = max(horizons_ms) / 1000.0
    n_out = 400
    Xa = roll(rod, R0, np.zeros(rod.n_state), ua, t_max, n_out)
    Xb = roll(rod, R0, np.zeros(rod.n_state), ub, t_max, n_out)
    if Xa is None or Xb is None:
        return None
    t = np.linspace(0, t_max, n_out)
    for h in horizons_ms:
        k = int(np.searchsorted(t, h / 1000.0))
        k = min(k, n_out - 1)
        sep = np.linalg.norm(Xb[k] - Xa[k])
        drift = np.linalg.norm(Xb[k] - Xb[0])
        out.append((h, sep, drift, sep / max(drift, 1e-30)))
    return out


if __name__ == "__main__":
    print("=" * 72)
    print("CONTROL AUTHORITY vs LOOK-AHEAD  (measured, not assumed)")
    print("=" * 72)
    for pay in (0.0, AP.PAYLOAD):
        rod = make(pay)
        R0 = rod.base_R()
        y = torch.zeros(1, rod.n_state)
        J = torch.autograd.functional.jacobian(
            lambda z: rod.rhs(z, R0=R0)[0], y)[:, 0, :]
        im = np.abs(np.linalg.eigvals(J.numpy()).imag)
        w1 = np.sort(im[im > 1e-6])[0]
        per = 2 * np.pi / w1
        print(f"\npayload {pay:.2f} kg   first mode {w1:.2f} rad/s   "
              f"period {per*1000:.0f} ms")
        res = authority(pay, [5, 10, 20, 50, 100, 200, 400, 800])
        if res is None:
            print("  integration failed")
            continue
        print(f"  {'look-ahead':>11} {'separation':>12} {'self-motion':>12} "
              f"{'authority':>10}  {'% of period':>11}")
        for h, sep, drift, ratio in res:
            print(f"  {h:9d}ms {sep:12.4f} {drift:12.4f} {ratio:10.3f} "
                  f"{h/1000/per*100:10.1f}%")
