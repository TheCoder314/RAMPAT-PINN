from __future__ import annotations

import numpy as np
import torch

G = 9.81
REGIMES = ("hover", "transition", "cruise")
N_D = 13


def _u(rng, lo, hi, n):
    return rng.uniform(lo, hi, n)


def _g_body(roll, pitch, n_load=1.0):
    """gravity part of g_eff in the body frame for a roll/pitch attitude."""
    n_load = np.asarray(n_load, float)
    if n_load.ndim: n_load = n_load[:, None]
    return n_load * G * np.stack([np.sin(pitch),
                                  -np.sin(roll) * np.cos(pitch),
                                  -np.cos(roll) * np.cos(pitch)], -1)


def _freestream(V, aoa, beta):
    return np.stack([-V * np.cos(aoa) * np.cos(beta),
                     -V * np.sin(beta),
                     V * np.sin(aoa)], -1)


import os as _os

PAY_RANGE = tuple(float(v) for v in _os.environ.get('FLIGHT_PAY', '2.0,2.5').split(','))

def sample(regime, n, rng):
    """n domain vectors (n, 13) for one regime."""
    d2r = np.pi / 180
    pay = _u(rng, PAY_RANGE[0], PAY_RANGE[1], n)
    if regime == "hover":
        g = _g_body(_u(rng, -10, 10, n) * d2r, _u(rng, -10, 10, n) * d2r)
        g = g - rng.uniform(-1.5, 1.5, (n, 3))
        dirs = rng.normal(size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        v = dirs * _u(rng, 0, 4, n)[:, None]
        w, wd = rng.uniform(-0.5, 0.5, (n, 3)), rng.uniform(-2, 2, (n, 3))
    elif regime == "transition":
        g = _g_body(_u(rng, -10, 10, n) * d2r, _u(rng, -10, 20, n) * d2r)
        a = np.stack([_u(rng, -1, 3, n), _u(rng, -1, 1, n), _u(rng, -2, 2, n)], -1)
        g = g - a
        v = _freestream(_u(rng, 0, 15, n), _u(rng, -10, 30, n) * d2r, _u(rng, -10, 10, n) * d2r)
        w, wd = rng.uniform(-0.8, 0.8, (n, 3)), rng.uniform(-3, 3, (n, 3))
    elif regime == "cruise":
        g = _g_body(_u(rng, -5, 5, n) * d2r, _u(rng, -5, 10, n) * d2r, _u(rng, 0.7, 1.6, n))
        g[:, 0] -= _u(rng, -1, 1, n)
        v = _freestream(_u(rng, 12, 20, n), _u(rng, -5, 10, n) * d2r, _u(rng, -5, 5, n) * d2r)
        w, wd = rng.uniform(-0.6, 0.6, (n, 3)), rng.uniform(-1.5, 1.5, (n, 3))
    else:
        raise ValueError(regime)
    return np.concatenate([pay[:, None], g, v, w, wd], 1)


def hover_1g(n):
    d = np.zeros((n, N_D)); d[:, 0] = 2.25; d[:, 3] = -G
    return d


def bounds(n=200000, seed=0):
    """Normalization box for the network's domain input: the envelope's range."""
    rng = np.random.default_rng(seed)
    D = np.concatenate([sample(r, n, rng) for r in REGIMES])
    return D.min(0), D.max(0)


def to_dom(dv):
    dv = torch.as_tensor(dv)
    return dict(payload=dv[:, 0], g_eff=dv[:, 1:4], v_inf=dv[:, 4:7],
                omega=dv[:, 7:10], omega_dot=dv[:, 10:13])


class BatchPlant:
    """The reference plant (accel_closed.plant_step: Rosenbrock-Euler, Jacobian
    refreshed every 20 ms, 16 substeps) for B independent rods at once. The
    Jacobian is by central differences in one batched rhs call (verified
    against the autograd version in check_plant())."""

    def __init__(self, rod, R0, rest_xi_fn, scale, ts=0.02, sub=16):
        self.rod, self.R0, self.rx_fn = rod, R0, rest_xi_fn
        self.scale = torch.as_tensor(scale)       # per-state natural size
        self.ts, self.sub = ts, sub

    damp = 0.0                                   

    def rhs(self, x, u, dom):
        ext = None
        if self.damp > 0:                        
            eta, _w = self.rod.unpack(x)
            ext = -self.damp * self.rod.Mnode[None] * eta
        return self.rod.rhs(x, rest_xi=self.rx_fn(u, self.rod), R0=self.R0, dom=dom, ext=ext)

    def jac(self, x, u, dom):
        B, n = x.shape
        h = 1e-6 * torch.maximum(x.abs(), self.scale[None])          
        E = torch.eye(n, dtype=x.dtype)
        Xp = (x[:, None, :] + h[:, :, None] * E[None]).reshape(B * n, n)
        Xm = (x[:, None, :] - h[:, :, None] * E[None]).reshape(B * n, n)
        rep = lambda t: t.repeat_interleave(n, 0)
        dm = {k: (rep(v) if v is not None else None) for k, v in dom.items()}
        F = self.rhs(torch.cat([Xp, Xm]), torch.cat([rep(u), rep(u)]),
                     {k: (torch.cat([v, v]) if v is not None else None) for k, v in dm.items()})
        Fp, Fm = F[:B * n].reshape(B, n, n), F[B * n:].reshape(B, n, n) 
        return ((Fp - Fm) / (2 * h[:, :, None])).transpose(1, 2)         

    @torch.no_grad()
    def settle(self, x, u, dom, n_steps=100, damp=6.0):

        self.damp = damp
        try:
            for _ in range(n_steps):
                x = self.step(x, u, dom)
        finally:
            self.damp = 0.0
        return x

    @torch.no_grad()
    def step(self, x, u, dom):
        h = self.ts / self.sub
        n = x.shape[1]
        Ai = torch.linalg.inv(torch.eye(n, dtype=x.dtype)[None] - h * self.jac(x, u, dom))
        for _ in range(self.sub):
            x = x + h * torch.einsum("bij,bj->bi", Ai, self.rhs(x, u, dom))
        return x
