"""
fast_mpc.py -- the real-time version of PINN-MPC v2 (same algorithm, less work per decision).

What changes vs closed_loop_est.mpc_gn (the reference):
  1. float32 everywhere, inference mode, and the PINN's velocity output (unused by the MPC) dropped
  2. tip kinematics: all small rotations of the backbone in ONE batched exponential, then a parallel
     prefix product (5 batched matmuls instead of 24 sequential substeps); optional nsub
  3. the tip is computed only at the steps the cost uses (checkpoints + the last two for the motion
     penalty): 6 of 10 steps
  4. options for fewer Gauss-Newton iterations and line-search candidates
The cost, trust region, constraints and gains are unchanged.

    from fast_mpc import FastPINNMPC
    fm = FastPINNMPC(net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi)
    u_new = fm.solve(x0, u_prev, Dseq, aim, ugoal)
"""
import numpy as np, torch


def exp_so3_batch(w):
    """Rodrigues for (..., 3) -> (..., 3, 3), float32-safe near zero."""
    th2 = (w * w).sum(-1, keepdim=True)[..., None]
    small = th2 < 1e-10
    th = torch.sqrt(torch.where(small, torch.ones_like(th2), th2))
    A = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th * th))
    z = torch.zeros_like(w[..., 0])
    K = torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1),
                     torch.stack([w[..., 2], z, -w[..., 0]], -1),
                     torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)
    I = torch.eye(3, dtype=w.dtype)
    return I + A * K + B * (K @ K)


def prefix_matmul(M):
    """inclusive prefix product along dim 1: P_k = M_0 @ M_1 @ ... @ M_k (Hillis-Steele scan)"""
    P = M; n = M.shape[1]; off = 1
    while off < n:
        P = torch.cat([P[:, :off], P[:, :-off] @ P[:, off:]], 1)
        off *= 2
    return P


class FastPINNMPC:
    def __init__(self, net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi,
                 H=10, n_iter=2, alphas=(0.0, 0.25, 0.5, 1.0), wreg=0.01, wtv=30.0, nsub=4, eps=1e-3,
                 dtype=torch.float32):
        self.dt = dtype
        self.W1 = net.net[0].weight.detach().to(dtype); self.b1 = net.net[0].bias.detach().to(dtype)
        self.W2 = net.net[2].weight.detach().to(dtype); self.b2 = net.net[2].bias.detach().to(dtype)
        self.nx, self.na = net.n_x, net.n_a
        self.rod = rod; self.R0 = R0.reshape(3, 3).to(dtype)
        self.mid, self.half = mid.to(dtype), half.to(dtype)
        self.lo, self.span = torch.as_tensor(lo).to(dtype), torch.as_tensor(span).to(dtype)
        self.KM, self.LIM = KM, LIM
        self.C = rod.C.to(dtype).reshape(-1)            # (6,)
        self.xi0 = rod.xi0.to(dtype).reshape(-1)        # (6,)
        self.u2rx = u_to_rest_xi
        self.H, self.n_iter, self.alphas = H, n_iter, torch.tensor(alphas, dtype=dtype)
        self.wreg, self.wtv, self.nsub, self.eps = wreg, wtv, nsub, eps
        step = max(1, H // 5)
        self.ck = list(range(step - 1, H, step))
        self.need = sorted(set(self.ck) | {H - 1, H - 2})
        self.wt = torch.ones(len(self.ck), dtype=dtype); self.wt[-1] = 3.0
        n = rod.n; d = rod.delta / nsub
        f = (torch.arange(nsub, dtype=dtype) + 0.5) / nsub
        # interpolation weights: substep k of interval i blends nodes i and i+1
        Wint = torch.zeros(n * nsub, n + 1, dtype=dtype)
        for i in range(n):
            for k in range(nsub):
                Wint[i * nsub + k, i] = 1 - f[k]; Wint[i * nsub + k, i + 1] = f[k]
        self.Wint, self.d = Wint, d
        self.eye6 = torch.eye(6, dtype=dtype)

    # ---------------------------------------------------------------- model
    def step(self, x, u, dn):
        """PINN state after one 20 ms step (position output only)"""
        h = torch.tanh(torch.cat([(x - self.mid) / self.half, u / self.KM, dn], -1) @ self.W1.T + self.b1)
        a = (h @ self.W2.T + self.b2).reshape(-1, 4, self.nx, self.na)
        a1, a2, a3 = a[:, 0], a[:, 1], a[:, 2]
        a4 = torch.nn.functional.softplus(a[:, 3])
        t = 0.02
        dx = (a1 * (torch.sin(a2 * t + a3) * torch.exp(-a4 * t) - torch.sin(a3))).sum(-1)
        return x + dx * self.half

    def tip(self, x, u):
        B = x.shape[0]; n = self.rod.n
        w = x[:, 36:].reshape(B, n, 6)
        w = torch.cat([w, torch.zeros(B, 1, 6, dtype=x.dtype)], 1)
        xi = self.C * w + self.xi0 + self.u2rx(u.double(), self.rod).to(x.dtype)       # (B, n+1, 6)
        xm = torch.einsum('kn,bnj->bkj', self.Wint, xi)                                   # (B, n*nsub, 6)
        Rk = exp_so3_batch(xm[..., 3:] * self.d)                                          # (B, K, 3,3)
        P = prefix_matmul(Rk)                                                             # R after each substep
        Rbefore = torch.cat([torch.eye(3, dtype=x.dtype).expand(B, 1, 3, 3), P[:, :-1]], 1)
        v = (Rbefore @ xm[..., :3, None])[..., 0].sum(1) * self.d                         # in the base frame
        return v @ self.R0.T

    def roll(self, x, U, dseq):
        out = []; xs = x
        for k in range(self.H):
            xs = self.step(xs, U, dseq[:, k])
            if k in self.need: out.append(self.tip(xs, U))
        T = torch.stack(out, 1)
        idx = {k: i for i, k in enumerate(self.need)}
        return T[:, [idx[k] for k in self.ck]], T[:, idx[self.H - 1]], T[:, idx[self.H - 2]]

    def resid(self, U, x, dseq, aim, up, ug):
        T, tl, tl2 = self.roll(x, U, dseq)
        r = [((T - aim[:, None]) * self.wt[None, :, None].sqrt()).reshape(U.shape[0], -1),
             0.1 * (U - up) / self.KM]
        if self.wtv > 0: r.append(self.wtv * (tl - tl2))
        if self.wreg > 0: r.append(np.sqrt(self.wreg) * (U - ug) / self.KM)
        return torch.cat(r, -1)

    def project(self, Uc, up):
        d = Uc - up; nd = d.norm(dim=-1, keepdim=True)
        Uc = up + d * torch.clamp(self.LIM / (nd + 1e-12), max=1.0)
        return Uc.clamp(-self.KM, self.KM)

    @torch.inference_mode()
    def solve(self, x0, up, Dseq, aim, ugoal):
        dt = self.dt
        x0, up, aim, ug = x0.to(dt), up.to(dt), aim.to(dt), ugoal.to(dt)
        dseq = (2 * (torch.as_tensor(Dseq).to(dt)[:, :self.H] - self.lo) / self.span - 1)
        N = up.shape[0]; U = up.clone(); na = len(self.alphas)
        for _ in range(self.n_iter):
            P = torch.cat([U[:, None], U[:, None] + self.eps * self.KM * self.eye6[None]], 1).reshape(-1, 6)
            rr = self.resid(P, x0.repeat_interleave(7, 0), dseq.repeat_interleave(7, 0), aim.repeat_interleave(7, 0),
                            up.repeat_interleave(7, 0), ug.repeat_interleave(7, 0)).reshape(N, 7, -1)
            r0 = rr[:, 0]; J = ((rr[:, 1:] - r0[:, None]) / (self.eps * self.KM)).transpose(1, 2)
            A = J.transpose(1, 2) @ J + 1e-6 * self.eye6
            du = -torch.linalg.solve(A, (J.transpose(1, 2) @ r0[..., None]))[..., 0]
            du = torch.where(torch.isfinite(du).all(-1, keepdim=True), du, torch.zeros_like(du))
            Uc = self.project(U[:, None] + self.alphas[None, :, None] * du[:, None], up[:, None])
            Jc = (self.resid(Uc.reshape(-1, 6), x0.repeat_interleave(na, 0), dseq.repeat_interleave(na, 0),
                             aim.repeat_interleave(na, 0), up.repeat_interleave(na, 0),
                             ug.repeat_interleave(na, 0)) ** 2).sum(-1).reshape(N, na)
            Jc = torch.where(torch.isfinite(Jc), Jc, torch.full_like(Jc, float('inf')))
            U = Uc[torch.arange(N), Jc.argmin(1)]
        U = torch.where(torch.isfinite(U), U, up)
        return U.double()


class RollingJacobianMPC(FastPINNMPC):
    """Same cost and solver, but the Gauss-Newton Jacobian is kept between decisions and ONE of its 6
    columns is refreshed per decision (all 6 on the first call or after a reset). Line search over
    alphas (0 is free: its cost is the residual already computed). Per decision: 1 rollout for the
    residual + 1 for the refreshed column + len(alphas) for the line search."""

    def __init__(self, *a, alphas=(0.5, 1.0), **k):
        super().__init__(*a, alphas=alphas, n_iter=1, **k)
        self.J = None; self.col = 0

    def reset(self):
        self.J = None; self.col = 0

    @torch.inference_mode()
    def solve(self, x0, up, Dseq, aim, ugoal):
        dt = self.dt
        x0, up, aim, ug = x0.to(dt), up.to(dt), aim.to(dt), ugoal.to(dt)
        dseq = (2 * (torch.as_tensor(Dseq).to(dt)[:, :self.H] - self.lo) / self.span - 1)
        N = up.shape[0]; h = self.eps * self.KM
        full = self.J is None or self.J.shape[0] != N
        cols = list(range(6)) if full else [self.col]
        P = torch.cat([up[:, None]] + [up[:, None] + h * self.eye6[c][None, None] for c in cols], 1).reshape(-1, 6)
        nb = 1 + len(cols); rep = lambda t: t.repeat_interleave(nb, 0)
        rr = self.resid(P, rep(x0), rep(dseq), rep(aim), rep(up), rep(ug)).reshape(N, nb, -1)
        r0 = rr[:, 0]
        if full:
            self.J = ((rr[:, 1:] - r0[:, None]) / h).transpose(1, 2).clone()
        else:
            self.J[:, :, self.col] = (rr[:, 1] - r0) / h
            self.col = (self.col + 1) % 6
        J = self.J
        A = J.transpose(1, 2) @ J + 1e-6 * self.eye6
        du = -torch.linalg.solve(A, (J.transpose(1, 2) @ r0[..., None]))[..., 0]
        du = torch.where(torch.isfinite(du).all(-1, keepdim=True), du, torch.zeros_like(du))
        na = len(self.alphas)
        if na == 0:                                   # no line search: the trust-region-limited Gauss-Newton step
            U = self.project(up + du, up)
            return torch.where(torch.isfinite(U), U, up).double()
        Uc = self.project(up[:, None] + self.alphas[None, :, None] * du[:, None], up[:, None])
        rep2 = lambda t: t.repeat_interleave(na, 0)
        Jc = (self.resid(Uc.reshape(-1, 6), rep2(x0), rep2(dseq), rep2(aim), rep2(up), rep2(ug)) ** 2).sum(-1).reshape(N, na)
        Jc = torch.cat([(r0 ** 2).sum(-1, keepdim=True), Jc], 1)               # alpha = 0: keep the old command
        Uc = torch.cat([up[:, None], Uc], 1)
        Jc = torch.where(torch.isfinite(Jc), Jc, torch.full_like(Jc, float('inf')))
        U = Uc[torch.arange(N), Jc.argmin(1)]
        return torch.where(torch.isfinite(U), U, up).double()
