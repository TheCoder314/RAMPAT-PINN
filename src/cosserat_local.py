from __future__ import annotations

import numpy as np
import torch

def _cross(a, b):
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                        a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], dim=-1)


def ad(xi, y):
    """ad_xi y for twists xi, y in R^6 = (linear, angular)."""
    v, u = xi[..., :3], xi[..., 3:]
    yv, yu = y[..., :3], y[..., 3:]
    return torch.cat([_cross(u, yv) + _cross(v, yu), _cross(u, yu)], dim=-1)


def adT(xi, y):
    """ad_xi^T y (the transpose, not the coadjoint sign convention)."""
    v, u = xi[..., :3], xi[..., 3:]
    yv, yu = y[..., :3], y[..., 3:]
    return torch.cat([-_cross(u, yv), -_cross(v, yv) - _cross(u, yu)], dim=-1)


def exp_so3(u):
    """Batched SO(3) exponential of a rotation vector."""
    th = torch.linalg.norm(u, dim=-1, keepdim=True)
    small = th < 1e-8
    th_s = torch.where(small, torch.ones_like(th), th)
    a = torch.where(small, 1.0 - th * th / 6.0, torch.sin(th_s) / th_s)
    b = torch.where(small, 0.5 - th * th / 24.0, (1 - torch.cos(th_s)) / (th_s ** 2))
    K = torch.zeros(*u.shape[:-1], 3, 3, dtype=u.dtype, device=u.device)
    K[..., 0, 1], K[..., 0, 2] = -u[..., 2], u[..., 1]
    K[..., 1, 0], K[..., 1, 2] = u[..., 2], -u[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -u[..., 1], u[..., 0]
    I = torch.eye(3, dtype=u.dtype, device=u.device).expand_as(K)
    return I + a[..., None] * K + b[..., None] * (K @ K)


class LocalFrameRod:
    def __init__(self, n_int=6, length=0.75, radius=0.0365, density=103.9,
                 EI=3.0, poisson=0.5, shear_corr=4.0 / 3.0, damping_time=1e-3,
                 gravity=(0.0, 0.0, -9.81), payload=0.0,
                 dtype=torch.float64, device="cpu"):
        self.n = int(n_int)                      # intervals; nodes = n+1
        self.n_state = 12 * self.n
        self.L, self.radius = float(length), float(radius)
        self.dtype, self.device = dtype, device
        A = np.pi * radius ** 2
        I1 = I2 = 0.25 * np.pi * radius ** 4
        I3 = 2 * I1
        E = EI / I1
        G = E / (2 * (1 + poisson))
        self.E, self.G, self.A, self.I1 = E, G, A, I1
        self.EI = EI
        self.delta = self.L / self.n
        kw = dict(dtype=dtype, device=device)
        # stiffness / compliance, order (shear x, shear y, axial, bend x, bend y, twist)
        K = np.array([shear_corr * G * A, shear_corr * G * A, E * A,
                      E * I1, E * I2, G * I3])
        self.K = torch.tensor(K, **kw)
        self.C = torch.tensor(1.0 / K, **kw)
        self.Mv = torch.tensor(density * np.array([A, A, A, I1, I2, I3]), **kw)
        self.xi0 = torch.tensor([0., 0., 1., 0., 0., 0.], **kw)
        self.g = torch.tensor(gravity, **kw)
        self.rhoA = density * A
        self.payload = float(payload)
        self.Mnode = self.Mv.repeat(self.n + 1, 1).clone()
        if self.payload:
            trib = self.delta / 2.0            
            self.Mnode[-1, :3] = self.Mnode[-1, :3] + self.payload / trib
        self.Dtau = damping_time                

    def unpack(self, y):
        """y (B, 12n) -> eta (B, n+1, 6) with eta_0 = 0, w (B, n+1, 6) with w_n = w_tip."""
        B = y.shape[0]
        n = self.n
        eta = torch.cat([torch.zeros(B, 1, 6, dtype=y.dtype, device=y.device),
                         y[:, :6 * n].reshape(B, n, 6)], dim=1)
        w = y[:, 6 * n:].reshape(B, n, 6)
        return eta, w

    def tip_wrench(self, R_tip):
        """Internal wrench at s=L. Zero for a free tip; payload weight otherwise."""
        if self.payload == 0.0:
            return None
        f_lab = self.payload * self.g
        return torch.cat([-torch.einsum("bij,j->bi", R_tip.transpose(-1, -2), f_lab),
                          torch.zeros_like(f_tip_pad := R_tip[..., 0])], dim=-1)

    def frames(self, xi, nsub=4, R0=None):
        """Integrate xi along s -> node rotations (B,n+1,3,3) and positions (B,n+1,3).

        R0 is the base orientation: the local d3 axis is the backbone tangent, so
        R0 = I makes the rod stand along lab +z. Pass base_R() for a horizontal
        cantilever, which is what the analytic cantilever references assume.
        """
        B = xi.shape[0]
        if R0 is None:
            R = torch.eye(3, dtype=xi.dtype, device=xi.device).expand(B, 3, 3).clone()
        else:
            R = R0.expand(B, 3, 3).clone()
        r = torch.zeros(B, 3, dtype=xi.dtype, device=xi.device)
        Rs, rs = [R], [r]
        d = self.delta / nsub
        for i in range(self.n):
            xa, xb = xi[:, i], xi[:, i + 1]
            for k in range(nsub):
                f = (k + 0.5) / nsub
                xm = (1 - f) * xa + f * xb
                r = r + torch.einsum("bij,bj->bi", R, xm[:, :3]) * d
                R = R @ exp_so3(xm[:, 3:] * d)
            Rs.append(R)
            rs.append(r)
        return torch.stack(Rs, 1), torch.stack(rs, 1)

    def gravity_load(self, R):
        """Distributed external wrench in the local frame (B, n+1, 6).

        The tip payload's weight is added at the end node, scaled by that node's
        tributary length so it enters as an equivalent distributed load.
        """
        gl = torch.einsum("bnij,j->bni", R.transpose(-1, -2), self.g)
        f = self.rhoA * gl
        if self.payload:
            trib = self.delta / 2.0
            f = f.clone()
            f[:, -1] = f[:, -1] + (self.payload / trib) * gl[:, -1]
        return torch.cat([f, torch.zeros_like(f)], dim=-1)

    def base_R(self, direction=(1.0, 0.0, 0.0)):
        """Base rotation sending local d3 onto `direction` (lab frame)."""
        d3 = np.asarray(direction, float); d3 = d3 / np.linalg.norm(d3)
        tmp = np.array([0., 0., 1.])
        if abs(tmp @ d3) > 0.9:
            tmp = np.array([1., 0., 0.])
        d1 = np.cross(tmp, d3); d1 /= np.linalg.norm(d1)
        d2 = np.cross(d3, d1)
        return torch.tensor(np.stack([d1, d2, d3], axis=-1),
                            dtype=self.dtype, device=self.device)[None]

    def domain_load(self, R, r, eta, dom):
        g_eff = dom["g_eff"]                      
        om = dom["omega"]                          
        omd = dom["omega_dot"]                     
        a_cen = -torch.cross(om[:, None].expand_as(r),
                             torch.cross(om[:, None].expand_as(r), r, dim=-1), dim=-1)
        a_eul = -torch.cross(omd[:, None].expand_as(r), r, dim=-1)
        # nodal linear velocity in the base frame: v = R * eta_linear
        v = torch.einsum("bnij,bnj->bni", R, eta[..., :3])
        a_cor = -2.0 * torch.cross(om[:, None].expand_as(v), v, dim=-1)
        a_tot = g_eff[:, None] + a_cen + a_eul + a_cor      # (B,n+1,3)

        f = self.rhoA * torch.einsum("bnij,bnj->bni", R.transpose(-1, -2), a_tot)
        pay = dom["payload"]                               # (B,)
        if pay is not None:
            trib = self.delta / 2.0
            f = f.clone()
            f[:, -1] = f[:, -1] + (pay / trib)[:, None] * torch.einsum(
                "bij,bj->bi", R[:, -1].transpose(-1, -2), a_tot[:, -1])
        return torch.cat([f, torch.zeros_like(f)], dim=-1)

    
    AERO_CD_D = 2 * 5.8 / (1.225 * 15.0 ** 2 * 0.75)
    AERO_RHO = 1.225

    def aero_load(self, R, eta, v_inf, cd_d=None, rho=None):
  
        cd_d = self.AERO_CD_D if cd_d is None else cd_d
        rho = self.AERO_RHO if rho is None else rho
        # node velocity, local -> base frame
        v_node = torch.einsum("bnij,bnj->bni", R, eta[..., :3])
        v_rel = v_inf[:, None] - v_node                      
        t_hat = R[..., :, 2]                                 
        v_perp = v_rel - (v_rel * t_hat).sum(-1, keepdim=True) * t_hat
        f_lab = 0.5 * rho * cd_d * v_perp.norm(dim=-1, keepdim=True) * v_perp
        f = torch.einsum("bnij,bnj->bni", R.transpose(-1, -2), f_lab)
        return torch.cat([f, torch.zeros_like(f)], dim=-1)

    def rhs(self, y, rest_xi=None, ext=None, R0=None, dom=None, v_inf=None):
       
        B = y.shape[0]
        n, d = self.n, self.delta
        eta, w_in = self.unpack(y)
        xi0 = self.xi0 if rest_xi is None else self.xi0 + rest_xi
    
        w = torch.cat([w_in, torch.zeros(B, 1, 6, dtype=y.dtype, device=y.device)], 1)
        xi = self.C * w + xi0

        R, r = self.frames(xi, R0=R0)
        zeta = (self.gravity_load(R) if dom is None
                else self.domain_load(R, r, eta, dom))
        
        vi = v_inf
        if vi is None and dom is not None:
            vi = dom.get("v_inf")
        if vi is not None:
            zeta = zeta + self.aero_load(R, eta, vi)
        if ext is not None:
            zeta = zeta + ext

        etam = 0.5 * (eta[:, :-1] + eta[:, 1:])
        wm = 0.5 * (w[:, :-1] + w[:, 1:])
        xim = 0.5 * (xi[:, :-1] + xi[:, 1:])
        zm = 0.5 * (zeta[:, :-1] + zeta[:, 1:])

        a = (eta[:, 1:] - eta[:, :-1]) / d + ad(xim, etam)     # = C (dw_i+dw_i+1)/2
        wdot = torch.zeros(B, n + 1, 6, dtype=y.dtype, device=y.device)
        cur = torch.zeros(B, 6, dtype=y.dtype, device=y.device)
        cols = [None] * (n + 1)
        cols[n] = cur
        for i in range(n - 1, -1, -1):
            cur = 2.0 * a[:, i] / self.C - cur
            cols[i] = cur
        wdot = torch.stack(cols, 1)

    
        if self.Dtau:
            w_eff = w + self.Dtau * wdot
            wm_eff = 0.5 * (w_eff[:, :-1] + w_eff[:, 1:])
        else:
            w_eff, wm_eff = w, wm

        b = ((w_eff[:, 1:] - w_eff[:, :-1]) / d - adT(xim, wm_eff)
             + adT(etam, 0.5 * (self.Mnode[:-1] + self.Mnode[1:]) * etam) + zm)               
        Mn = self.Mnode[None].expand(B, -1, -1)
        if dom is not None and dom["payload"] is not None:
            Mn = Mn.clone()
            trib = self.delta / 2.0
            Mn[:, -1, :3] = self.Mv[None, :3] + (dom["payload"] / trib)[:, None]
        cur = torch.zeros(B, 6, dtype=y.dtype, device=y.device)
        cole = [cur]
        for i in range(n):
            cur = (2.0 * b[:, i] - Mn[:, i] * cur) / Mn[:, i + 1]
            cole.append(cur)
        etadot = torch.stack(cole, 1)

        return torch.cat([etadot[:, 1:].reshape(B, -1),
                          wdot[:, :n].reshape(B, -1)], dim=1)

    def pack(self, eta, w):
        B = eta.shape[0]
        return torch.cat([eta[:, 1:].reshape(B, -1), w[:, :self.n].reshape(B, -1)], 1)

    def static(self, rest_xi=None, tip_force=None, iters=400, relax=0.25, R0=None):
        B = 1
        kw = dict(dtype=self.dtype, device=self.device)
        w = torch.zeros(B, self.n + 1, 6, **kw)
        xi0 = self.xi0 if rest_xi is None else self.xi0 + rest_xi
        for _ in range(iters):
            xi = self.C * w + xi0
            R, r = self.frames(xi, R0=R0)
            zeta = self.gravity_load(R)
            wt = torch.zeros(B, 6, **kw)
            if self.payload:
                fl = self.payload * self.g
                wt = torch.cat([torch.einsum("bij,j->bi",
                                             R[:, -1].transpose(-1, -2), fl),
                                torch.zeros(B, 3, **kw)], -1)
            if tip_force is not None:
                wt = wt + torch.cat([torch.einsum("bij,j->bi",
                                                  R[:, -1].transpose(-1, -2),
                                                  tip_force),
                                     torch.zeros(B, 3, **kw)], -1)
            new = [None] * (self.n + 1)
            new[self.n] = wt
            cur = wt
            for i in range(self.n - 1, -1, -1):
                xm = 0.5 * (xi[:, i] + xi[:, i + 1])
                zm = 0.5 * (zeta[:, i] + zeta[:, i + 1])
                # implicit midpoint in w: solve cur_i from the midpoint rule
                wmid = cur
                for _k in range(3):
                    wmid = 0.5 * (cur + (cur - self.delta * (adT(xm, wmid) - zm)))
                cur = cur - self.delta * (adT(xm, wmid) - zm)
                new[i] = cur
            wn = torch.stack(new, 1)
            w = (1 - relax) * w + relax * wn
        xi = self.C * w + xi0
        R, r = self.frames(xi, R0=R0)
        return w, xi, R, r
