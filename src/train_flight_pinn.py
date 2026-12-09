import argparse, os, sys, time
sys.path.insert(0, __import__('os').environ.get('ARM_PY', '.')) 
import numpy as np, torch
import torch.nn as nn
torch.set_default_dtype(torch.float64)
import arm_params as AP
from ts_study import make, u_to_rest_xi
import flight_envelope as FE

TS = 0.02


class DomainPINN(nn.Module):

    def __init__(self, n_x=72, n_u=6, n_d=13, n_hidden=281, n_a=23):
        super().__init__()
        self.n_x, self.n_a = n_x, n_a
        self.net = nn.Sequential(nn.Linear(n_x + n_u + n_d, n_hidden), nn.Tanh(),
                                 nn.Linear(n_hidden, 4 * n_x * n_a))
        with torch.no_grad():
            self.net[-1].weight *= 0.01
            self.net[-1].bias *= 0.01

    def forward(self, x0n, u0, dn_, t):
        a = self.net(torch.cat([x0n, u0, dn_], -1)).reshape(-1, 4, self.n_x, self.n_a)
        a1, a2, a3 = a[:, 0], a[:, 1], a[:, 2]
        a4 = torch.nn.functional.softplus(a[:, 3])
        s, c = torch.sin(a2 * t + a3), torch.cos(a2 * t + a3)
        ex = torch.exp(-a4 * t)
        return ((a1 * (s * ex - torch.sin(a3))).sum(-1),
                (a1 * ex * (a2 * c - a4 * s)).sum(-1))


def pairs(path):
    d = np.load(path)
    X, U, D, L = d['X'], d['U'], d['D'], d['length']
    ii, kk = [], []
    for i in range(len(X)):
        n = int(L[i]); ii += [i] * n; kk += list(range(n))
    ii, kk = np.array(ii), np.array(kk)
    return (X[ii, kk], U[ii, kk], D[ii, kk], X[ii, kk + 1], ii, d['regime'][ii])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='flight_traj.npz')
    ap.add_argument('--out', default='ddpinn_flight.pt')
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lam', type=float, default=300.0)
    ap.add_argument('--lr', type=float, default=6.88e-4)
    ap.add_argument('--val-frac', type=float, default=0.05)
    a = ap.parse_args()

    rod = make(AP.PAYLOAD); R0 = rod.base_R()
    x0, u, dv, xn, tid, reg = pairs(a.data)
    n_tr = int(tid.max()) + 1
    val_t = np.random.default_rng(0).permutation(n_tr)[:max(3, int(a.val_frac * n_tr))]
    vmask = np.isin(tid, val_t)
    allx = np.concatenate([x0, xn])
    mid = 0.5 * (allx.max(0) + allx.min(0)); half = 0.5 * (allx.max(0) - allx.min(0))
    half[half < 1e-9] = 1.0
    lo, hi = FE.bounds()
    lo = np.minimum(lo, dv.min(0)); hi = np.maximum(hi, dv.max(0))
    span = np.maximum(hi - lo, 1e-9)

    T = lambda z: torch.as_tensor(z)
    X0, Uu, Dv, XN = T(x0[~vmask]), T(u[~vmask]), T(dv[~vmask]), T(xn[~vmask])
    V = [T(z[vmask]) for z in (x0, u, dv, xn)]
    mid_t, half_t, lo_t, span_t = T(mid), T(half), T(lo), T(span)
    nd = lambda d: 2.0 * (d - lo_t) / span_t - 1.0
    print(f'pairs: {len(X0)} train, {len(V[0])} validation ({len(val_t)} held-out trajectories)')

    with torch.no_grad():
        idx = torch.randperm(len(X0))[:4096]
        F = torch.cat([rod.rhs(X0[idx[i:i + 512]], rest_xi=u_to_rest_xi(Uu[idx[i:i + 512]], rod), R0=R0,
                               dom=FE.to_dom(Dv[idx[i:i + 512]])) for i in range(0, 4096, 512)])
        fscale = F.abs().quantile(0.95, dim=0).clamp_min(1e-6)

    net = DomainPINN()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6, min_lr=1e-6)
    start, hist = 1, []
    ck = a.out + '.ckpt'
    if os.path.exists(ck):
        c = torch.load(ck, weights_only=False)
        net.load_state_dict(c['sd']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
        start, hist = c['step'] + 1, c['hist']
        print(f'resumed at step {start}')

    def val():
        with torch.no_grad():
            r, s = [], []
            for i in range(0, len(V[0]), 2048):
                xa, ua, da, xb = (v[i:i + 2048] for v in V)
                dn_, _ = net((xa - mid_t) / half_t, ua / AP.KAP_MAX, nd(da), TS)
                p = xa + dn_ * half_t
                r.append(((p - xb) ** 2).sum()); s.append(((xb) ** 2).sum())
            e = torch.stack(r).sum(); ref = torch.stack(s).sum()
            mv = ((V[3] - V[0]) ** 2).sum()
            return float((e / ref).sqrt()), float((e / mv).sqrt())

    g = torch.Generator().manual_seed(1)
    t0 = time.time(); run = []
    print(f"{'step':>6} {'total':>11} {'phys':>11} {'data':>11} {'lr':>9} {'val rel':>8} {'val step':>9} {'s':>6}")
    for step in range(start, a.steps + 1):
        j = torch.randint(0, len(X0), (a.batch,), generator=g)
        xa, ua, da, xb = X0[j], Uu[j], Dv[j], XN[j]
        dn_, ddn = net((xa - mid_t) / half_t, ua / AP.KAP_MAX, nd(da), TS)
        xh = xa + dn_ * half_t
        f = rod.rhs(xh, rest_xi=u_to_rest_xi(ua, rod), R0=R0, dom=FE.to_dom(da))
        lp = ((f - ddn * half_t) / fscale).pow(2).mean()
        ld = ((xh - xb) / half_t).pow(2).mean()
        loss = lp + a.lam * ld
        if not torch.isfinite(loss):
            raise RuntimeError(f'non-finite loss at step {step}')
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); run.append(loss.item())
        if step % 200 == 0:
            sched.step(float(np.mean(run))); run = []
        if step % 1000 == 0 or step == start:
            vr, vs = val()
            hist.append((step, loss.item(), lp.item(), ld.item(), vr, vs))
            print(f'{step:6d} {loss.item():11.4e} {lp.item():11.4e} {ld.item():11.4e} '
                  f"{opt.param_groups[0]['lr']:9.2e} {100*vr:7.2f}% {100*vs:8.1f}% {time.time()-t0:6.0f}", flush=True)
            torch.save({'sd': net.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'step': step, 'hist': hist}, ck)
    torch.save({'sd': net.state_dict(), 'mid': mid, 'half': half, 'lo': lo, 'hi': hi,
                'n_x': 72, 'n_u': 6, 'n_d': 13, 'ts': TS, 'kap_max': AP.KAP_MAX,
                'domain_order': 'payload, g_eff(3), v_inf(3), omega(3), omega_dot(3); base frame',
                'hist': hist, 'lam': a.lam}, a.out)
    print(f'saved {a.out}')


if __name__ == '__main__':
    main()
