import argparse, sys, time
sys.path.insert(0, __import__('os').environ.get('ARM_PY', '.')) 
import numpy as np, torch
torch.set_default_dtype(torch.float64)
import arm_params as AP
from ts_study import make, u_to_rest_xi
import flight_envelope as FE
from train_flight_pinn import DomainPINN

ap = argparse.ArgumentParser()
ap.add_argument('--init', default='ddpinn_flight.pt')
ap.add_argument('--data', default='flight_traj.npz')
ap.add_argument('--out', default='ddpinn_flight_ms.pt')
ap.add_argument('--schedule', default='5:1500,10:1500,20:4000', help='H:steps,...')
ap.add_argument('--batch', type=int, default=64)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--w-tip', type=float, default=1.0, help='weight of tip error, per (1 cm)^2')
ap.add_argument('--w-phys', type=float, default=3e-4)
a = ap.parse_args()

rod = make(AP.PAYLOAD); R0 = rod.base_R()
d = np.load(a.data)
X, U, D = torch.as_tensor(d['X']), torch.as_tensor(d['U']), torch.as_tensor(d['D'])
N, T1 = X.shape[0], X.shape[1]
ck = torch.load(a.init, weights_only=False)
net = DomainPINN(); net.load_state_dict(ck['sd'])
mid, half = torch.as_tensor(ck['mid']), torch.as_tensor(ck['half'])
lo, span = torch.as_tensor(ck['lo']), torch.as_tensor(np.maximum(ck['hi'] - ck['lo'], 1e-9))
nd = lambda dd: 2 * (dd - lo) / span - 1
# same held-out trajectories as train_flight_pinn.py
val_t = np.random.default_rng(0).permutation(N)[:max(3, int(0.05 * N))]
tr_t = np.setdiff1d(np.arange(N), val_t)

def tips(xs, us):
    B = xs.shape[0]; _e, w_in = rod.unpack(xs)
    w = torch.cat([w_in, torch.zeros(B, 1, 6)], 1)
    return rod.frames(rod.C * w + rod.xi0 + u_to_rest_xi(us, rod), R0=R0)[1][:, -1]

def step(xs, u, dd):
    dn_, ddn = net((xs - mid) / half, u / AP.KAP_MAX, nd(dd), 0.02)
    return xs + dn_ * half, ddn

def val_score(H=20):
    i = np.repeat(val_t, 9); k = np.tile(np.arange(1, 181, 20), len(val_t))
    with torch.no_grad():
        xs = X[i, k]
        for j in range(H):
            xs, _ = step(xs, U[i, k + j], D[i, k + j])
        e = (tips(xs, U[i, k + H - 1]) - tips(X[i, k + H], U[i, k + H - 1])).norm(dim=1) * 1000
    return float(e.median()), float(e.mean())

opt = torch.optim.Adam(net.parameters(), lr=a.lr)
fscale = None
best, hist = val_score(), []
print(f'start: 400 ms rollout tip error on held-out trajectories, median {best[0]:.1f} mm, mean {best[1]:.1f} mm', flush=True)
best = best[0]
torch.save({**ck, 'sd': net.state_dict(), 'ms_val_median_mm': best}, a.out)
g = np.random.default_rng(5); t0 = time.time(); gstep = 0
for stage in a.schedule.split(','):
    H, n_steps = (int(z) for z in stage.split(':'))
    for s in range(n_steps):
        gstep += 1
        i = torch.as_tensor(g.choice(tr_t, a.batch)); k = torch.as_tensor(g.integers(0, T1 - H, a.batch))
        xs = X[i, k]; ls = 0.0; lt = 0.0
        for j in range(H):
            u = U[i, k + j]; dd = D[i, k + j]
            xn, ddn = step(xs, u, dd)
            if j == 0:
                f = rod.rhs(xn, rest_xi=u_to_rest_xi(u, rod), R0=R0, dom=FE.to_dom(dd))
                if fscale is None:
                    fscale = f.detach().abs().quantile(0.95, dim=0).clamp_min(1e-6)
                lp = ((f - ddn * half) / fscale).pow(2).mean()
            xt = X[i, k + j + 1]
            ls = ls + ((xn - xt) / half).pow(2).mean()
            if (j + 1) % 4 == 0 or j == H - 1:
                lt = lt + ((tips(xn, u) - tips(xt, u)) / 0.01).pow(2).sum(1).mean()
            xs = xn
        loss = 3000 * ls / H + a.w_tip * lt + a.w_phys * 3000 * lp
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if gstep % 250 == 0:
            vm, vmean = val_score()
            hist.append((gstep, H, loss.item(), vm, vmean))
            tag = ''
            if vm < best:
                best = vm; tag = '  * best'
                torch.save({**ck, 'sd': net.state_dict(), 'ms_val_median_mm': best, 'ms_hist': hist}, a.out)
            print(f'step {gstep:5d}  H {H:2d}  loss {loss.item():.3e}  val 400 ms tip: median {vm:6.1f} mm, mean {vmean:6.1f} mm  ({time.time()-t0:.0f} s){tag}', flush=True)
print(f'best held-out median 400 ms tip error {best:.1f} mm -> {a.out}')
