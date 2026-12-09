import argparse, sys, time
sys.path.insert(0, __import__('os').environ.get('ARM_PY', '.'))  
import numpy as np, torch
torch.set_default_dtype(torch.float64)
import arm_params as AP
from ts_study import make, u_to_rest_xi
import flight_envelope as FE

ap = argparse.ArgumentParser()
ap.add_argument('--n-traj', type=int, default=1536)
ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--t-end', type=float, default=4.0)
ap.add_argument('--cap', type=float, default=1000.0,
                help='absolute bound on any state; the payload makes forces of tens of N and moments of tens of N m legitimate')
ap.add_argument('--seed', type=int, default=11)
ap.add_argument('--library', default=__import__('os').path.join(__import__('os').environ.get('ARM_PY', '.'), 'states500.npz'))
ap.add_argument('--out', default='flight_traj.npz')
a = ap.parse_args()

rod = make(AP.PAYLOAD); R0 = rod.base_R()
lib = np.load(a.library); LX = lib['X']
plant = FE.BatchPlant(rod, R0, u_to_rest_xi, lib['half'])
cap = a.cap
T = int(round(a.t_end / 0.02))
U0, U1 = 50, 100           
D0, D1 = 125, 150          
rng = np.random.default_rng(a.seed)

Xs, Us, Ds, Rg, Ln, On = [], [], [], [], [], []
t0 = time.time()
for b0 in range(0, a.n_traj, a.batch):
    B = min(a.batch, a.n_traj - b0)
    reg = np.arange(b0, b0 + B) % 3
    d1 = np.concatenate([FE.sample(FE.REGIMES[r], 1, rng) for r in reg])
    nxt = np.where(rng.random(B) < 0.5, reg, np.minimum(reg + 1, 2))
    d2 = np.concatenate([FE.sample(FE.REGIMES[r], 1, rng) for r in nxt])
    switch = rng.random(B) < 0.5
    d2[~switch] = d1[~switch]
    d2[:, 0] = d1[:, 0]                     
    u1 = (rng.random((B, 6)) * 2 - 1) * AP.KAP_MAX
    u2 = (rng.random((B, 6)) * 2 - 1) * AP.KAP_MAX
    onset = rng.random(B) < 0.5
    d0 = d1.copy(); d0[onset] = FE.hover_1g(int(onset.sum())); d0[:, 0] = d1[:, 0]   
    x = plant.settle(torch.zeros(B, 72), torch.as_tensor(u1), FE.to_dom(d0)).numpy()
    X = np.zeros((B, T + 1, 72)); U = np.zeros((B, T, 6)); D = np.zeros((B, T, 13))
    X[:, 0] = x; L = np.full(B, T); alive = np.ones(B, bool)
    xt = torch.as_tensor(x)
    for k in range(T):
        fu = min(1.0, max(0.0, (k - U0) / (U1 - U0)))
        fd = min(1.0, max(0.0, (k - D0) / (D1 - D0)))
        uk = u1 + fu * (u2 - u1); dk = d1 + fd * (d2 - d1)
        U[:, k] = uk; D[:, k] = dk
        xn = plant.step(xt, torch.as_tensor(uk), FE.to_dom(dk))
        bad = ~torch.isfinite(xn).all(1) | (xn.abs().max(1).values > cap)
        newly = bad.numpy() & alive
        L[newly] = k; alive &= ~bad.numpy()
        xn[bad] = torch.as_tensor(LX[0])              
        xt = xn; X[:, k + 1] = xn.numpy()
    Xs.append(X); Us.append(U); Ds.append(D); Rg.append(reg); Ln.append(L); On.append(onset)
    done = b0 + B
    print(f'  {done}/{a.n_traj} trajectories, {int((L < T).sum())} cut in this batch, '
          f'{time.time() - t0:.0f} s', flush=True)

X = np.concatenate(Xs); U = np.concatenate(Us); D = np.concatenate(Ds)
R = np.concatenate(Rg); L = np.concatenate(Ln)
np.savez(a.out, X=X, U=U, D=D, regime=R, length=L, onset=np.concatenate(On), ts=0.02, kap_max=AP.KAP_MAX)
print(f'saved {a.out}: {len(X)} trajectories, {int(L.sum())} valid steps, '
      f'{int((L < T).sum())} cut early')
