import argparse, json, os, sys, time
sys.path.insert(0, os.environ.get('ARM_PY', '.'))
import numpy as np, torch
torch.set_default_dtype(torch.float64)
from scipy.stats import wilcoxon
import arm_params as AP
from ts_study import make, u_to_rest_xi
import flight_envelope as FE
from train_flight_pinn import DomainPINN

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='ddpinn_flight_ms.pt')
ap.add_argument('--n', type=int, default=8, help='goal pairs per mission')
ap.add_argument('--T', type=float, default=6.0)
ap.add_argument('--switch', type=float, default=3.0)
ap.add_argument('--seed', type=int, default=21)
ap.add_argument('--out', default='closed_loop.json')
a = ap.parse_args()

KM = AP.KAP_MAX; TS = 0.02; K = 20; LIM = 0.05 * KM
rod = make(AP.PAYLOAD); R0 = rod.base_R()
lib = np.load(os.path.join(os.environ.get('ARM_PY', '.'), 'states500.npz'))
plant = FE.BatchPlant(rod, R0, u_to_rest_xi, lib['half'])
ck = torch.load(a.model, weights_only=False)
net = DomainPINN(); net.load_state_dict(ck['sd']); net.eval()
for p_ in net.parameters(): p_.requires_grad_(False)
mid, half = torch.as_tensor(ck['mid']), torch.as_tensor(ck['half'])
lo, span = torch.as_tensor(ck['lo']), torch.as_tensor(np.maximum(ck['hi'] - ck['lo'], 1e-9))
G = 9.81; d2r = np.pi / 180

def tips(xs, us):
    B = xs.shape[0]; _e, w_in = rod.unpack(xs)
    w = torch.cat([w_in, torch.zeros(B, 1, 6)], 1)
    return rod.frames(rod.C * w + rod.xi0 + u_to_rest_xi(us, rod), R0=R0)[1][:, -1]

def pcc_q(xs, us):
    B = xs.shape[0]; _e, w_in = rod.unpack(xs)
    w = torch.cat([w_in, torch.zeros(B, 1, 6)], 1)
    xi = rod.C * w + rod.xi0
    edges = np.linspace(0, rod.n + 1, AP.N_SEC + 1).astype(int)
    q = []
    for j in range(AP.N_SEC):
        q += [xi[:, edges[j]:edges[j + 1], 3].mean(1), xi[:, edges[j]:edges[j + 1], 4].mean(1)]
    return torch.stack(q, -1) + us

# missions
def smooth(s): s = np.clip(s, 0, 1); return s * s * (3 - 2 * s)
def dsmooth(s, dur): return np.where((s > 0) & (s < 1), 6 * s * (1 - s) / dur, 0.0)

def mission(name, t):
    """flight condition (13,) at time t, plus body rate and angular acceleration"""
    if name == 'hover_gusts':
        f1, f2 = 0.4, 0.3
        roll = 6 * d2r * np.sin(2 * np.pi * f1 * t); pitch = 5 * d2r * np.sin(2 * np.pi * f2 * t + 1)
        droll = 6 * d2r * 2 * np.pi * f1 * np.cos(2 * np.pi * f1 * t); dpitch = 5 * d2r * 2 * np.pi * f2 * np.cos(2 * np.pi * f2 * t + 1)
        ddroll = -6 * d2r * (2 * np.pi * f1) ** 2 * np.sin(2 * np.pi * f1 * t); ddpitch = -5 * d2r * (2 * np.pi * f2) ** 2 * np.sin(2 * np.pi * f2 * t + 1)
        acc = np.array([1.0 * np.sin(2 * np.pi * 0.5 * t), 0.8 * np.sin(2 * np.pi * 0.7 * t), 1.2 * np.sin(2 * np.pi * 0.6 * t)])
        gust = 3.0 * (smooth((t - 1.5) / 0.3) - smooth((t - 3.5) / 0.3))
        g = FE._g_body(roll, pitch) - acc
        v = np.array([0.0, -gust, 0.0]) + np.array([-1.0, 0.5, 0.0])
        w = np.array([droll, dpitch, 0.0]); wd = np.array([ddroll, ddpitch, 0.0])
    elif name == 'transition':
        s = (t - 0.5) / 5.0
        V = 12 * smooth(s); dV = 12 * dsmooth(s, 5.0)
        aoa = (25 - 21 * smooth(s)) * d2r
        pitch = 8 * d2r * smooth(s); dpitch = 8 * d2r * dsmooth(s, 5.0)
        ddpitch = 8 * d2r * (6 * (1 - 2 * s) / 25.0 if 0 < s < 1 else 0.0)
        g = FE._g_body(0.0, pitch) - np.array([dV, 0.0, 0.0])
        v = FE._freestream(V, aoa, 0.0)
        w = np.array([0.0, dpitch, 0.0]); wd = np.array([0.0, ddpitch, 0.0])
    elif name == 'cruise_turn':
        s = (t - 1.0) / 1.5; s2 = (t - 3.5) / 1.5
        n = 1.0 + 0.5 * (smooth(s) - smooth(s2))
        dn = 0.5 * (dsmooth(s, 1.5) - dsmooth(s2, 1.5))
        bank = np.arccos(1.0 / n); Om = G * np.tan(bank) / 18.0
        dbank = dn / (n * np.sqrt(max(n * n - 1, 1e-9)))
        dOm = G / 18.0 * dbank / np.cos(bank) ** 2
        g = FE._g_body(0.0, 3 * d2r, n)
        v = FE._freestream(18.0, 4 * d2r, 0.0)
        w = np.array([dbank, np.sin(bank) * Om, np.cos(bank) * Om])
        wd = np.array([0.0, np.sin(bank) * dOm, np.cos(bank) * dOm])
    else:
        raise ValueError(name)
    return np.concatenate([[2.25], g, v, w, wd])

MISSIONS = ['hover_gusts', 'transition', 'cruise_turn']
CTRL = ['hold', 'pcc', 'mpc_hover', 'mpc_flight', 'mpc_noisy', 'mpc_lp', 'mpc_lp_noisy']
TAU_LP = 0.5          # s, low-pass on the measured flight condition for the *_lp controllers

#batched MPC
def roll_cost(x0, U, dn, aim, up):
    xs = x0; J = 0.0
    for k in range(1, K + 1):
        dd, _ = net((xs - mid) / half, U / KM, dn, TS)
        xs = xs + dd * half
        if k % 4 == 0:
            e = ((tips(xs, U) - aim) ** 2).sum(-1)
            J = J + e + (2 * e if k == K else 0)
    return J + 0.01 * (((U - up) / KM) ** 2).sum(-1)

def project(U, up):
    s = U - up; n = s.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    U = torch.where(n > LIM, up + s * (LIM / n), U)
    return U.clamp(-KM, KM)

def mpc(x0, up, dvec, aim, n_iter=2):
    dn = 2 * (dvec - lo) / span - 1
    U = up.clone()
    for _ in range(n_iter):
        Ug = U.clone().requires_grad_(True)
        J = roll_cost(x0, Ug, dn, aim, up)
        g, = torch.autograd.grad(J.sum(), Ug)
        gn = g.norm(dim=-1, keepdim=True)
        dirn = torch.where(gn > 1e-15, -g / gn.clamp_min(1e-15), torch.zeros_like(g))
        with torch.no_grad():
            al = torch.tensor([0.0, 0.25, 0.5, 1.0])
            Uc = project(U[:, None] + al[None, :, None] * LIM * dirn[:, None], up[:, None])   # (N,4,6)
            N = U.shape[0]
            Jc = roll_cost(x0.repeat_interleave(4, 0), Uc.reshape(-1, 6), dn.repeat_interleave(4, 0),
                           aim.repeat_interleave(4, 0), up.repeat_interleave(4, 0)).reshape(N, 4)
            Jc = torch.where(torch.isfinite(Jc), Jc, torch.full_like(Jc, float('inf')))
            U = Uc[torch.arange(N), Jc.argmin(1)]
    return U.detach()

#setup
rng = np.random.default_rng(a.seed)
nm, nc, nr = len(MISSIONS), len(CTRL), a.n
B = nm * nc * nr
mi = np.repeat(np.arange(nm), nc * nr); ci = np.tile(np.repeat(np.arange(nc), nr), nm); ri = np.tile(np.arange(nr), nm * nc)
u1 = (rng.random((nr, 6)) * 2 - 1) * 0.6 * KM; u2 = (rng.random((nr, 6)) * 2 - 1) * 0.6 * KM
noise_scale = np.array([0.1, 0.3, 0.3, 0.3, 1, 1, 1, 0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
bias = rng.normal(size=(nr, 13)) * noise_scale
t0 = time.time()
d1g = FE.to_dom(FE.hover_1g(2 * nr))
goal_x = plant.settle(torch.zeros(2 * nr, 72), torch.as_tensor(np.concatenate([u1, u2])), d1g, n_steps=150)
goal_tip = tips(goal_x, torch.as_tensor(np.concatenate([u1, u2])))
goal_q = pcc_q(goal_x, torch.as_tensor(np.concatenate([u1, u2])))
print(f'goals settled ({time.time()-t0:.0f} s); goal-pair tip distance median '
      f'{float((goal_tip[:nr] - goal_tip[nr:]).norm(dim=1).median())*100:.1f} cm', flush=True)
x = goal_x[ri].clone()                                        
u = torch.as_tensor(u1[ri]).clone()
dint = torch.zeros(B, 3)
Dlp = None
nT = int(round(a.T / TS)); kswitch = int(round(a.switch / TS))
E = np.zeros((nT, B)); Tip = np.zeros((nT, B, 3)); Ulog = np.zeros((nT, B, 6))
ms = {c: [] for c in CTRL}

for k in range(nT):
    t = k * TS
    second = k >= kswitch
    gi = torch.as_tensor(ri + (nr if second else 0))
    gt, gq = goal_tip[gi], goal_q[gi]
    if k == kswitch: dint.zero_()
    D = np.stack([mission(MISSIONS[m], t) for m in range(nm)])[mi]            
    Dmeas_n = D + bias[ri]
    if Dlp is None: Dlp, Dlpn = D.copy(), Dmeas_n.copy()
    al_lp = TS / (TAU_LP + TS)
    Dlp = Dlp + al_lp * (D - Dlp); Dlpn = Dlpn + al_lp * (Dmeas_n - Dlpn)
    tip_now = tips(x, u)
    E[k] = (tip_now - gt).norm(dim=1).numpy() * 1000; Tip[k] = tip_now.numpy(); Ulog[k] = u.numpy()
    unew = u.clone()
    for c, cname in enumerate(CTRL):
        sel = torch.as_tensor(ci == c)
        if cname == 'hold':
            unew[sel] = project(torch.as_tensor((u2 if second else u1)[ri[ci == c]]), u[sel])
        elif cname == 'pcc':
            unew[sel] = project(u[sel] + 0.3 * (gq[sel] - pcc_q(x[sel], u[sel])), u[sel])
        else:
            dint[sel] = (dint[sel] + 0.15 * (tip_now[sel] - gt[sel])).clamp(-0.15, 0.15)
            aim = gt[sel] - dint[sel]
            if cname == 'mpc_hover':
                dm = torch.as_tensor(FE.hover_1g(int(sel.sum())))
            elif cname == 'mpc_flight':
                dm = torch.as_tensor(D[ci == c])
            elif cname == 'mpc_noisy':
                dm = torch.as_tensor(D[ci == c] + bias[ri[ci == c]])
            elif cname == 'mpc_lp':
                dm = torch.as_tensor(Dlp[ci == c])
            else:
                dm = torch.as_tensor(Dlpn[ci == c])
            tc = time.perf_counter()
            unew[sel] = mpc(x[sel], u[sel], dm, aim)
            ms[cname].append((time.perf_counter() - tc) * 1000 / int(sel.sum()))
    u = unew
    x = plant.step(x, u, FE.to_dom(D))
    bad = ~torch.isfinite(x).all(1)
    if bad.any():
        x[bad] = goal_x[ri[bad.numpy()]]; E[k:, bad.numpy()] = np.nan
    if k % 50 == 0:
        print(f'  t = {t:4.1f} s ({time.time()-t0:.0f} s wall)', flush=True)

#report
win = {'all': (0.2, a.T), 'hold': (0.2, a.switch), 'after_switch': (a.switch, a.T)}
out = {'missions': {}, 'controllers': CTRL, 'n_goal_pairs': nr, 'mpc_ms_per_instance': {c: float(np.mean(v)) for c, v in ms.items() if v}}
tt = np.arange(nT) * TS
print(f"\n{'mission':<12} {'controller':<11} {'RMS all':>8} {'hold':>7} {'switch':>7} {'max':>7}   (tip error, mm; median over {nr} goal pairs)")
for m, mn in enumerate(MISSIONS):
    out['missions'][mn] = {}
    for c, cn in enumerate(CTRL):
        cols = np.where((mi == m) & (ci == c))[0]
        row = {}
        for wn, (w0, w1) in win.items():
            ix = (tt >= w0) & (tt < w1)
            row[wn] = np.sqrt(np.nanmean(E[ix][:, cols] ** 2, axis=0))
        row['max'] = np.nanmax(E[(tt >= 0.2)][:, cols], axis=0)
        out['missions'][mn][cn] = {k2: [float(v) for v in vv] for k2, vv in row.items()}
        print(f"{mn:<12} {cn:<11} {np.median(row['all']):8.1f} {np.median(row['hold']):7.1f} "
              f"{np.median(row['after_switch']):7.1f} {np.median(row['max']):7.1f}")
print('\npaired one-sided Wilcoxon on RMS tip error over all missions (n = %d runs):' % (nm * nr))
allv = {cn: np.concatenate([out['missions'][mn][cn]['all'] for mn in MISSIONS]) for cn in CTRL}
out['tests'] = {}
for base in ['pcc', 'mpc_hover', 'hold']:
    for cand in ['mpc_flight', 'mpc_noisy', 'mpc_lp', 'mpc_lp_noisy']:
        p = wilcoxon(allv[cand], allv[base], alternative='less').pvalue
        wins = int((allv[cand] < allv[base]).sum())
        out['tests'][f'{cand}_vs_{base}'] = {'p': float(p), 'wins': wins, 'n': int(len(allv[cand])),
                                             'median_ratio': float(np.median(allv[cand] / allv[base]))}
        print(f'  {cand:<10} vs {base:<9}: lower in {wins}/{len(allv[cand])} runs, median ratio '
              f'{np.median(allv[cand] / allv[base]):.2f}, p = {p:.1e}')
print('MPC decision time per instance (ms, batched, this machine):', {k: round(v, 1) for k, v in out['mpc_ms_per_instance'].items()})
json.dump(out, open(a.out, 'w'), indent=1)
np.savez(a.out.replace('.json', '_log.npz'), E=E, Tip=Tip, U=Ulog, mi=mi, ci=ci, ri=ri, t=tt,
         goal_tip=goal_tip.numpy())
print('saved', a.out, f'({time.time()-t0:.0f} s)')
