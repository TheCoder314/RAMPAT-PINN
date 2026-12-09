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
ap.add_argument('--n', type=int, default=8)
ap.add_argument('--T', type=float, default=6.0)
ap.add_argument('--switch', type=float, default=3.0)
ap.add_argument('--seed', type=int, default=21)
ap.add_argument('--qmul', type=float, default=10.0, help='UKF process noise x Licher values')
ap.add_argument('--missions', default='hover_gusts,hover_fastgust,transition,cruise_turn')
ap.add_argument('--ctrl', default='pcc_open,pcc_imu,mpc_hover_ukf,mpc_flight_ukf')
ap.add_argument('--out', default='closed_loop_est2.json')
ap.add_argument('--ukf-rank', type=int, default=0, help='0 = full UKF (145 sigma points); k = reduced-rank UKF with 2k+1')
ap.add_argument('--payload', type=float, default=2.25, help='payload at the tip, kg')
ap.add_argument('--save-shapes', action='store_true', help='log the full arm shape every step (for rendering)')
a = ap.parse_args()

src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'closed_loop_flight.py')).read()
seg = src[src.index('KM = AP.KAP_MAX'):src.index('setup')]
exec(seg, globals())

d2r = np.pi / 180
_mission_base = mission
def mission(name, t):
    if name != 'hover_fastgust':
        return _mission_base(name, t)
    A1, f1, A2, f2 = 1.5 * d2r, 1.2, 0.5 * d2r, 2.2
    w1, w2 = 2 * np.pi * f1, 2 * np.pi * f2
    roll, droll, ddroll = A1 * np.sin(w1 * t), A1 * w1 * np.cos(w1 * t), -A1 * w1 ** 2 * np.sin(w1 * t)
    pitch, dpitch, ddpitch = A2 * np.sin(w2 * t + 1), A2 * w2 * np.cos(w2 * t + 1), -A2 * w2 ** 2 * np.sin(w2 * t + 1)
    acc = 1.5 * np.array([np.sin(2 * np.pi * 1.0 * t), np.sin(2 * np.pi * 1.8 * t + 0.5), np.sin(2 * np.pi * 2.6 * t + 1.0)])
    gust = 3.0 * (smooth((t - 1.0) / 0.1) - smooth((t - 1.8) / 0.1) + smooth((t - 4.0) / 0.1) - smooth((t - 4.8) / 0.1))
    g = FE._g_body(roll, pitch) - acc
    v = np.array([0.0, -gust, 0.0]) + np.array([-1.0, 0.5, 0.0])
    return np.concatenate([[2.25], g, v, [droll, dpitch, 0.0], [ddroll, ddpitch, 0.0]])

_mission_pay = mission
def mission(name, t):
    d = _mission_pay(name, t).copy(); d[0] = a.payload; return d
_mission_hc = mission
def mission(name, t):
    if name == 'hover_calm':
        return np.concatenate([[a.payload], FE._g_body(0.0, 0.0), np.zeros(3), np.zeros(3), np.zeros(3)])
    if name.startswith('cruise_v'):
        return np.concatenate([[a.payload], FE._g_body(0.0, 3 * d2r), FE._freestream(float(name[8:]), 4 * d2r, 0.0), np.zeros(3), np.zeros(3)])
    if name == 'cruise_level':
        return np.concatenate([[a.payload], FE._g_body(0.0, 3 * d2r), FE._freestream(18.0, 4 * d2r, 0.0), np.zeros(3), np.zeros(3)])
    return _mission_hc(name, t)
def hover_1g_pay(n):
    d = FE.hover_1g(n); d[:, 0] = a.payload; return d

MISSIONS = a.missions.split(','); CTRL = a.ctrl.split(',')
EDGES = np.linspace(0, rod.n + 1, AP.N_SEC + 1).astype(int)      
NODES = [2, 4, 6]                                                 
FR = [(0, 2), (2, 4), (4, 6)]                                      

def so3exp(v):
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)[..., None]
    k = v / th[..., 0]
    Kx = torch.zeros(v.shape[:-1] + (3, 3))
    Kx[..., 0, 1], Kx[..., 0, 2], Kx[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    Kx = Kx - Kx.transpose(-1, -2)
    I = torch.eye(3).expand_as(Kx)
    return I + torch.sin(th) * Kx + (1 - torch.cos(th)) * (Kx @ Kx)

def logrot(R):
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1); th = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = torch.where(th > 1e-9, th / (2 * torch.sin(th).clamp_min(1e-12)), torch.full_like(th, 0.5))
    return v * s[..., None]

def raw_sensors(xs, us):
    B = xs.shape[0]; eta, w_in = rod.unpack(xs)
    w = torch.cat([w_in, torch.zeros(B, 1, 6)], 1)
    xi = rod.C * w + rod.xi0 + u_to_rest_xi(us, rod)
    R, _r = rod.frames(xi, R0=R0)
    ell = []
    rx = u_to_rest_xi(us, rod)        
    for j in range(AP.N_SEC):
        lo, hi = EDGES[j], EDGES[j + 1]
        ell += [(rx[:, lo:hi, 3] * AP.TENDON_PITCH).sum(1) * rod.delta, (rx[:, lo:hi, 4] * AP.TENDON_PITCH).sum(1) * rod.delta]
    return torch.stack(ell, -1), torch.stack([eta[:, t, 3:6] for t in NODES], 1), torch.stack([R[:, b] for _a, b in FR], 1)

def pack(ell, gyr, Rd):
    return torch.cat([gyr.reshape(-1, 9), Rd[..., :, 0].reshape(-1, 9), Rd[..., :, 2].reshape(-1, 9)], -1)

def q_from_imu(Rd):
    q = []; prev = R0.expand(Rd.shape[0], 3, 3)
    for j in range(AP.N_SEC):
        th = logrot(prev.transpose(-1, -2) @ Rd[:, j]); L = (FR[j][1] - FR[j][0]) * rod.delta
        q += [th[:, 0] / L, th[:, 1] / L]; prev = Rd[:, j]
    return torch.stack(q, -1)

def q_from_enc(ell):
    cnt = torch.as_tensor([EDGES[j + 1] - EDGES[j] for j in range(AP.N_SEC) for _ in (0, 1)], dtype=ell.dtype)
    return ell / (AP.TENDON_PITCH * rod.delta * cnt)

SIG_ENC, BIAS_ENC = 5e-5, 5e-4
SIG_GYR = 0.0087
SIG_ATT, BIAS_ATT = 1.0 * d2r, 0.5 * d2r
R_diag = torch.cat([torch.full((9,), SIG_GYR ** 2),
                    torch.full((18,), SIG_ATT ** 2 + BIAS_ATT ** 2)])

NX = 72; ALPHA, BETA, KAPPA = 0.1, 1.097, 10.13
LAM = ALPHA ** 2 * (NX + KAPPA) - NX; Cc = NX + LAM; GAM = np.sqrt(Cc)
WM = torch.full((2 * NX + 1,), 1 / (2 * Cc)); WC = WM.clone()
WM[0] = LAM / Cc; WC[0] = LAM / Cc + (1 - ALPHA ** 2 + BETA)
P0 = torch.diag(1e-3 * half ** 2)
Qm = torch.diag(a.qmul * torch.cat([torch.full((36,), 8.92e-6), torch.full((36,), 1.26e-5)]) * half ** 2)

def chol(P):
    P = 0.5 * (P + P.transpose(-1, -2))
    for j in (0.0, 1e-12, 1e-9, 1e-6, 1e-4):
        L, info = torch.linalg.cholesky_ex(P + j * torch.diag_embed(torch.diagonal(P, dim1=-2, dim2=-1).abs() + 1e-30))
        if (info == 0).all(): return L
    L2 = torch.diag_embed(torch.diagonal(P, dim1=-2, dim2=-1).clamp_min(1e-30).sqrt())
    return torch.where((info == 0)[:, None, None], L, L2)

def sigmas(x, P):
    S = chol(P) * GAM                                           # (B,n,n)
    return torch.cat([x[:, None], x[:, None] + S.transpose(-1, -2), x[:, None] - S.transpose(-1, -2)], 1)  # (B,2n+1,n)

def ukf_step(x, P, u_prev, dn_prev, u_now, z):
    B = x.shape[0]; ns = 2 * NX + 1
    X = sigmas(x, P).reshape(-1, NX)
    with torch.no_grad():
        dd, _ = net((X - mid) / half, u_prev.repeat_interleave(ns, 0) / KM, dn_prev.repeat_interleave(ns, 0), TS)
    X = (X + dd * half).reshape(B, ns, NX)
    xm = (WM[None, :, None] * X).sum(1); dX = X - xm[:, None]
    Pm = torch.einsum('s,bsi,bsj->bij', WC, dX, dX) + Qm
    Z = pack(*raw_sensors(X.reshape(-1, NX), u_now.repeat_interleave(ns, 0))).reshape(B, ns, -1)
    zm = (WM[None, :, None] * Z).sum(1); dZ = Z - zm[:, None]
    Pzz = torch.einsum('s,bsi,bsj->bij', WC, dZ, dZ) + torch.diag(R_diag)
    Pxz = torch.einsum('s,bsi,bsj->bij', WC, dX, dZ)
    K = torch.linalg.solve(Pzz, Pxz.transpose(-1, -2)).transpose(-1, -2)
    xn = xm + (K @ (z - zm)[..., None])[..., 0]
    Pn = Pm - K @ Pzz @ K.transpose(-1, -2)
    return xn, 0.5 * (Pn + Pn.transpose(-1, -2))

def ukf_step_rr(x, P, u_prev, dn_prev, u_now, z, k):
    """Reduced-rank UKF: sigma points only along the k largest directions of P (2k+1 points); the
    rest of P is kept as its diagonal. Same model, sensors and noise as ukf_step."""
    B = x.shape[0]
    P = 0.5 * (P + P.transpose(-1, -2))
    ev, V = torch.linalg.eigh(P)
    Vk, Lk = V[..., -k:], ev[..., -k:].clamp_min(0)
    Pres = torch.diagonal(P - Vk @ torch.diag_embed(Lk) @ Vk.transpose(-1, -2), dim1=-2, dim2=-1).clamp_min(0)
    a_, b_, kap = 1.0, 2.0, 0.0
    lam = a_ ** 2 * (k + kap) - k; c = k + lam
    wm = torch.full((2 * k + 1,), 1 / (2 * c)); wc = wm.clone()
    wm[0] = lam / c; wc[0] = lam / c + (1 - a_ ** 2 + b_)
    S = Vk * (Lk.sqrt() * np.sqrt(c))[:, None, :]                      # (B,72,k)
    X = torch.cat([x[:, None], x[:, None] + S.transpose(1, 2), x[:, None] - S.transpose(1, 2)], 1)
    ns = 2 * k + 1
    with torch.no_grad():
        dd, _ = net((X.reshape(-1, NX) - mid) / half, u_prev.repeat_interleave(ns, 0) / KM, dn_prev.repeat_interleave(ns, 0), TS)
    X = (X.reshape(-1, NX) + dd * half).reshape(B, ns, NX)
    xm = (wm[None, :, None] * X).sum(1); dX = X - xm[:, None]
    Pm = torch.einsum('s,bsi,bsj->bij', wc, dX, dX) + Qm + torch.diag_embed(Pres)
    Z = pack(*raw_sensors(X.reshape(-1, NX), u_now.repeat_interleave(ns, 0))).reshape(B, ns, -1)
    zm = (wm[None, :, None] * Z).sum(1); dZ = Z - zm[:, None]
    Pzz = torch.einsum('s,bsi,bsj->bij', wc, dZ, dZ) + torch.diag(R_diag)
    Pxz = torch.einsum('s,bsi,bsj->bij', wc, dX, dZ)
    Kg = torch.linalg.solve(Pzz, Pxz.transpose(-1, -2)).transpose(-1, -2)
    xn = xm + (Kg @ (z - zm)[..., None])[..., 0]
    Pn = Pm - Kg @ Pzz @ Kg.transpose(-1, -2)
    return xn, 0.5 * (Pn + Pn.transpose(-1, -2))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v2'))
from geo import make_geo
tip_geo = make_geo(rod, R0, FR, logrot, so3exp)      
TAU_FC = 0.10                                          
TAU_MEAN = 0.5

def roll_cost_seq(x0, U, dseq, aim, up):
    xs = x0; J = 0.0
    for k in range(1, K + 1):
        dd, _ = net((xs - mid) / half, U / KM, dseq[:, k - 1], TS)
        xs = xs + dd * half
        if k % 4 == 0:
            e = ((tips(xs, U) - aim) ** 2).sum(-1)
            J = J + e + (2 * e if k == K else 0)
    return J + 0.01 * (((U - up) / KM) ** 2).sum(-1)

def mpc_seq(x0, up, Dseq, aim, n_iter=2):
    dseq = 2 * (Dseq - lo) / span - 1
    U = up.clone(); N = U.shape[0]
    for _ in range(n_iter):
        Ug = U.clone().requires_grad_(True)
        gr, = torch.autograd.grad(roll_cost_seq(x0, Ug, dseq, aim, up).sum(), Ug)
        gn = gr.norm(dim=-1, keepdim=True)
        dirn = torch.where(gn > 1e-15, -gr / gn.clamp_min(1e-15), torch.zeros_like(gr))
        with torch.no_grad():
            al = torch.tensor([0.0, 0.25, 0.5, 1.0])
            Uc = project(U[:, None] + al[None, :, None] * LIM * dirn[:, None], up[:, None])
            Jc = roll_cost_seq(x0.repeat_interleave(4, 0), Uc.reshape(-1, 6), dseq.repeat_interleave(4, 0),
                               aim.repeat_interleave(4, 0), up.repeat_interleave(4, 0)).reshape(N, 4)
            Jc = torch.where(torch.isfinite(Jc), Jc, torch.full_like(Jc, float('inf')))
            U = Uc[torch.arange(N), Jc.argmin(1)]
    return U.detach()

def rollout_tips(x0, U, dseq, H):
    """tip at every step 1..H for a command held over the horizon: (N,H,3)"""
    xs = x0; out = []
    for k in range(H):
        dd, _ = net((xs - mid) / half, U / KM, dseq[:, k], TS)
        xs = xs + dd * half
        out.append(tips(xs, U))
    return torch.stack(out, 1)

from cosserat_local import LocalFrameRod
def _mk_rod(n, s=1.0, pcc=None):
    r = LocalFrameRod(n_int=n, length=AP.LENGTH, radius=AP.RAD, density=AP.DENSITY_EFF, EI=AP.EI * s,
                      damping_time=1e-3, payload=AP.PAYLOAD)
    if pcc:   
        f = torch.tensor([pcc, pcc, pcc, 1.0, 1.0, pcc]); r.C = r.C * f; r.K = r.K / f
    return r
EI_CAL = 0.80   
MODELS = {}
def get_model(name):
    if name not in MODELS:
        if name == 'cos':
            r = rod; sc = plant.scale
        else:
            r = _mk_rod(3, EI_CAL, 0.05 if name == 'pcc' else None)
            sc = torch.cat([plant.scale[:18], plant.scale[36:54]])
        MODELS[name] = (r, FE.BatchPlant(r, R0, u_to_rest_xi, sc))
    return MODELS[name]

def to_model_state(x6, name):
    """72-state Cosserat estimate -> the model's own state (same shape, same section motion)"""
    if name == 'cos': return x6
    r3 = get_model(name)[0]
    B = x6.shape[0]; eta6, w6 = rod.unpack(x6)
    eta3 = eta6[:, [2, 4, 6]]
    w3 = 0.5 * (w6[:, 0::2] + w6[:, 1::2])
    xi_b = 0.5 * ((rod.C * w6)[:, 0::2, 3:5] + (rod.C * w6)[:, 1::2, 3:5])     # mean bending strain per section
    w3 = torch.cat([w3[..., :3], xi_b / r3.C[3:5], w3[..., 5:]], -1)
    return torch.cat([eta3.reshape(B, -1), w3.reshape(B, -1)], 1)

def tips_model(r, xs, U):
    B = xs.shape[0]; _e, w_in = r.unpack(xs)
    w = torch.cat([w_in, torch.zeros(B, 1, 6)], 1)
    return r.frames(r.C * w + r.xi0 + u_to_rest_xi(U, r), R0=R0)[1][:, -1]

def make_roll(name):
    if name == 'pinn':
        return lambda xb, Ub, Db, H: rollout_tips(xb, Ub, 2 * (Db - lo) / span - 1, H)
    r, P = get_model(name)
    def roll(xb, Ub, Db, H):
        xs = xb; out = []
        for k in range(H):
            xs = P.step(xs, Ub, FE.to_dom(Db[:, k].numpy()))
            out.append(tips_model(r, xs, Ub))
        return torch.stack(out, 1)
    return roll

def mpc_gn(x0, up, Dseq, aim, H=20, n_iter=2, wreg=0.0, ugoal=None, eps=1e-3, wtv=0.0, model='pinn'):
    """Gauss-Newton tip MPC: residuals = tip error at checkpoints (terminal x3 weight, as before)
    + 0.01 delta-u penalty (+ optional pull toward the goal's hover command); Jacobian by
    batched finite differences; step limited by the same trust region; line search."""
    dseq = Dseq[:, :H]; roll = make_roll(model)
    N = up.shape[0]; ck = list(range(max(1, H // 5) - 1, H, max(1, H // 5)))
    wt = torch.ones(len(ck)); wt[-1] = 3.0
    def resid(Ub, xb, db, ab, upb, ugb):
        Ta = roll(xb, Ub, db, H); T = Ta[:, ck]           # (n,c,3)
        r = [((T - ab[:, None]) * wt[None, :, None].sqrt()).reshape(Ub.shape[0], -1),
             0.1 * (Ub - upb) / KM]
        if wtv > 0: r.append(wtv * (Ta[:, -1] - Ta[:, -2]))        
        if wreg > 0: r.append(np.sqrt(wreg) * (Ub - ugb) / KM)
        return torch.cat(r, -1)
    ug = ugoal if ugoal is not None else up
    U = up.clone()
    with torch.no_grad():
        for _ in range(n_iter):
            P = torch.cat([U[:, None], U[:, None] + eps * KM * torch.eye(6)[None]], 1).reshape(-1, 6)   # (N*7,6)
            rr = resid(P, x0.repeat_interleave(7, 0), dseq.repeat_interleave(7, 0), aim.repeat_interleave(7, 0),
                       up.repeat_interleave(7, 0), ug.repeat_interleave(7, 0)).reshape(N, 7, -1)
            r0 = rr[:, 0]; J = ((rr[:, 1:] - r0[:, None]) / (eps * KM)).transpose(1, 2)          
            A = J.transpose(1, 2) @ J + 1e-6 * torch.eye(6)
            du = -torch.linalg.solve(A, (J.transpose(1, 2) @ r0[..., None]))[..., 0]
            du = torch.where(torch.isfinite(du).all(-1, keepdim=True), du, torch.zeros_like(du))   
            al = torch.tensor([0.0, 0.25, 0.5, 1.0])
            Uc = project(U[:, None] + al[None, :, None] * du[:, None], up[:, None])
            Jc = (resid(Uc.reshape(-1, 6), x0.repeat_interleave(4, 0), dseq.repeat_interleave(4, 0),
                        aim.repeat_interleave(4, 0), up.repeat_interleave(4, 0), ug.repeat_interleave(4, 0)) ** 2).sum(-1).reshape(N, 4)
            Jc = torch.where(torch.isfinite(Jc), Jc, torch.full_like(Jc, float('inf')))
            U = Uc[torch.arange(N), Jc.argmin(1)]
    return torch.where(torch.isfinite(U), U, up)

RT = {}
def v2_opts(name):
    o = {'g': 0.15, 'fc': False, 'fb': 0.0, 'ts': False, 'gn': False, 'h': 20, 'reg': 0.0, 'it': 2, 'tv': 0.0, 'model': 'pinn', 'rt': None}
    for tok in name.split('_')[1:]:
        if tok == 'fc': o['fc'] = True
        elif tok == 'ts': o['ts'] = True
        elif tok == 'gn': o['gn'] = True
        elif tok.startswith('fb'): o['fb'] = int(tok[2:]) / 100
        elif tok.startswith('reg'): o['reg'] = int(tok[3:]) / 1000
        elif tok.startswith('it'): o['it'] = int(tok[2:])
        elif tok.startswith('tv'): o['tv'] = float(tok[2:])
        elif tok in ('mcos', 'mpcs', 'mpcc'): o['model'] = tok[1:]
        elif tok in ('rtA', 'rtB', 'rtC', 'rtD'): o['rt'] = tok
        elif tok.startswith('g'): o['g'] = int(tok[1:]) / 100
        elif tok.startswith('h'): o['h'] = int(tok[1:])
    return o

rng = np.random.default_rng(a.seed)
nm, nc, nr = len(MISSIONS), len(CTRL), a.n
B = nm * nc * nr
mi = np.repeat(np.arange(nm), nc * nr); ci = np.tile(np.repeat(np.arange(nc), nr), nm); ri = np.tile(np.arange(nr), nm * nc)
u1 = (rng.random((nr, 6)) * 2 - 1) * 0.6 * KM; u2 = (rng.random((nr, 6)) * 2 - 1) * 0.6 * KM
noise_scale = np.array([0.1, 0.3, 0.3, 0.3, 1, 1, 1, 0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
bias = rng.normal(size=(nr, 13)) * noise_scale                    
g = torch.Generator().manual_seed(a.seed + 1)
b_enc = torch.randn(B, 6, generator=g) * BIAS_ENC                  
b_att = torch.randn(B, 3, 3, generator=g) * BIAS_ATT
t0 = time.time()
UU = torch.as_tensor(np.concatenate([u1, u2]))
goal_x = plant.settle(torch.zeros(2 * nr, 72), UU, FE.to_dom(hover_1g_pay(2 * nr)), n_steps=150)
goal_tip = tips(goal_x, UU); goal_q = pcc_q(goal_x, UU)
goal_qimu = q_from_imu(raw_sensors(goal_x, UU)[2])
goal_tgeo = tip_geo(raw_sensors(goal_x, UU)[2])
print(f'goals settled ({time.time()-t0:.0f} s); goal-pair tip distance median '
      f'{float((goal_tip[:nr] - goal_tip[nr:]).norm(dim=1).median())*100:.1f} cm', flush=True)

x = goal_x[ri].clone(); u = torch.as_tensor(u1[ri]).clone()
REAL = os.environ.get('REAL', '')            
if REAL:
    from cosserat_local import LocalFrameRod
    _tm = float(os.environ.get('REAL_T', '0'))
    _P = {'cal': dict(slk0=0.1, creep=1.0, pay=0.02, mass=1.15, damp=1e-2, drag=1.2, lag0=25.0, sag=1.6),
          'unc': dict(slk0=0.3, creep=1.0, pay=0.05, mass=1.15, damp=1e-2, drag=1.2, lag0=25.0, sag=1.6),
          # optimistic: weighed payload, pre-stretched Dyneema (creep x0.3), fast servos, fresh high-C pack (half the sag)
          'opt': dict(slk0=0.05, creep=0.3, pay=0.0, mass=1.05, damp=1e-2, drag=1.1, lag0=18.0, sag=0.8)}[REAL]
    _slk = _P['slk0'] + (_P['creep'] * (1 - np.exp(-_tm / 4.0)) + 0.03 * _P['creep'] * _tm)
    _lag = _P['lag0'] * (16.4 / (16.4 - _P['sag'] * _tm / 20.0)) ** 2
    _pay = _P['pay']
    _rr = LocalFrameRod(n_int=6, length=AP.LENGTH, radius=AP.RAD, density=AP.DENSITY_EFF * _P['mass'], EI=AP.EI,
                        damping_time=_P['damp'], payload=AP.PAYLOAD)
    _rr.AERO_CD_D = LocalFrameRod.AERO_CD_D * _P['drag']
    real_plant = FE.BatchPlant(_rr, R0, u_to_rest_xi, lib['half'])
    _al = 1 - np.exp(-TS / (_lag / 1000)); _dk = _slk / 1000 / (AP.TENDON_PITCH * AP.SEC_LEN)
    def actuate(uc):
        global ua_state
        ua_state = ua_state + _al * (uc - ua_state)
        return torch.sign(ua_state) * torch.clamp(ua_state.abs() - _dk, min=0)
    def real_dom(Dx):
        Dx = np.array(Dx, copy=True); Dx[..., 0] += _pay; return FE.to_dom(Dx)
    ua_state = u.clone()
    x = real_plant.settle(x, actuate(u), real_dom(hover_1g_pay(B)), n_steps=150)
    ua_state = u.clone()
    print(f'REAL arm: {REAL}, t = {_tm} min: slack {_slk:.2f} mm, servo lag {_lag:.1f} ms, payload +{_pay} kg, params {_P} (EI exact)', flush=True)
uses_ukf = np.array([CTRL[c].endswith('_ukf') or (CTRL[c].startswith('v2') and '_ts' not in CTRL[c]) for c in ci])
Dlp = None
U_IDX = torch.as_tensor(np.where(uses_ukf)[0])
xh = x[U_IDX].clone(); Ph = P0.expand(len(U_IDX), NX, NX).clone()
dn_prev = None; u_prev = None
dint = torch.zeros(B, 3)
nT = int(round(a.T / TS)); kswitch = int(round(a.switch / TS))
E = np.zeros((nT, B)); Eest = np.full((nT, B), np.nan)
ms = {c: [] for c in CTRL}; ms_ukf = []

def dom_for(idx, D):
    """flight condition each UKF/MPC instance believes in"""
    out = np.empty((len(idx), 13))
    for k_, i in enumerate(idx):
        out[k_] = hover_1g_pay(1)[0] if CTRL[ci[i]] == 'mpc_hover_ukf' else D[i] + bias[ri[i]]
    return out

for k in range(nT):
    t = k * TS; second = k >= kswitch
    gi = torch.as_tensor(ri + (nr if second else 0))
    gt, gq, gqi, gtg = goal_tip[gi], goal_q[gi], goal_qimu[gi], goal_tgeo[gi]
    if k == kswitch: dint.zero_()
    D = np.stack([mission(MISSIONS[m], t) for m in range(nm)])[mi]
    # ---- sensors
    ell, gyr, Rd = raw_sensors(x, u)
    ell_m = ell + b_enc + SIG_ENC * torch.randn(B, 6, generator=g)
    gyr_m = gyr + SIG_GYR * torch.randn(B, 3, 3, generator=g)
    Rd_m = Rd @ so3exp(b_att + SIG_ATT * torch.randn(B, 3, 3, generator=g))
    z = pack(ell_m, gyr_m, Rd_m)
    Dmeas = D + bias[ri]                                   
    Dlp = Dmeas.copy() if Dlp is None else Dlp + TS / (TAU_MEAN + TS) * (Dmeas - Dlp)
    tgeo_m = tip_geo(Rd_m)                                 

    Dm_ukf = torch.as_tensor(dom_for(U_IDX.numpy(), D))
    dn_now = 2 * (Dm_ukf - lo) / span - 1
    if k > 0 and len(U_IDX) > 0:
        tc = time.perf_counter()
        if a.ukf_rank > 0:
            xh, Ph = ukf_step_rr(xh, Ph, u_prev, dn_prev, u[U_IDX], z[U_IDX], a.ukf_rank)
        else:
            xh, Ph = ukf_step(xh, Ph, u_prev, dn_prev, u[U_IDX], z[U_IDX])
        ms_ukf.append((time.perf_counter() - tc) * 1000 / len(U_IDX))
    dn_prev = dn_now; u_prev = u[U_IDX].clone()
    tip_now = tips(x, u)
    E[k] = (tip_now - gt).norm(dim=1).numpy() * 1000
    if a.save_shapes:
        if k == 0: SH = np.zeros((nT, B, rod.n + 1, 3)); SR = np.zeros((nT, B, 3, 3, 3)); GT = np.zeros((nT, B, 3)); DD = np.zeros((nT, B, 13))
        _ew, _wi = rod.unpack(x); _w = torch.cat([_wi, torch.zeros(B, 1, 6)], 1)
        _R, _r = rod.frames(rod.C * _w + rod.xi0 + u_to_rest_xi(u, rod), R0=R0)
        SH[k] = _r.numpy(); SR[k] = _R[:, [2, 4, 6]].numpy(); GT[k] = gt.numpy(); DD[k] = D
    xh_all = x.clone(); xh_all[U_IDX] = xh
    tip_est = tips(xh_all, u)
    Eest[k, U_IDX.numpy()] = (tip_est[U_IDX] - tip_now[U_IDX]).norm(dim=1).numpy() * 1000
    # ---- controllers
    unew = u.clone()
    for c, cname in enumerate(CTRL):
        sel = torch.as_tensor(ci == c)
        if cname == 'pcc_open':      
            unew[sel] = project(torch.as_tensor((u2 if second else u1)[ri[ci == c]]), u[sel])
        elif cname == 'pcc_true':
            unew[sel] = project(u[sel] + 0.3 * (gq[sel] - pcc_q(x[sel], u[sel])), u[sel])
        elif cname == 'pcc_enc':
            unew[sel] = project(u[sel] + 0.3 * (gq[sel] - q_from_enc(ell_m[sel])), u[sel])
        elif cname == 'pcc_imu':
            unew[sel] = project(u[sel] + 0.3 * (gqi[sel] - q_from_imu(Rd_m[sel])), u[sel])
        elif cname.startswith('pccimu_'):  
            pr = dict((t[0], float(t[1:])) for t in cname.split('_')[1:])
            err = gqi[sel] - q_from_imu(Rd_m[sel])
            if 'uint' not in globals(): globals()['uint'] = u.clone()
            if k == 0: uint[:] = u
            uint[sel] = uint[sel] + pr['k'] * err
            unew[sel] = project(uint[sel] + pr.get('p', 0.0) * err, u[sel])
            uint[sel] = uint[sel] + (unew[sel] - (uint[sel] + pr.get('p', 0.0) * err))   
        elif cname == 'mpc_flight_true':     
            dint[sel] = (dint[sel] + 0.15 * (tip_now[sel] - gt[sel])).clamp(-0.15, 0.15)
            unew[sel] = mpc(x[sel], u[sel], torch.as_tensor(D[ci == c]), gt[sel] - dint[sel])
        elif cname.startswith('v2'):
            o = v2_opts(cname)
            loc = torch.as_tensor(np.searchsorted(U_IDX.numpy(), np.where(ci == c)[0]))
            if o['ts']:  
                dint[sel] = (dint[sel] + o['g'] * (tip_now[sel] - gt[sel])).clamp(-0.15, 0.15)
                x0s, Dn, Dm_ = x[sel], D[ci == c], D[ci == c]
            else:         
                dint[sel] = (dint[sel] + o['g'] * (tgeo_m[sel] - gtg[sel])).clamp(-0.15, 0.15)
                x0s, Dn, Dm_ = xh[loc], Dmeas[ci == c], Dlp[ci == c]
            aim = gt[sel] - dint[sel]
            tau = np.arange(K) * TS
            if o['fc']:  
                Dseq = Dm_[:, None] + (Dn - Dm_)[:, None] * np.exp(-tau / TAU_FC)[None, :, None]
            else:
                Dseq = np.repeat(Dn[:, None], K, 1)
            tc = time.perf_counter()
            if o['rt']:
                ugl = torch.as_tensor((u2 if second else u1)[ri[ci == c]])
                if cname not in RT:
                    from fast_mpc import FastPINNMPC, RollingJacobianMPC
                    kw = dict(H=o['h'], wreg=o['reg'], wtv=o['tv'])
                    RT[cname] = {'rtA': lambda: FastPINNMPC(net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi, n_iter=1, alphas=(0.0, 0.5, 1.0), **kw),
                                 'rtB': lambda: RollingJacobianMPC(net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi, alphas=(0.5, 1.0), **kw),
                                 'rtC': lambda: RollingJacobianMPC(net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi, alphas=(1.0,), **kw),
                                 'rtD': lambda: RollingJacobianMPC(net, rod, R0, mid, half, lo, span, KM, LIM, u_to_rest_xi, alphas=(), **kw)}[o['rt']]()
                un = RT[cname].solve(x0s, u[sel], torch.as_tensor(Dseq), aim, ugl)
            elif o['gn']:
                ugl = torch.as_tensor((u2 if second else u1)[ri[ci == c]])
                if o['model'] != 'pinn': x0s = to_model_state(x0s, o['model'])
                un = mpc_gn(x0s, u[sel], torch.as_tensor(Dseq), aim, H=o['h'], n_iter=o['it'], wreg=o['reg'], ugoal=ugl, wtv=o['tv'], model=o['model'])
            else:
                un = mpc_seq(x0s, u[sel], torch.as_tensor(Dseq), aim)
            if o['fb'] > 0:   # curvature feedback from the IMUs on top of the MPC plan
                un = project(un + o['fb'] * (gqi[sel] - q_from_imu(Rd_m[sel])), u[sel])
            unew[sel] = un
            ms[cname].append((time.perf_counter() - tc) * 1000 / int(sel.sum()))
        else:
            dint[sel] = (dint[sel] + 0.15 * (tip_est[sel] - gt[sel])).clamp(-0.15, 0.15)
            aim = gt[sel] - dint[sel]
            loc = torch.as_tensor(np.searchsorted(U_IDX.numpy(), np.where(ci == c)[0]))
            tc = time.perf_counter()
            unew[sel] = mpc(xh[loc], u[sel], Dm_ukf[loc], aim)
            ms[cname].append((time.perf_counter() - tc) * 1000 / int(sel.sum()))
    u = unew
    x = real_plant.step(x, actuate(u), real_dom(D)) if REAL else plant.step(x, u, FE.to_dom(D))
    bad = ~torch.isfinite(x).all(1)
    if bad.any():
        x[bad] = goal_x[ri[bad.numpy()]]; E[k:, bad.numpy()] = np.nan
    badh = ~torch.isfinite(xh).all(1)
    if badh.any():
        xh[badh] = x[U_IDX][badh]; Ph[badh] = P0
        print(f'  UKF reset on {int(badh.sum())} instance(s) at t = {t:.2f} s', flush=True)
    if k % 50 == 0:
        print(f'  t = {t:4.1f} s ({time.time()-t0:.0f} s wall)  median UKF tip error {np.nanmedian(Eest[k]):.1f} mm', flush=True)

win = {'all': (0.2, a.T), 'hold': (0.2, a.switch), 'after_switch': (a.switch, a.T)}
tt = np.arange(nT) * TS
out = {'missions': {}, 'controllers': CTRL, 'n_goal_pairs': nr, 'qmul': a.qmul,
       'mpc_ms_per_instance': {c: float(np.mean(v)) for c, v in ms.items() if v},
       'ukf_ms_per_instance': float(np.mean(ms_ukf)) if ms_ukf else None}
print(f"\n{'mission':<15} {'controller':<15} {'RMS all':>8} {'hold':>7} {'switch':>7} {'max':>7} {'UKF tip':>8}   (mm, median over {nr} goal pairs)")
for m, mn in enumerate(MISSIONS):
    out['missions'][mn] = {}
    for c, cn in enumerate(CTRL):
        cols = np.where((mi == m) & (ci == c))[0]
        row = {}
        for wn, (w0, w1) in win.items():
            ix = (tt >= w0) & (tt < w1)
            row[wn] = np.sqrt(np.nanmean(E[ix][:, cols] ** 2, axis=0))
        row['max'] = np.nanmax(E[(tt >= 0.2)][:, cols], axis=0)
        if CTRL[c].endswith('_ukf'):
            row['ukf_tip_rms'] = np.sqrt(np.nanmean(Eest[tt >= 0.2][:, cols] ** 2, axis=0))
        out['missions'][mn][cn] = {k2: [float(v) for v in vv] for k2, vv in row.items()}
        ue = f"{np.median(row['ukf_tip_rms']):8.1f}" if 'ukf_tip_rms' in row else f"{'':>8}"
        print(f"{mn:<15} {cn:<15} {np.median(row['all']):8.1f} {np.median(row['hold']):7.1f} "
              f"{np.median(row['after_switch']):7.1f} {np.median(row['max']):7.1f} {ue}")
print(f'\npaired one-sided Wilcoxon on RMS tip error over all missions (n = {nm * nr} runs):')
allv = {cn: np.concatenate([out['missions'][mn][cn]['all'] for mn in MISSIONS]) for cn in CTRL}
out['tests'] = {}
for cand in [c for c in CTRL if c.startswith('mpc') or c.startswith('v2')]:
    for base in [c for c in CTRL if c != cand]:
        p = wilcoxon(allv[cand], allv[base], alternative='less').pvalue
        wins = int((allv[cand] < allv[base]).sum())
        out['tests'][f'{cand}_vs_{base}'] = {'p': float(p), 'wins': wins, 'n': int(len(allv[cand])),
                                             'median_ratio': float(np.median(allv[cand] / allv[base]))}
        print(f'  {cand:<15} vs {base:<14}: lower in {wins}/{len(allv[cand])}, median ratio '
              f'{np.median(allv[cand] / allv[base]):.2f}, p = {p:.1e}')
print('MPC ms/instance:', {k_: round(v, 1) for k_, v in out['mpc_ms_per_instance'].items()},
      ' UKF ms/instance:', round(out['ukf_ms_per_instance'] or 0, 1))
json.dump(out, open(a.out, 'w'), indent=1)
np.savez(a.out.replace('.json', '_log.npz'), E=E, Eest=Eest, mi=mi, ci=ci, ri=ri, t=tt)
if a.save_shapes:
    np.savez(a.out.replace('.json', '_shapes.npz'), shape=SH, disks=SR, goal=GT, dom=DD, E=E, mi=mi, ci=ci, t=tt,
             missions=np.array(MISSIONS), ctrl=np.array(CTRL))
print('saved', a.out, f'({time.time()-t0:.0f} s)')
