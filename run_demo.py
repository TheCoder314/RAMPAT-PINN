import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, 'src')
sys.path.insert(0, SRC); os.environ.setdefault('ARM_PY', SRC)
import numpy as np, torch
torch.set_default_dtype(torch.float64); torch.set_num_threads(1)
import arm_params as AP
from ts_study import make, u_to_rest_xi
from rev_models import load_model

rod = make(AP.PAYLOAD); R0 = rod.base_R()
def tip(xs, us):
    B = xs.shape[0]; _e, w = rod.unpack(xs); w = torch.cat([w, torch.zeros(B, 1, 6)], 1)
    return rod.frames(rod.C * w + rod.xi0 + u_to_rest_xi(us, rod), R0=R0)[1][:, -1]

step = load_model(os.path.join(HERE, 'models', 'ddpinn_flight_ms.pt'))
d = np.load(os.path.join(HERE, 'data', 'flight_test_subset.npz'))
X, U, D, REG = d['X'], d['U'], d['D'], d['regime']
W = [(i, k) for i in range(len(X)) for k in range(1, 181, 20)]
I = np.array([w[0] for w in W]); K = np.array([w[1] for w in W]); T = torch.as_tensor
x = T(X[I, K])
with torch.no_grad():
    for j in range(20): x = step(x, T(U[I, K + j]), T(D[I, K + j]))
    ue = T(U[I, K + 19]); e = ((tip(x, ue) - tip(T(X[I, K + 20]), ue)).norm(dim=-1) * 1000).numpy()
    xs = T(X[:1, 1]); t0 = time.perf_counter()
    for _ in range(200): xs = step(xs, T(U[:1, 1]), T(D[:1, 1]))
    ms = (time.perf_counter() - t0) / 200 * 1000
print(f'{len(X)} held-out test flights, {len(e)} windows of 400 ms')
print(f'tip error after 400 ms: median {np.median(e):.1f} mm, mean {e.mean():.1f} mm, 90th percentile {np.percentile(e, 90):.1f} mm')
for r, name in enumerate(['hover', 'transition', 'cruise']):
    print(f'  {name:10s} median {np.median(e[REG[I] == r]):.1f} mm')
print(f'time per 20 ms prediction step (1 CPU thread): {ms:.2f} ms')
