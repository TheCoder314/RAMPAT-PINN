import numpy as np, torch
import arm_params as AP
from train_flight_pinn import DomainPINN


def build(ck):
    if ck.get('kind', 'dd') == 'mlp':
        import torch.nn as nn
        class MLP(nn.Module):
            def __init__(self, n_in=91, w=1024, n_x=72):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(n_in, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, n_x))
            def forward(self, x0n, u0, dn_, t):
                return self.net(torch.cat([x0n, u0, dn_], -1)), None
        net = MLP()
    else:
        net = DomainPINN()
    net.load_state_dict(ck['sd']); net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net


def load_model(path, with_net=False):
    ck = torch.load(path, weights_only=False)
    net = build(ck)
    mid, half = torch.as_tensor(np.asarray(ck['mid'], float)), torch.as_tensor(np.asarray(ck['half'], float))
    lo = torch.as_tensor(np.asarray(ck['lo'], float)); span = torch.as_tensor(np.maximum(np.asarray(ck['hi'], float) - np.asarray(ck['lo'], float), 1e-9))

    def step(xs, u, dv):
        dn_, _ = net((xs - mid) / half, u / AP.KAP_MAX, 2 * (dv - lo) / span - 1, 0.02)
        return xs + dn_ * half
    if with_net:
        return step, net, (mid, half, lo, span)
    return step
