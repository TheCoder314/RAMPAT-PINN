import torch, numpy as np
def make_geo(rod, R0, FR, logrot, so3exp, ns=8):
    def tip_geo(Rd):
        B = Rd.shape[0]; p = torch.zeros(B, 3); prev = R0.expand(B, 3, 3)
        for j in range(Rd.shape[1]):
            L = (FR[j][1] - FR[j][0]) * rod.delta
            kv = logrot(prev.transpose(-1, -2) @ Rd[:, j]) / L; ds = L / ns
            Rc = prev; Eh = so3exp(kv * ds / 2); Ek = so3exp(kv * ds)
            for _ in range(ns):
                p = p + (Rc @ Eh)[:, :, 2] * ds; Rc = Rc @ Ek
            prev = Rd[:, j]
        return p
    return tip_geo
