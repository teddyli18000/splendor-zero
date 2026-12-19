"""Optional matrix Muon + AdamW; shared optimizer state/scheduler interface."""
import math

import torch


def orthogonalize(matrix):
    x = matrix.to(torch.bfloat16 if matrix.is_cuda else torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x/(x.norm()+1e-7)
    for _ in range(5):
        a = x @ x.T
        x = 3.4445*x+(-4.775*a+2.0315*(a @ a)) @ x
    return (x.T if transposed else x).float()


class MuonAdamW(torch.optim.AdamW):
    def __init__(self,model,lr,weight_decay):
        matrices,other = [],[]
        for name,p in model.named_parameters():
            if name.startswith("encoder.") and p.ndim==2 and any(
                name.endswith(s) for s in ("qkv.weight","project.weight","ffn.0.weight","ffn.2.weight")):
                matrices.append(p)
            else:
                other.append(p)
        self.qkv_ids = {id(layer.qkv.weight) for layer in model.encoder}
        super().__init__([dict(params=other,muon=False),dict(params=matrices,muon=True)],
                         lr=lr,weight_decay=weight_decay)

    @torch.no_grad()
    def step(self,closure=None):
        if closure is not None:
            raise ValueError("MuonAdamW does not use closures")
        saved = []
        for group in self.param_groups:
            if not group["muon"]:
                continue
            for p in group["params"]:
                if p.grad is not None:
                    saved.append((p,p.grad,group))
                    p.grad = None
        result = super().step()
        for p,grad,group in saved:
            p.grad = grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p,dtype=torch.float32)
                state["step"] = torch.zeros(())
            state["step"] += 1
            momentum = state["momentum_buffer"]
            momentum.lerp_(grad.float(),.05)
            direction = grad.float().lerp(momentum,.95)
            # Q/K/V are three independent rectangular projections.
            parts = direction.chunk(3,dim=0) if id(p) in self.qkv_ids else (direction,)
            update = torch.cat([orthogonalize(x)*(.2*math.sqrt(max(x.shape))) for x in parts],0)
            lr = group["lr"]
            p.mul_(1-lr*group["weight_decay"]).add_(update,alpha=-lr)
        return result
