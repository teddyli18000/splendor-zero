"""Training-only exponential moving average of model parameters."""
from copy import deepcopy

import torch


class EMA:
    def __init__(self, model, decay, state=None):
        self.decay = decay
        self.model = deepcopy(model).eval().requires_grad_(False)
        if state is not None:
            self.model.load_state_dict(state, strict=True)
        self.shadow = list(self.model.parameters())
        self.source = list(model.parameters())

    @torch.no_grad()
    def update(self):
        torch._foreach_lerp_(self.shadow, self.source, 1-self.decay)

    def state_dict(self):
        return self.model.state_dict()
