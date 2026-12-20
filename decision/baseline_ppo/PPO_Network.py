import math
import torch
from torch import nn
from torch.distributions import Normal


def network(width, out):
    return nn.Sequential(
        nn.Linear(12, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, out),
    )


class Actor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.mean = network(c.hidden, 2)
        self.log_std = nn.Parameter(torch.full((2,), math.log(c.action_std)))

    def forward(self, x):
        return Normal(self.mean(x), self.log_std.clamp(-5, 2).exp())
