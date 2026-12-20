"""对高斯样本实施 tanh 和仿射变换，联合密度含两项雅可比修正。"""

import math
from torch.nn.functional import softplus


def decode(u):
    return (u.tanh() + 1) / 2


def log_prob(dist, u, mode="joint"):
    log_jac = math.log(2) - 2 * (u + softplus(-2 * u))
    terms = dist.log_prob(u) - log_jac
    if mode == "pricing":
        return terms[..., 0]
    if mode == "charging":
        return terms[..., 1]
    return terms.sum(-1)
