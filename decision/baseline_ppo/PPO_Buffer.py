from dataclasses import dataclass
import torch


@dataclass
class Transition:
    state: torch.Tensor
    raw: torch.Tensor
    action: torch.Tensor
    reward: float
    next_state: torch.Tensor
    log_prob: torch.Tensor
    value: float
    next_value: float
    terminated: bool
    truncated: bool = False


def gae(rows, c):
    """时间截断保留末状态估值；两种回合边界都阻断后续优势。"""
    a = torch.empty(len(rows))
    tail = 0.0
    for i in reversed(range(len(rows))):
        t = rows[i]
        delta = t.reward + c.gamma * (not t.terminated) * t.next_value - t.value
        tail = (
            delta + c.gamma * c.gae_lambda * (not (t.terminated or t.truncated)) * tail
        )
        a[i] = tail
    return a, a + torch.tensor([t.value for t in rows])
