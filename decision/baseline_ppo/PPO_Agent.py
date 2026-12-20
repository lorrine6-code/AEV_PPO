import torch
from torch import nn
from dataclasses import asdict
from decision.mdp.Action import decode, log_prob
from .PPO_Buffer import gae
from .PPO_CONFIG import PPOConfig
from .PPO_Network import Actor, network


class Agent(nn.Module):
    def __init__(self, c, policy="joint"):
        super().__init__()
        self.c = c
        self.policy = policy
        self.actor = Actor(c)
        self.critic = network(c.hidden, 1)
        self.opt = torch.optim.Adam(
            [
                dict(params=self.actor.parameters(), lr=c.actor_lr),
                dict(params=self.critic.parameters(), lr=c.critic_lr),
            ]
        )

    @torch.no_grad()
    def select_action(self, x, deterministic=False):
        d = self.actor(x)
        u = d.mean if deterministic else d.sample()
        return decode(u), u, log_prob(d, u, self.policy), self.critic(x).item()

    def update(self, rows):
        c = self.c
        x, u, old = [
            torch.stack([getattr(t, k) for t in rows])
            for k in ("state", "raw", "log_prob")
        ]
        adv, target = gae(rows, c)
        if len(rows) > 1 and adv.std(unbiased=False) > 1e-8:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        stats = []
        for _ in range(c.epochs):
            for idx in torch.randperm(len(rows)).split(c.batch_size):
                d = self.actor(x[idx])
                diff = log_prob(d, u[idx], self.policy) - old[idx]
                ratio = diff.exp()
                a = adv[idx]
                actor = -torch.minimum(
                    ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a
                ).mean()
                critic = (self.critic(x[idx]).squeeze(-1) - target[idx]).square().mean()
                # 对当前变换策略重新采样，估计微分熵。
                entropy = -log_prob(d, d.rsample(), self.policy).mean()
                loss = actor + c.value_coef * critic - c.entropy_coef * entropy
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.parameters(), c.max_grad_norm, error_if_nonfinite=True
                )
                self.opt.step()
                with torch.no_grad():
                    stats.append(
                        [
                            actor.item(),
                            critic.item(),
                            entropy.item(),
                            (ratio - 1 - diff).mean().item(),
                            ((ratio - 1).abs() > c.clip).float().mean().item(),
                            len(idx),
                        ]
                    )
        m = torch.tensor(stats)
        means = (m[:, :5] * m[:, 5:]).sum(0) / m[:, 5].sum()
        var = target.var(unbiased=False)
        ev = (
            1 - adv_residual(rows, target).var(unbiased=False) / var
            if var > 1e-10
            else None
        )
        return dict(
            zip(
                ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction"),
                means.tolist(),
            ),
            explained_variance=float(ev) if ev is not None else None,
        )

    def save(self, path):
        torch.save(
            dict(policy=self.policy, config=asdict(self.c), weights=self.state_dict()),
            path,
        )

    @classmethod
    def load(cls, path):
        data = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(PPOConfig(**data["config"]), data["policy"])
        obj.load_state_dict(data["weights"])
        return obj.eval()


def adv_residual(rows, target):
    return target - torch.tensor([t.value for t in rows])
