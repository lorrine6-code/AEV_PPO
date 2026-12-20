from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    hidden: int = 128
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 10
    rollout_steps: int = 512
    batch_size: int = 64
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    action_std: float = 0.5
    seed: int = 42
    demand_ref: float = 40
    mode: str = "B"
    wait_cost: float = 0.5
    energy_cost: float = 0
    scale: float = 1000
