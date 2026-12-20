import argparse, json
from pathlib import Path
import torch
from decision.baseline_ppo.PPO_Agent import Agent, PPOConfig
from .common import scenario, interact, summary


def train(c, updates, policy, root):
    torch.manual_seed(c.seed)
    torch.set_num_threads(1)
    agent = Agent(c, policy)
    logs = root / "logs"
    models = root / "checkpoints"
    for d in (logs, models):
        d.mkdir(exist_ok=True, parents=True)
    episode = 0
    env = scenario(c.seed)
    daily = []
    with (logs / f"{policy}.jsonl").open("w", encoding="utf8") as f:

        def record(kind, data):
            print(
                json.dumps(
                    dict(kind=kind, episode=episode, update=i, **data), allow_nan=False
                ),
                file=f,
            )

        for i in range(1, updates + 1):
            rows = []
            for _ in range(c.rollout_steps):
                t, flow = interact(env, agent, policy)
                rows.append(t)
                daily.append(flow)
                record("step", flow)
                if t.terminated:
                    record("episode", summary(daily))
                    daily = []
                    episode += 1
                    env = scenario(c.seed + episode)
            metrics = agent.update(rows)
            record("update", metrics)
            print(i, metrics)
            f.flush()
            agent.save(models / f"{policy}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--updates", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--policy", choices=["joint", "pricing", "charging"], default="joint"
    )
    p.add_argument("--root", type=Path, default=Path("results"))
    a = p.parse_args()
    if a.updates < 1:
        p.error("updates 必须为正")
    train(PPOConfig(seed=a.seed), a.updates, a.policy, a.root)
