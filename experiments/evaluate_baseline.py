import argparse, random, json
from pathlib import Path
import torch
from decision.baseline_ppo.PPO_Agent import Agent
from .common import scenario, interact, summary


def evaluate(root, days, seed):
    torch.set_num_threads(1)
    folder = root / "checkpoints"
    agents = {"joint": Agent.load(folder / "joint.pt")}
    for mode in ("pricing", "charging"):
        if (folder / f"{mode}.pt").exists():
            agents[mode] = Agent.load(folder / f"{mode}.pt")
            if agents[mode].c != agents["joint"].c:
                raise ValueError("对照模型参数不一致")
    agents.update(fixed=agents["joint"], random=agents["joint"])
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with (root / "logs/evaluation.jsonl").open("w", encoding="utf8") as f:
        for n in range(seed, seed + days):
            for mode, agent in agents.items():
                env = scenario(n)
                rng = random.Random(n)
                steps = []
                while True:
                    t, row = interact(env, agent, mode, True, rng)
                    steps.append(row)
                    if t.terminated:
                        break
                day = summary(steps)
                print(
                    json.dumps(
                        dict(seed=n, policy=mode, summary=day, steps=steps),
                        allow_nan=False,
                    ),
                    file=f,
                )
                print(n, mode, round(day["reward"], 4), day["arrivals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, default=3)
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--root", type=Path, default=Path("results"))
    a = p.parse_args()
    if a.days < 1:
        p.error("days 必须为正")
    evaluate(a.root, a.days, a.seed)
