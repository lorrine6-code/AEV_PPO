import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from decision.baseline_ppo.PPO_Agent import Agent, PPOConfig
from experiments.common import scenario, interact, summary


# 在这里修改参数，保存后直接运行本文件。
TRAIN_UPDATES = 100  # PPO 更新次数，每次默认采集 512 个决策步
POLICY = "joint"  # joint 联合，pricing 仅定价，charging 仅充电
SEED = 42
RESULTS_DIR = PROJECT_ROOT / "results"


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
            print(f"训练进度 {i}/{updates}", metrics)
            f.flush()
            agent.save(models / f"{policy}.pt")


if __name__ == "__main__":
    if type(TRAIN_UPDATES) is not int or TRAIN_UPDATES < 1:
        raise ValueError("TRAIN_UPDATES 必须为正整数")
    if POLICY not in ("joint", "pricing", "charging"):
        raise ValueError("POLICY 设置错误")
    train(PPOConfig(seed=SEED), TRAIN_UPDATES, POLICY, RESULTS_DIR)
