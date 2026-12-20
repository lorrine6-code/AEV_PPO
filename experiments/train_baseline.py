import csv
import json
from collections import deque
from statistics import fmean
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from decision.baseline_ppo.PPO_Agent import Agent, PPOConfig
from experiments.common import scenario, interact, summary

# 在这里修改参数，保存后直接运行本文件。
TRAIN_UPDATES = 1000  # PPO 更新次数，每次默认采集 512 个决策步
POLICY = "joint"  # joint 联合，pricing 仅定价，charging 仅充电
SEED = 42
PRINT_EACH_STEP = False  # True 时额外打印每个30分钟决策步的累计回报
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
    # 轨迹可能跨越多个 PPO 更新，只有环境结束时才清零。
    running_return = 0.0
    recent = deque(maxlen=100)
    with (
        (logs / f"{policy}.jsonl").open("w", encoding="utf8") as f,
        (logs / f"{policy}_returns.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as out,
    ):
        writer = csv.writer(out)
        writer.writerow(
            ["episode", "update", "steps", "episode_return", "moving_avg_100"]
        )

        def record(kind, data):
            print(
                json.dumps(
                    dict(kind=kind, episode=episode, update=i, **data), allow_nan=False
                ),
                file=f,
            )

        for i in range(1, updates + 1):
            rows = []
            completed = []
            for _ in range(c.rollout_steps):
                t, flow = interact(env, agent, policy)
                rows.append(t)
                daily.append(flow)
                running_return += t.reward
                record("step", dict(flow, cumulative_reward=running_return))
                if PRINT_EACH_STEP:
                    print(
                        f"轨迹 {episode+1} 第 {len(daily)} 步 | 累计回报 {running_return:.4f} | 即时奖励 {t.reward:.4f}"
                    )
                if t.terminated or t.truncated:
                    recent.append(running_return)
                    completed.append(running_return)
                    moving = fmean(recent)
                    record(
                        "episode",
                        dict(
                            summary(daily),
                            episode_return=running_return,
                            moving_avg_100=moving,
                        ),
                    )
                    writer.writerow(
                        [episode + 1, i, len(daily), running_return, moving]
                    )
                    out.flush()
                    f.flush()
                    print(
                        f"轨迹 {episode+1} | 累计回报 {running_return:.4f} | 近 {len(recent)} 条均值 {moving:.4f}",
                        flush=True,
                    )
                    running_return = 0.0
                    daily = []
                    episode += 1
                    env = scenario(c.seed + episode)
            metrics = agent.update(rows)
            avg = fmean(completed) if completed else None
            record(
                "update",
                dict(
                    metrics,
                    completed_episodes=len(completed),
                    mean_episode_return=avg,
                    partial_return=running_return,
                ),
            )
            message = f"训练进度 {i}/{updates} | "
            if completed:
                message += f"平均累计回报 {avg:.4f}（本轮完成 {len(completed)} 条）"
            else:
                message += "本轮暂无完整轨迹"
            if daily:
                message += f" | 未结束轨迹 {episode+1} 累计回报 {running_return:.4f}（{len(daily)} 步）"
            print(message, flush=True)
            f.flush()
            agent.save(models / f"{policy}.pt")


if __name__ == "__main__":
    if type(TRAIN_UPDATES) is not int or TRAIN_UPDATES < 1:
        raise ValueError("TRAIN_UPDATES 必须为正整数")
    if POLICY not in ("joint", "pricing", "charging"):
        raise ValueError("POLICY 设置错误")
    train(PPOConfig(seed=SEED), TRAIN_UPDATES, POLICY, RESULTS_DIR)
