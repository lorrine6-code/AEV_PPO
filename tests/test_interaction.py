# 兼容直接执行脚本和编辑器的“运行 Python 文件”。
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest, torch
from experiments.common import scenario, interact
from decision.baseline_ppo.PPO_Agent import Agent, PPOConfig


class Interaction(unittest.TestCase):
    def test_day(self):
        torch.manual_seed(42)
        a = Agent(PPOConfig())
        e = scenario(42)
        last = None
        for i in range(48):
            t, f = interact(e, a)
            if last is None:
                self.assertEqual(t.state.tolist(), [0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0])
            else:
                torch.testing.assert_close(last, t.state)
            self.assertEqual(f["time"], 30 * (i + 1))
            self.assertEqual(t.terminated, i == 47)
            self.assertTrue(t.next_state.isfinite().all())
            self.assertEqual(t.action.tolist(), [e.hub.markup, e.hub.beta])
            last = t.next_state
        e.hub.validate()


if __name__ == "__main__":
    torch.manual_seed(42)
    env = scenario(42, 1)
    print("决策前", env.ENVstate())
    transition, stats = interact(env, Agent(PPOConfig()), trace=True)
    print("阶段汇总", stats)
    print("决策样本", transition)
