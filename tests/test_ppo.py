from types import SimpleNamespace
import tempfile, unittest, torch
from pathlib import Path
from decision.baseline_ppo.PPO_Agent import Agent, PPOConfig, gae, log_prob
from experiments.common import scenario, interact


class PPO(unittest.TestCase):
    def test_boundary(self):
        rows = [
            SimpleNamespace(reward=1, value=0, next_value=2, terminated=t, truncated=b)
            for t, b in [(False, False), (False, True), (True, False), (False, False)]
        ]
        adv, _ = gae(rows, PPOConfig(gamma=0.5, gae_lambda=1))
        self.assertEqual(adv.tolist(), [3, 2, 1, 2])

    def test_update(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        for mode in ["joint", "pricing", "charging"]:
            a = Agent(PPOConfig(epochs=2), mode)
            env = scenario(42)
            rows = [interact(env, a, mode)[0] for i in range(8)]
            t = rows[0]
            torch.testing.assert_close(
                t.log_prob, log_prob(a.actor(t.state), t.raw, mode)
            )
            params = [p.clone() for p in (a.actor.mean[0].weight, a.critic[0].weight)]
            metrics = a.update(rows)
            self.assertTrue(
                all(
                    v is None or torch.isfinite(torch.tensor(v))
                    for v in metrics.values()
                )
            )
            for before, after in zip(
                params, (a.actor.mean[0].weight, a.critic[0].weight)
            ):
                self.assertFalse(torch.equal(before, after))
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "a.pt"
                a.save(path)
                loaded = Agent.load(path)
                self.assertEqual(loaded.policy, mode)
                torch.testing.assert_close(
                    a.select_action(t.state, True), loaded.select_action(t.state, True)
                )
