import unittest, torch
from decision.mdp.Action import log_prob, decode
from decision.mdp.Reward import calculate
from decision.baseline_ppo.PPO_CONFIG import PPOConfig


class MDP(unittest.TestCase):
    def test_transform(self):
        u = torch.tensor([-0.4, 0.7])
        d = torch.distributions.Normal(torch.zeros(2), torch.ones(2))
        expected = d.log_prob(u) - torch.log((1 - u.tanh() ** 2) / 2)
        for mode, want in [
            ("pricing", expected[0]),
            ("charging", expected[1]),
            ("joint", expected.sum()),
        ]:
            torch.testing.assert_close(log_prob(d, u, mode), want)
        self.assertTrue(log_prob(d, u * 1000).isfinite())
        self.assertTrue(((decode(u) >= 0) & (decode(u) <= 1)).all())

    def test_reward(self):
        flow = dict(aev_revenue=3000, aev_waiting_time=600, energy_charged=2)
        for mode, want in zip("ABC", [3, 2.7, 2.68]):
            self.assertAlmostEqual(
                calculate(flow, PPOConfig(mode=mode, energy_cost=10)), want
            )
