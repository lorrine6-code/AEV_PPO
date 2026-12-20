"""同种子下所有策略共享潜在客流，日终为有限时域终点。"""

import torch
from environment.TransportHub_CONFIG import Config
from environment.TransportHub_ENV import GameManager
from decision.mdp.State import encode
from decision.mdp.Reward import calculate
from decision.baseline_ppo.PPO_Buffer import Transition


def scenario(seed, steps=48):
    c = Config(seed=seed, horizon=steps * 30, enable_validation=False)
    counts = [
        36 if k % 48 in (*range(14, 20), *range(34, 40)) else 12 for k in range(steps)
    ]
    return GameManager.from_config(
        c,
        counts=counts,
        price_values=[0.1, 0.3, 0.6, 1.0],
        price_weights=[[3, 4, 2, 1]] * steps,
        soc_values=[0.05, 0.1, 0.2],
        soc_weights=[[2, 3, 1]] * steps,
    )


@torch.no_grad()
def interact(env, agent, policy="joint", deterministic=False, rng=None, trace=False):
    c = agent.c
    before = env.ENVstate()
    x = encode(before, env.config, c.demand_ref)
    action, u, lp, v = agent.select_action(x, deterministic)
    alpha, beta = action.tolist()
    if policy in ("fixed", "charging"):
        alpha = 0.2
    if policy in ("fixed", "pricing"):
        beta = 0.4
    if policy == "random":
        alpha, beta = rng.random(), rng.random()
    after, flow, done = env.update(alpha, beta, showmessage=trace)
    y = encode(after, env.config, c.demand_ref)
    reward = calculate(flow, c)
    t = Transition(
        x,
        u,
        torch.tensor([alpha, beta], dtype=torch.float64),
        reward,
        y,
        lp,
        v,
        agent.critic(y).item(),
        done,
    )
    return t, dict(
        flow,
        time=after["time"],
        markup=alpha,
        beta=beta,
        reward=reward,
        mean_soc=after["mean_soc"],
        charger_util=after["BCS"]["util"],
        charge_queue=after["AEV"][3],
        aev_queue=after["Passenger"][1],
        bus_queue=after["Passenger"][2],
    )


def summary(rows):
    def total(k):
        return sum(r[k] for r in rows)

    def mean(k):
        return total(k) / len(rows)

    def div(a, b):
        return a / b if b else None

    out = {
        k: total(k)
        for k in "arrivals reward initial_aev initial_bus aev_board bus_board aev_to_bus bus_to_aev exit_total aev_revenue bus_revenue aev_waiting_time bus_waiting_time energy_used energy_charged".split()
    }
    out.update(
        {
            f"mean_{k}": mean(k)
            for k in "reward markup beta mean_soc charger_util charge_queue".split()
        }
    )
    out["exit_rate"] = div(total("exit_total"), total("arrivals"))
    for mode in ("aev", "bus"):
        out[mode + "_share"] = div(
            total(mode + "_board"), total("aev_board") + total("bus_board")
        )
    return out
