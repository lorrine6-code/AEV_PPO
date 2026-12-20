"""固定顺序的12维部分观测，仅使用决策时刻已知信息。"""

import torch


def encode(s, c, demand_ref=40):
    if demand_ref <= 0:
        raise ValueError("参考需求必须为正")
    cap = c.bus_capacity * c.bus_size if c.enable_bus else 0
    w = max(1, max(c.max_queue_time))
    x = torch.tensor(
        [
            s["time"] / c.horizon,
            s["Passenger"][1] / demand_ref,
            s["Passenger"][2] / demand_ref,
            *(s["AEV"][i] / c.ev_size for i in (1, 2, 0, 3)),
            s["mean_soc"],
            s["bus_capacity"] / cap if cap else 0,
            s["next_scheduled_wait"] / c.bus_headway if cap else 0,
            *(t / w for t in s["mean_wait"]),
        ],
        dtype=torch.float32,
    )
    if x.shape != (12,) or not x.isfinite().all():
        raise ValueError("状态异常")
    return x
