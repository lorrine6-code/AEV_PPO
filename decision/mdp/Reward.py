def calculate(flow, c):
    """B 默认等待成本按人分钟计算，C 额外按实际补充 SoC 计费。"""
    if c.mode not in ("A", "B", "C") or c.scale <= 0:
        raise ValueError("奖励参数错误")
    r = flow["aev_revenue"]
    if c.mode != "A":
        r -= c.wait_cost * flow["aev_waiting_time"]
    if c.mode == "C":
        if c.energy_cost <= 0:
            raise ValueError("请指定元/单位充电SoC")
        r -= c.energy_cost * flow["energy_charged"]
    return r / c.scale
