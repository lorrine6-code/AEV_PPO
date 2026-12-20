"""示例参数，尚未用枢纽实际数据标定。时间单位为分钟。"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Config:
    run_interval: int = 5
    decision_interval: int = 30
    horizon: int = 60
    ev_size: int = 20
    initial_soc: float = 1.0
    working_soc: float = 0.1  # 每30分钟
    charging_speed: float = 0.2  # 每30分钟
    fixed_price: float = 10
    per_soc_price: float = 600
    charger_num: int = 3
    bus_size: int = 2
    bus_capacity: int = 40
    bus_fare: float = 2
    bus_headway: int = 10
    bus_cycle_time: int = 30
    bus_ride_time: int = 10
    bus_access_probability: float = 0.7
    vot_range: tuple = (20, 80)
    bus_bias_range: tuple = (-10, 20)
    switching_cost: float = 3
    max_queue_time: tuple = (30, 60)
    seed: int = 42
    verbose: bool = False
    enable_bus: bool = True
    enable_switching: bool = True
    enable_charger_limit: bool = True
    enable_idle_soc_check: bool = True
    enable_validation: bool = True

    def __post_init__(self):
        for k in (
            "run_interval",
            "decision_interval",
            "horizon",
            "ev_size",
            "bus_capacity",
            "bus_headway",
            "bus_cycle_time",
            "bus_ride_time",
            "bus_size",
            "charger_num",
        ):
            x = getattr(self, k)
            if type(x) != int or x < int(k not in ("bus_size", "charger_num")):
                raise ValueError(k)
        if (
            any(
                t % self.run_interval
                for t in (
                    self.decision_interval,
                    self.bus_headway,
                    self.bus_cycle_time,
                    self.bus_ride_time,
                )
            )
            or self.horizon % self.decision_interval
            or self.bus_ride_time > self.bus_cycle_time
        ):
            raise ValueError("时长或步长不匹配")
        if not 0 <= self.initial_soc <= 1 or not 0 <= self.bus_access_probability <= 1:
            raise ValueError("SoC或概率越界")
        if not self.max_queue_time or any(type(t) != int or t < 0 for t in self.max_queue_time):
            raise ValueError("等待上限需为非负整数分钟")
        if (
            not 0 <= self.vot_range[0] <= self.vot_range[1]
            or self.bus_bias_range[0] > self.bus_bias_range[1]
        ):
            raise ValueError("行为参数范围错误")
        if min(self.working_soc, self.charging_speed) <= 0 or any(
            not isfinite(x) or x < 0
            for x in (
                self.working_soc,
                self.charging_speed,
                self.fixed_price,
                self.per_soc_price,
                self.bus_fare,
                self.switching_cost,
            )
        ):
            raise ValueError("能耗、充电或费用参数错误")
