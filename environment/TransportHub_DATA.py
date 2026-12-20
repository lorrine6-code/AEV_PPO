"""Optional adapter from legacy 30-minute demand arrays to V3 minute-level arrivals.
No real data bundled; all behavioral settings must be supplied by caller.
"""

import random, math
from environment.TransportHub_ENV import Passenger


class StageArrivalProvider:
    def __init__(
        self,
        counts,
        price_values,
        price_weights,
        soc_values,
        soc_weights,
        hub,
        *,
        bus_access_probability,
        vot_range,
        bus_bias_range,
        bus_time_function,
        wait_minutes=(30, 60),
        seed=0,
        first_id=1
    ):
        """counts and row weights use one row per 30-min legacy stage.
        bus_time_function(need_soc) -> minutes, a positive multiple of hub.dt.
        Preserve each stage's count by uniformly allocating individual arrivals
        to its substeps. This is a synthetic within-stage timing assumption.
        """
        assert 30 % hub.dt == 0 and 0 <= bus_access_probability <= 1
        assert len(counts) == len(price_weights) == len(soc_weights)
        assert all(int(n) == n and n >= 0 for n in counts)
        assert 0 <= vot_range[0] <= vot_range[1] and bus_bias_range[0] <= bus_bias_range[1]
        assert wait_minutes and min(wait_minutes) >= 0
        if len(counts) * 30 != hub.horizon or hub.time != 0:
            raise ValueError("阶段数×30须等于仿真时长，起点为零")
        for values, rows in [(price_values, price_weights), (soc_values, soc_weights)]:
            for row in rows:
                if (
                    len(row) != len(values)
                    or not all(math.isfinite(w) and w >= 0 for w in row)
                    or sum(row) <= 0
                ):
                    raise ValueError("概率权重无效")
        self.rng = random.Random(seed)
        self.by_minute = {}
        self.next_id = first_id
        self.last_requested = -1
        assert first_id > max(hub.p, default=0)
        r = self.rng
        substeps = 30 // hub.dt
        for stage, n in enumerate(counts):
            stage_records = []
            for _ in range(int(n)):
                minute = stage * 30 + r.randrange(substeps) * hub.dt
                price = float(r.choices(list(price_values), weights=list(price_weights[stage]))[0])
                soc = float(r.choices(list(soc_values), weights=list(soc_weights[stage]))[0])
                assert 0 < soc <= 1
                # Same symmetric-trip approximation as old price model (outbound ~ half round-trip).
                full_steps = math.ceil(soc / hub.work - 1e-9)
                outbound_steps = max(1, math.ceil(full_steps / 2))
                p = Passenger(
                    0,
                    soc,
                    price,
                    r.choice(wait_minutes),
                    r.random() < bus_access_probability,
                    r.uniform(*vot_range),
                    r.uniform(*bus_bias_range),
                    outbound_steps * hub.dt,
                    bus_time_function(soc),
                )
                hub.check_passenger(p)
                stage_records.append((minute, p))
            for minute, p in sorted(stage_records, key=lambda x: x[0]):
                p.ID = self.next_id
                self.next_id += 1
                self.by_minute.setdefault(minute, []).append(p)
        self.counts = list(counts)

    def __call__(self, minute):
        assert (
            minute > self.last_requested
        ), "Demand provider is single-episode; reinitialize for each reset."
        self.last_requested = minute
        return self.by_minute.pop(minute, [])


# 以下保留旧版数据处理接口，仅调用时需要第三方依赖。
def getstationdata(testpd):  # 获取站点出行数据
    import numpy as np

    # 仅考虑有用信息
    # 站点信息
    # subwaystations=[testpd.iloc[3,1:-3].to_numpy()[i] for i in range(len(testpd.iloc[3,1:-3].to_numpy())) if i%2==0]
    # 出站数据
    subwayoutdata = testpd.iloc[5:-1, 1:-3].to_numpy()[:, 1::2]
    return subwayoutdata


def passenger_ratio(subwaydata):
    import numpy as np

    psgr_ratio = []
    for i in subwaydata:
        timepsgr_sum = i.sum()
        if timepsgr_sum > 10:
            psgr_ratio.append(i / timepsgr_sum)
        else:
            psgr_ratio.append(np.ones_like(i) / len(i))
    return psgr_ratio


def outratiodata_to_priceraio(outratiodata_arr):
    import numpy as np

    priceraio_arr = []
    for arr in outratiodata_arr:
        priceratio1 = arr[:6]
        priceratio2 = arr[6:]

        addprice_ratio = []
        for i in range(3):
            ratio1 = priceratio1[2 * i] + priceratio1[2 * i + 1]
            addprice_ratio.append(ratio1)
        for i in range(8):
            ratio2 = priceratio2[3 * i] + priceratio2[3 * i + 1] + priceratio2[3 * i + 2]
            addprice_ratio.append(ratio2)
        priceraio_arr.append(addprice_ratio)
        priceraio_arr.append(
            addprice_ratio
        )  # 加两次是因为研究考虑的stage为半小时，所以一小时的数据需要复制一次
    return np.array(priceraio_arr)


def outratiodata_tosocraio(
    outratiodata_arr,
):  # soc包含8个level 对应30组数据 按照4个组合概率进行分配
    import numpy as np

    socratio_arr = []
    for arr in outratiodata_arr:
        addsoc_ratio = []
        for i in range(8):
            socratio = 0
            for j in range(4):
                if 4 * i + j < 30:
                    socratio += arr[4 * i + j]
                else:
                    break
            addsoc_ratio.append(socratio)

        socratio_arr.append(addsoc_ratio)
        socratio_arr.append(
            addsoc_ratio
        )  # 加两次是因为研究考虑的stage为半小时，所以一小时的数据需要复制一次
    return np.array(socratio_arr)


# endregion


# region
# 地铁数据读取
def JPCSUBWAYdata(pydir):
    import numpy as np
    import pandas as pd
    import os

    subwayfiledir = os.path.join(pydir, "data", "2025年")
    dirsindir = [
        d for d in os.listdir(subwayfiledir) if os.path.isdir(os.path.join(subwayfiledir, d))
    ]
    subway_filesdir = [os.path.join(subwayfiledir, i) for i in dirsindir]

    subway_linedirs = []
    subway_linefiles = []
    for i in subway_filesdir:
        ds = [os.path.join(i, d) for d in os.listdir(i) if os.path.isdir(os.path.join(i, d))]
        fs = [os.path.join(i, f) for f in os.listdir(i) if os.path.isfile(os.path.join(i, f))]
        subway_linedirs += ds
        subway_linefiles += fs

    for i in subway_linedirs:
        fs = [os.path.join(i, f) for f in os.listdir(i) if os.path.isfile(os.path.join(i, f))]
        subway_linefiles += fs

    line2files = [f for f in subway_linefiles if "2号线" in f]  # 2号线数据
    # line2files

    line2subway_outdata = []
    line2subway_outratiodata = []
    for i in sorted(line2files):
        filespd = pd.read_excel(i)
        subway_outdata = getstationdata(filespd)
        psgr_ratiodata = passenger_ratio(subway_outdata)
        line2subway_outdata += subway_outdata.tolist()
        line2subway_outratiodata += psgr_ratiodata
    line2subway_outratiodata_arr = np.array(line2subway_outratiodata)  # 2号线出站数据
    return line2subway_outdata, line2subway_outratiodata_arr


# endregion
# endregion

# 模拟乘客数量


# 时间划分的乘客数量模拟
# region
def generate_order_count(time_stage):  # 高峰时间段乘客分布数据模拟
    import numpy as np

    # 将一天划分为 48 段
    countstage = time_stage % 48

    # 构造时间权重
    if 11 <= countstage < 14:
        base = np.random.normal(60, 10)
    elif 14 <= countstage < 18:
        base = np.random.normal(120, 20)
    elif 23 <= countstage < 26:
        base = np.random.normal(70, 10)
    elif 34 <= countstage < 39:
        base = np.random.normal(130, 25)
    elif 42 <= countstage < 46:
        base = np.random.normal(50, 10)
    elif 0 <= countstage < 10:
        base = np.random.normal(10, 3)
    else:
        base = np.random.normal(30, 5)
    return max(0, int(base))


# endregion


# 阶段达到的乘客数据模拟
# region
def generate_order_countT1(stage: int) -> int:
    import numpy as np

    """
    输入:
        stage: 时间阶段序号 (整数)
    输出:
        当前阶段的模拟乘客订单数
    """
    # 一天有 48 个 stage (0~47)，stage % 48 对应到一天中的位置
    countstage = stage % 48

    # 规则：
    # - 每 2 小时 (4 个 stage) 有一班车，持续 2 个 stage
    # - 班车时段订单量高，非班车时段低
    # - 夜间 (stage 46~47, 0~11) 订单量接近 0
    if 12 <= countstage < 46:  # 白天 06:00 - 23:00
        if countstage % 6 in [0, 1]:
            # 班车时段：均值 100 左右
            base = np.random.poisson(100)
        else:
            # 非班车时段：均值 20 左右
            base = np.random.poisson(20)
    else:
        # 夜间 (23:00-06:00)：几乎没人
        base = np.random.poisson(2)
    return int(base)


# endregion


# 模拟价格接受度分布


# 基于运营时间的驾驶敏感度分布模拟
# region
def get_concentrated_markup_prob(time_stage):
    import numpy as np

    countstage = time_stage % 48
    if 0 <= countstage < 10:
        # 深夜，几乎所有乘客都能接受高加价
        probs = [0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20, 0.20, 0.10, 0.06]
    elif 10 <= countstage < 14:
        # 红眼高铁航班，集中在20%-40%
        probs = [0.01, 0.03, 0.10, 0.30, 0.25, 0.15, 0.10, 0.04, 0.01, 0.00, 0.01]
    elif 14 <= countstage < 18:
        # 早高峰，集中在20%-30%，部分可接受40%
        probs = [0.01, 0.05, 0.20, 0.35, 0.20, 0.10, 0.05, 0.02, 0.01, 0.00, 0.01]
    elif 18 <= countstage < 32:
        # 非高峰，集中在0%-10%，其他非常低
        probs = [0.40, 0.30, 0.15, 0.08, 0.04, 0.02, 0.005, 0.005, 0.005, 0.005, 0.005]
    elif 34 <= countstage < 38:
        # 晚高峰，集中在30%-40%
        probs = [0.01, 0.02, 0.08, 0.20, 0.30, 0.25, 0.08, 0.04, 0.01, 0.005, 0.005]
    elif 40 <= countstage < 46:
        # 晚间，集中在10%-20%
        probs = [0.05, 0.15, 0.30, 0.25, 0.10, 0.08, 0.04, 0.02, 0.005, 0.005, 0.005]
    else:
        # 其他时段，默认平缓偏低
        probs = [0.20, 0.25, 0.25, 0.15, 0.10, 0.03, 0.01, 0.005, 0.005, 0.005, 0.005]

    return np.array(probs) / np.sum(probs)  # 保证归一化


# endregion

# Passenger Price Sensitivity Model 指数拟合的乘客价格敏感度模型 (乘客数量相关)
# region
priceratio_k = 3
priceratio_e = -0.7


def Cohenpriceratio(passengernum, avgpassenger):  # 基于乘客均值变化的 价格敏感度模型
    import numpy as np

    priceratio_r = passengernum / avgpassenger + 1e-7
    addprice = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    addprice_ratios = []
    tests = [1]
    origin_ratio = 1
    for i in range(10):
        ap_1e = 1 + addprice[i + 1]
        ap_r = math.pow(ap_1e, priceratio_k * priceratio_e / priceratio_r)
        tests.append(ap_r)
        addprice_ratios.append(origin_ratio - ap_r)
        origin_ratio = ap_r

    last_ratio = math.pow(1 + 1.0, priceratio_k * priceratio_e / priceratio_r)
    addprice_ratios.append(last_ratio)
    # tests.append(last_ratio)
    return addprice_ratios, tests


# endregion
