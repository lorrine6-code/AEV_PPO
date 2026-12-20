import math, random, argparse
from environment.TransportHub_ENV import EPS, TransportHub, GameManager, ElectricVehicle, Bus, Passenger
from environment.TransportHub_CONFIG import Config
from environment.TransportHub_DATA import StageArrivalProvider


def demo(verbose=True):
    old = [
        Passenger(1, 0.1, 0.1, 30, True, 30, -50, 15, 5, 25, 1, 5, 25),
        Passenger(2, 0.01, 1.0, 30, True, 30, 100, 5, 10, 25, 2, 5, 25),
        Passenger(3, 0.06, 1.0, 60, False, 30, 0, 20, 10, 15, 3, 0, None, 4, 5, 0, 40),
        Passenger(4, 0.1, 1.0, 60, True, 30, 0, 15, 15, 20, 4, 0, None, 2, 5, 0, 2),
    ]
    h = TransportHub(
        [
            ElectricVehicle(1, 0.98, 0),
            ElectricVehicle(2, 0.2),
            ElectricVehicle(3, 0.8),
            ElectricVehicle(4, 0.405, 2, 0.01, 3),
            ElectricVehicle(5, 0.5),
        ],
        [Bus(1, 2, 15), Bus(2, 2, 15, 5, (4,))],
        chargers=2,
        start=30,
        passengers=old,
        verbose=verbose,
    )
    new = [
        Passenger(5, 0.1, 1.0, 60, False, 30, 0, 15, 10),
        Passenger(6, 0.1, 0.1, 30, True, 30, -50, 15, 10),
        Passenger(7, 0.1, 0.1, 0, True, 30, -50, 15, 10),
        Passenger(8, 0.1, 0.1, 30, False, 30, 0, 15, 10),
        Passenger(9, 0.1, 0.1, 30, True, 30, -50, 15, 10),
    ]
    h.audit_enabled = True
    h.step(new, 0.2, 0.4)
    # Independent event-by-event expected counts: EV states 0..3, passenger states 0..7, bus states 0..1.
    expected_events = [
        ((1, 3, 1, 0), (0, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 3, 1, 0), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (5, 1, 1, 1, 1, 0, 0, 0), (1, 1)),
        ((1, 2, 1, 1), (0, 2, 4, 1, 1, 0, 0, 1), (1, 1)),
        ((1, 2, 1, 1), (0, 2, 4, 1, 1, 0, 0, 1), (1, 1)),
        ((1, 0, 3, 1), (0, 0, 4, 3, 1, 0, 0, 1), (1, 1)),
        ((1, 0, 3, 1), (0, 0, 2, 3, 3, 0, 0, 1), (0, 2)),
        ((2, 0, 3, 0), (0, 0, 2, 3, 3, 0, 0, 1), (0, 2)),
        ((2, 1, 1, 1), (0, 0, 2, 1, 3, 2, 0, 1), (0, 2)),
        ((1, 2, 1, 1), (0, 0, 2, 1, 3, 2, 0, 1), (0, 2)),
        ((1, 2, 1, 1), (0, 0, 2, 1, 1, 2, 2, 1), (1, 1)),
        ((1, 2, 1, 1), (0, 0, 1, 1, 1, 2, 2, 2), (1, 1)),
        ((1, 2, 1, 1), (0, 0, 1, 1, 1, 2, 2, 2), (1, 1)),
    ]
    assert len(h.audit) == 14
    for (n, snap), expected in zip(h.audit, expected_events):
        assert (
            tuple(snap["AEV"].values()),
            tuple(snap["Passenger"].values()),
            tuple(snap["Bus"].values()),
        ) == expected, f"E{n} counts"
    assert [h.p[i].state for i in range(1, 10)] == [6, 5, 5, 6, 3, 4, 7, 7, 2]
    assert [h.evs[i].evstate for i in range(1, 6)] == [1, 0, 1, 3, 2]
    assert h.stage["aev_to_bus"] == h.stage["bus_to_aev"] == 1
    assert (
        h.stage["aev_board"] == h.stage["bus_board"] == 2
        and h.stage["exit_choice"] == h.stage["exit_timeout"] == 1
    )
    assert (
        list(h.cq) == [4]
        and h.buses[1].riders == (6,)
        and h.buses[1].remaining == 10
        and h.buses[2].remaining == 0
    )
    assert math.isclose(h.stage["aev_revenue"], 59.6) and h.stage["bus_revenue"] == 4
    assert h.p[9].queuetime == 5 and h.p[7].exit_reason == "actual_wait"
    expected = [1.0, 0.2 + 1 / 30, 0.79, 0.395, 0.5 - 1 / 60]
    assert all(math.isclose(h.evs[i].soc, expected[i - 1]) for i in range(1, 6))
    assert h.audit[4][1]["ev_queue"] == [1, 5] and h.audit[5][1]["ev_queue"] == [2, 5]
    assert h.audit[5][1]["bus_queue"] == [1, 6, 7, 9] and h.audit[7][1]["bus_queue"] == [7, 9]
    assert h.audit[8][1]["BCS"]["used"] == 2 and h.audit[10][1]["BCS"]["used"] == 1
    assert h.p[1].switches == h.p[2].switches == 1 and h.p[1].queuetime == h.p[2].queuetime == 5
    print("PASS: 14项事件集合属性及固定算例最终个体属性与手工预期一致")
    return h


def edge_tests():
    h = demo(False)
    h.audit_enabled = False
    for _ in range(2):
        h.step()
    assert (
        h.time == 45 and h.p[5].state == 5 and h.evs[5].evstate == 2 and h.evs[5].passenger is None
    )
    for _ in range(3):
        h.step()
    assert h.time == 60 and h.evs[5].evstate == 1
    # Missed bus departure, then no bus scenario; exact SoC equality allowed.
    h = TransportHub([ElectricVehicle(1, 0.01)], [Bus(1, 2, 20, 5)], chargers=0, verbose=False)
    _, s = h.step([Passenger(1, 0.01, bus_access=False)], 0, 0)
    assert s["missed_departures"] == 1 and h.p[1].state == 5 and h.evs[1].soc == 0
    h = TransportHub([ElectricVehicle(1)], [], verbose=False, horizon=30)
    gm = GameManager(
        h,
        lambda minute: (
            [Passenger(1, 0.1, bus_access=True, ev_travel_time=15)] if minute == 0 else []
        ),
    )
    _, s, done = gm.update(0.2, 0.4, False)
    assert done and s["arrivals"] == 1 and s["aev_board"] == 1 and h.p[1].state == 5
    print(
        "PASS: separate passenger arrival/vehicle return, missed bus, exact SoC, no bus, 30-min wrapper"
    )


def stress():
    for seed in range(5):
        r = random.Random(seed)
        h = TransportHub(
            [ElectricVehicle(i, r.uniform(0.1, 1)) for i in range(15)],
            [Bus(1, 5, 20), Bus(2, 5, 20)],
            verbose=False,
        )
        pid = 0
        for k in range(120):
            ps = []
            for _ in range(r.randrange(8)):
                pid += 1
                e = r.uniform(0.02, 0.7)
                full = math.ceil(e / h.work - EPS)
                trip = max(1, full // 2) * h.dt
                ps.append(
                    Passenger(
                        pid,
                        e,
                        r.random(),
                        r.randrange(1, 13) * 5,
                        r.random() < 0.8,
                        r.uniform(10, 100),
                        r.uniform(-30, 40),
                        trip,
                        r.choice([5, 10, 15, 20]),
                    )
                )
            h.step(ps, r.random() if k % 6 == 0 else None, r.random() * 0.8 if k % 6 == 0 else None)
    print("PASS: 5 seeds x 120 physical steps = 600 steps")


def adapter_test():
    # Synthetic demonstration of input format, not calibrated demand.
    h = TransportHub(
        [ElectricVehicle(i) for i in range(1, 6)],
        [Bus(1, 4, 20), Bus(2, 4, 20)],
        verbose=False,
        horizon=60,
    )
    data = StageArrivalProvider(
        [6, 7],
        [0.1, 0.5, 1.0],
        [[0.2, 0.5, 0.3]] * 2,
        [0.1, 0.2],
        [[0.5, 0.5]] * 2,
        h,
        bus_access_probability=0.7,
        vot_range=(20, 80),
        bus_bias_range=(-10, 20),
        bus_time_function=lambda soc: 10,
        seed=42,
    )
    gm = GameManager(h, data)
    _, s1, done1 = gm.update(0.2, 0.4, False)
    _, s2, done2 = gm.update(0.3, 0.4, False)
    assert (s1["arrivals"], s2["arrivals"], done1, done2) == (6, 7, False, True)
    print("PASS: 阶段人数守恒 6+7")


def episode_test():
    demand = dict(
        counts=[30, 45],
        price_values=[0.1, 0.5, 1],
        price_weights=[[2, 3, 1]] * 2,
        soc_values=[0.05, 0.1, 0.2],
        soc_weights=[[1, 2, 1]] * 2,
    )
    for flags in (
        {},
        dict(enable_bus=False),
        dict(enable_switching=False),
        dict(enable_idle_soc_check=False, enable_charger_limit=False),
        dict(run_interval=10, enable_validation=False),
    ):
        g = GameManager.from_config(Config(initial_soc=0.35, **flags), **demand)

        def rollout():
            state = g.reset(71)
            assert state["time"] == 0 and not g.get_statistics()
            result = []
            for k in range(2):
                state, flow, done = g.update(0.2, 0.4)
                assert done == (k == 1) and state["time"] == 30 * (k + 1)
                assert flow["arrivals"] == [30, 45][k] and flow == g.get_statistics()
                assert state["beta"] == 0.4 and state["markup"] == 0.2
                if not g.config.enable_bus:
                    assert not flow["bus_board"] and not flow["initial_bus"]
                if not g.config.enable_switching:
                    assert not flow["aev_to_bus"] + flow["bus_to_aev"]
                result.append((state, flow))
            assert g.get_total_statistics()["arrivals"] == 75
            g.hub.validate()
            return result

        assert rollout() == rollout()
    print("PASS: 两阶段统计、重置复现、时间步及实验开关")


def boundaries():
    h = TransportHub(
        [ElectricVehicle(1, 0.4), ElectricVehicle(2, 0.1)],
        [Bus(1, 1, 10)],
        chargers=0,
        verbose=False,
    )
    h.step([], 0, 0.4)
    assert (
        list(h.cq) == [2]
        and list(h.idle) == [1]
        and h.buses[1].state == 1
        and h.snapshot()["BCS"]["util"] == 0
    )
    h = TransportHub(
        [ElectricVehicle(1, 0.1, 0), ElectricVehicle(2, 0.1, 3)], [], chargers=1, verbose=False
    )
    h.step([], 0, 0.5)
    assert list(h.cq) == [2] and h.stage["charging_waiting_time"] == 5
    h = TransportHub([], [], verbose=False, switching_cost=0)
    p = Passenger(1, 0.1, bus_bias=38, vot=0, max_queuetime=5)
    assert h.choose(p, (0, 0))[0] == 1
    p.state = 2
    p.queuetime = 5
    assert h.choose(p, (0, 0))[0] == 2
    for mode in (1, 2, 1):
        h.apply_choice(p, h.choose(p, (0, 10) if mode == 1 else (10, 0)), False)
        assert p.state == mode and p.queuetime == 5
    assert p.switches == 3
    print("PASS: 零桩、满桩、空车发车、阈值相等、成本并列及连续转换")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("测试不能使用 -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", action="store_true", help="打印固定算例14项事件")
    args = parser.parse_args()
    if args.trace:
        demo(True)
    edge_tests()
    adapter_test()
    boundaries()
    episode_test()
    stress()
