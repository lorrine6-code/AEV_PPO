# AEV 与公交竞争环境 V3

依据 Word V3 附录 A、B 重构，保留原 DATA 的九个数据处理函数。Python 3.10+，环境和回归测试仅需标准库。建议解压到 D:\zll\paper4\paper4code 下独立的 paper4_v3 子目录，避免同名旧文件被覆盖。进入该子目录运行以下命令。请勿使用 -O，原型校验依赖 assert。

```powershell
python -X utf8 TransportHub_TEST.py
python -X utf8 TransportHub_TEST.py --trace
```

默认运行固定算例、连续演化、边界、需求适配、重复回合及随机压力测试。--trace 额外打印 14 个事件。参考输出在 validation 目录。

## 一轮仿真

在项目目录的 Python 解释器中执行。示例使用两组 30 分钟潜在到达量，每个阶段独立给出价格容忍度及往返 SoC 的采样权重。

```python
from TransportHub_CONFIG import Config
from TransportHub_ENV import GameManager

env = GameManager.from_config(
    Config(horizon=60, seed=42),
    counts=[30, 45],
    price_values=[0.1, 0.5, 1.0],
    price_weights=[[2, 3, 1], [1, 3, 2]],
    soc_values=[0.05, 0.1, 0.2],
    soc_weights=[[1, 2, 1], [2, 2, 1]],
)
state = env.reset(seed=42)
done = False
while not done:
    state, flow, done = env.update(0.2, 0.4)
    print(state["time"], flow["arrivals"], flow["aev_revenue"], flow["exit_total"])
print(env.get_total_statistics())
```

## 接口及计量口径

- CONFIG 的 Config 是不可变示例配置。working_soc、charging_speed 均按 30 分钟填写。运行步必须整除 30 分钟、决策步、发车间隔及乘车和周转时间。horizon 为分钟，必须等于 counts 长度乘 30，且能整除为完整决策阶段。
- DATA 的 StageArrivalProvider 使用局部随机种子，先生成整轮需求，逐人均匀分入阶段内的物理步。price_values 是可接受加价比例，soc_values 取 (0,1]。权重按行对应各阶段。乘车去程按往返步数的一半向上取整。公交乘车时间默认固定，可向 from_config 传 bus_time_function，输入需求 SoC，返回正整数分钟，不超过周转时间。等待上限从 max_queue_time 候选值中等概率抽取。时间价值单位元/小时，公交偏好成本、切换成本单位元。
- ENV 的 GameManager.from_config 支持 reset(seed) 和 Initial()。直接构造 GameManager(hub, provider) 用于自定义初态或外部需求，每轮需重新构造。ENVstate() 返回当前快照，get_statistics() 返回上个决策阶段统计，get_total_statistics() 返回累计统计。调试时可传 showmessage=True。底层 TransportHub.step 每次推进一个物理步，仅在决策边界接受两个动作。
- update 两个动作为非负加价比例和 [0,1] 充电阈值。默认保持 6 个物理步。返回末状态、阶段流量和结束标志。达到时长直接停止，保留在途及候车存量。状态中的 Passenger 按 0 新增、1/2 候车、3/4 在途、5/6 完成、7 退出统计，各对顺序为 AEV、公交。AEV 的 0 至 3 分别是充电、空闲、服务、等桩。soc_bins 按 0.2 分组，末组包含 1。mean_wait 为两种方式当前候车乘客的平均累计等待分钟。
- aev_revenue、bus_revenue 为登乘收入（元），未扣成本。energy_used、energy_charged 为全车队 SoC 变化量之和。aev_waiting_time、bus_waiting_time 按人分钟累计，charging_waiting_time 按车分钟累计。aev_to_bus 和 bus_to_aev 记录转换次数。exit_total 仅统计选择退出和实际超时退出。未发生的细分计数用 flow.get(key, 0) 读取。
- enable_bus=False 关闭公交。enable_switching=False 时原方式不可行即退出，初始选择仍可选两种方式。enable_charger_limit=False 将桩数设为车辆数。enable_idle_soc_check=False 关闭空闲车辆分流，仍检查回场车辆。enable_validation=False 可跳过每步完整关联校验。上述开关通过 Config 传入 from_config。
- 旧函数按需安装 numpy、pandas、openpyxl。JPCSUBWAYdata(root) 查找 root/data/2025年 下原目录结构的 2 号线 Excel。旧阶段客流生成函数使用 NumPy 全局随机源，若在生成 counts 时需要复现，须另行设置 numpy.random.seed。传入的 counts 不再额外扰动。原始 Excel 未随包提供。
- 需求口径、公交参数和行为分布尚未实证标定。V3 等待预测不预知同批选择或未来需求，也未完整模拟未来排桩。保留全量历史乘客便于核验，长回合训练前应评估内存和速度。正式策略观测向量、奖励及算法训练留待 MDP 确定。
