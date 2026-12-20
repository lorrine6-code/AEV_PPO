# AEV 联合定价与充电调度 · Baseline PPO

在 VS Code 打开 experiments/train_baseline.py，修改顶部 TRAIN_UPDATES（默认 1000 次 PPO 更新）、POLICY（默认 joint）、SEED 和 RESULTS_DIR，保存后点击运行 Python 文件。无需命令行参数。每次更新默认采集 512 个决策步。复现下方短流程时将 TRAIN_UPDATES 设为 1，分别选择 joint、pricing、charging 运行。训练与评估使用相同的结果目录。同目录同策略重跑会覆盖日志和权重。权重仅供推理。评估自动加入固定、随机及已有的单动作模型。

依赖安装、测试与评估可在仓库根目录执行。评估需先训练 joint。

```powershell
python -m pip install -r requirements.txt
python -m tests.TransportHub_TEST
python -m unittest discover -v
python -X utf8 -m tests.test_interaction
python -m experiments.evaluate_baseline --days 3
```

## 训练回报

每条轨迹为一个模拟日（48 步），累计回报为即时奖励的未折扣和。每次更新默认采样 512 步，跨更新的轨迹在结束时计入当轮均值，末尾未完成部分只报告进度。最近 100 条完整轨迹的均值用于观察趋势。将 PRINT_EACH_STEP 设为 True 可显示逐步累计回报。

results/logs/joint_returns.csv 逐轨迹写入，编号从 1 开始。joint.jsonl 保留原始零基轨迹编号和损失指标，step 增加 cumulative_reward，episode 增加 episode_return，update 增加 mean_episode_return。重跑前请备份同名日志及权重。

## 决策接口

1. experiments/common.py 在每次动作前读取 ENVstate()。decision/mdp/State.py 依次提取时间进度、AEV/公交候车人数、空闲/服务/充电/等桩车辆数、平均 SoC、可用公交容量、距发车分钟、两方式平均等待分钟。归一化分母依次为时域、40、40、四个车队总数、1、总公交容量、发车间隔、两个等待上限。队列可超过参考值。聚合观测未包含逐车剩余任务。默认班次与决策对齐，第10维恒零。
2. decision/baseline_ppo 中两个独立 128×128 Tanh 网络输出高斯均值及状态价值。训练采样，评估取均值，动作按 (tanh(u)+1)/2 映射为加价比例和充电阈值。存储原始 u，联合对数密度含雅可比。单动作对照仅对可控维计算概率比和熵，另一个维度沿用固定策略 (0.2, 0.4) 对应值。随机策略两维独立均匀采样。
3. GameManager.update 保持动作 30 分钟。Reward.py 默认 B 为 (AEV收入 − 0.5 × AEV候车人分钟)/1000。A 仅收入，C 额外扣除充电量乘单位 SoC 成本。参数见 PPO_CONFIG.py，均未标定。B 可能激励通过提价减少排队，需联合检查订单量和退出率。
4. 每次更新采集 512 个决策，跨日重置。日终按有限时域自然终止，无尾值或未完成订单结算。采样段切断保留下一状态价值。GAE 折扣 0.99、λ 0.95，优势标准化，PPO 裁剪 0.2，10 轮随机小批量 64，梯度范数上限 0.5。变换后策略微分熵用重参数化采样估计，可以为负。
5. 合成日共 48 次决策，07–10 时与 17–20 时每阶段 36 人，其余 12 人。训练从种子 42 逐日递增，评估从 100000 开始，各策略按日共用潜在客流。评估日志含每阶段和整日统计，服务份额按登乘数计算，退出率以到达数为分母，利用率为阶段末快照均值。正式实验应另做多种子长训练并检查日终效应。

## 短流程验证

PyTorch 2.6 CPU，每个学习策略仅更新一次。表中为合成日累计奖励，不能用于推断收敛或算法优劣。

|策略|100000|100001|100002|均值|
|---|---:|---:|---:|---:|
|joint|3.7799|4.5079|5.6752|4.6543|
|pricing|3.7852|4.5511|5.7195|4.6853|
|charging|7.6975|8.4335|9.7920|8.6410|
|fixed|7.7685|8.4310|9.7645|8.6547|
|random|4.1932|4.6550|5.6385|4.8289|

## AEV 与公交竞争环境 V3

依据 Word V3 附录 A、B 重构，保留原 DATA 的九个数据处理函数。Python 3.10+，环境和回归测试仅需标准库。建议解压到 D:\zll\paper4\paper4code 下独立的 paper4_v3 子目录，避免同名旧文件被覆盖。进入该子目录运行以下命令。请勿使用 -O，原型校验依赖 assert。

```powershell
python -X utf8 -m tests.TransportHub_TEST
python -X utf8 -m tests.TransportHub_TEST --trace
```

默认运行固定算例、连续演化、边界、需求适配、重复回合及随机压力测试。--trace 额外打印 14 个事件。参考输出在 results/validation 目录。

## 一轮仿真

在项目目录的 Python 解释器中执行。示例使用两组 30 分钟潜在到达量，每个阶段独立给出价格容忍度及往返 SoC 的采样权重。

```python
from environment.TransportHub_CONFIG import Config
from environment.TransportHub_ENV import GameManager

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
