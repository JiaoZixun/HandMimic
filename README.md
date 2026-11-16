# HandMimic

新增 DexEffect 两阶段接触实验入口 `scripts/hm two-stage`：沿用 MANO/七手表面的 **18 部位 × 掌侧 P / 侧面 L / 背侧 D**，增加物体系区域—斑块映射；阶段 A 固定物体、在线 WM/BPTT 和低速接触反馈，阶段 B 从真实 A 快照释放物体、先做真实 PPO。首轮物理执行支持 Inspire，七手数据接口保留缺指掩码。实现、检查记录和命令见 [两阶段实施记录](docs/DexEffect_Two_Stage_Implementation.md)，设计依据为 [实验计划](docs/DexEffect_Two_Stage_Contact_Experiment_Plan.md)。本次只修改代码、准备缓存和执行回归检查，未启动训练。

当前 `supermimic-three-stage-grasp` 分支新增 `endpoint_trajectory`：物体轨迹与静态 HOI 接触区域交集输入共享策略，输出 24 维指尖/掌心目标，经形态专属小网络生成 qpos/PD 目标，由 WM/BPTT 优化。接触方式和夹持松紧由任务反馈学习，不强制对侧握持。单物体首轮配置为 `configs/can_endpoint_trajectory_500.yaml`；实现、数据预处理、迁移训练及正式训练/评估命令见 [端点任务方案](docs/SUPERMIMIC_THREE_STAGE_GRASP.md#8-共性端点策略与形态专属-qpos-适配器当前实现)。

当前 `origin-supermimic` 分支的正式方案为**原始 SuperMimic 纯运动跟踪适配**：
保留论文网络、八项跟踪奖励和 WM/BPTT/critic 训练流程，当前物体的20/2/4条手部序列，
500个向量控制步，物理GPU 1。完整来源、参数、手部适配和复现限制见
[原始 SuperMimic 实现说明](docs/ORIGIN_SUPERMIMIC.md)。本次交付不启动正式训练。

```bash
scripts/hm-supermimic audit
scripts/hm-supermimic train --config configs/origin_supermimic_can_500.yaml
scripts/hm-supermimic evaluate \
  --checkpoint runs/origin_supermimic_002_master_chef_can_500_gpu1/final.pt \
  --output runs/origin_supermimic_002_master_chef_can_500_gpu1/evaluation
```

以下内容保留为 legacy manipulation 实验说明；其 `scripts/hm` 和
`train_then_evaluate.py` 入口不用于 `origin-supermimic` 实验。

DexYCB 人手 HOI → Inspire 右手，保留一个联合手—物世界模型和 SuperMimic 风格的在线仿真采样、多步模型拟合、BPTT 策略更新。当前实现依据 [2026-11-05 抓握与搬运方案](docs/HandMimic_Physics_Grasp_Transport_Implementation_Plan_20261105.md) 改为连续的接近、掌侧包络、承载离桌与搬运。实现和检查记录见 [v2 实施记录](docs/implementation_v2_20261105.md)。

**v2 不是旧 checkpoint 的续训。** 缓存、动作语义、接触标签、WM 和任务状态均已版本化，v1 checkpoint 拒绝加载到 v2。旧实验结果见 [历史评估](docs/evaluation_20261105.md)；工程检查不表示已经学会抓取。

## 运行

复用 `/data1/jiaozx/DexEffect/.venv/bin/python`。所有 GPU 实验使用物理 GPU 1；`scripts/hm` 隔离后进程内为 `cuda:0`。不创建新环境，不下载 Torch。

```bash
cd /data1/jiaozx/HandMimic

# 现有 v1 参考显式迁移：保留原始轨迹和 baseline_v1 备份
./scripts/hm upgrade-cache --config configs/formal.yaml

# 新数据：官方 s0 split，右手，当前对象为 YCB 1
./scripts/hm prepare --config configs/formal.yaml --split train --limit 100
./scripts/hm prepare --config configs/formal.yaml --split test --limit 100

# 正式训练：2048 环境、180 分钟；之后自动评估及生成三窗口视频
/data1/jiaozx/DexEffect/.venv/bin/python scripts/train_then_evaluate.py \
  --config configs/formal.yaml --minutes 180 --run-dir runs/NEW_V2_RUN

# 独立评估；train 默认最多 100 条唯一序列
./scripts/hm evaluate --checkpoint runs/NEW_V2_RUN/final.pt \
  --split test --output artifacts/v2_test

# 必要的单元/物理/梯度回归检查，不创建短训练实验目录
./scripts/test -q
ruff check src scripts tests
```

现有数据为 **20 train / 1 val / 4 test**，不足 100 条时全部使用，不重复凑数。`runs` 只保存配置、Git revision、文件校验值、模型、日志和可视化；从当前仓库直接执行代码，不将代码复制到 `runs`。代码、配置、测试、文档由 Git 管理；数据、MANO、环境、参考 checkout、模型与视频不纳入版本管理。

## v2 闭环

- 原始重定向及其穿透保留作回溯；另派生开手预抓取、安全退让、限速及帧间扫掠参考。掌心坐标包含真实 URDF `base_joint` 固定变换；可夹持区域由开/半闭/闭合 FK 标定。必要时延长接近时间，物体原始空间轨迹不移动。
- 连续记忆为 `n, b, tau_o, elapsed, stable, initial_object_position`。阶段权重为 `(1-b)(1-n), (1-b)n, b`。手指是独立绝对目标；腕部接近前馈在近物前随 `n` 退出。真实执行与想象共享同一目标控制器。
- 一个联合 WM 包含手部响应、局部接触作用和质心刚体积分。分组为五指、掌侧和桌面；局部作用非负、切向受摩擦锥约束。远场紧支撑门控关闭手的物体作用；桌面头不读取手或动作，避免空手抬腕改变桌面载荷。物体目标轨迹不进入动力学。
- native/Warp 都在每个物理子步积算世界系线冲量和绕质心角冲量，记录载荷均值/峰值、滑移、法向接近速度、同子步对侧接触与桌面净空。MuJoCo 自由关节原点、质心与体坐标角速度有明确转换。
- A/G 静态起点来自碰撞检查后的桌面、空手近物状态。动态 G/C 只存真实 rollout 快照；C 必须连续认证离桌承载。动态恢复位置、速度、目标、warmstart、外力、任务记忆和策略历史，不能用悬空参考或想象状态创建 C。
- replay 按源 clip 留出，带 episode 和绝对时间戳；按 A/G/C 与阶段交界窗口分层。想象连续递推任务时钟，阶段交叉不重置、不 detach。记录分项动作梯度；critic 由近期真实转移的 TD 回报校准。阶段信任结合留出跨度误差与独立配对仿真动作响应。

## 评估口径

主评估始终从静态桌面首帧开始。抓取需手部支撑、桌面卸载、足够净空、低滑移，并在真实物理时间内连续保持 2 秒；旧低层任务另要求同子步对侧载荷，`endpoint_trajectory` 将对侧接触仅作为诊断。完整搬运还需按顺序通过物体路径、到达原始轨迹终点并保持。参考结束后继续真实闭环；失败定格不计执行时间。

自动输出：

- `eval_train/report.json`、`eval_test/report.json` 和逐步物理/接触/任务轨迹 NPZ；
- train/test 各第一条的三窗口视频：**MANO 人手运动学 / Inspire URDF 重定向运动学 / WM 训练策略在 MuJoCo 中的实际物理交互**。右栏附掌侧区域、阶段权重、事件及有效执行时间；保留 MANO 每帧绑定正确 OpenGL context 的修复；
- `physics_train.json`、`physics_test.json`：按阶段、1/4/8/32 步跨度报告误差，对比静止、匀速与同次初始 WM；从同一真实快照比较闭指、松手、抬腕响应。没有承载样本时明确报告缺失，不能据整体 WM loss 宣称学会了承载；
- 独立的真实 C 快照搬运诊断，以及旧位姿阈值指标，均不替代桌面完整任务成功率；
- `EVALUATION.md`、`progress.json`、`metrics.jsonl`、TensorBoard 及 Git/data provenance。

## 对照和限制

`configs/ablation_continuous_mlp.yaml` 保留连续任务层而用旧式自由状态增量 MLP；`ablation_no_pregrasp.yaml` 取消修正接近目标；`ablation_no_c_starts.yaml` 取消 C 起点采样。它们与完整方案使用相同正式预算，应独立训练后比较。v1 原版对照使用 `0102c87` 和备份的 v1 数据，不把旧权重混入新模型。

目前仍是单对象仿真研究实现，未做真机验证或摩擦/驱动力实机辨识。WM 使用稀疏表面法线和 16 个连杆候选作为可微几何近似，实际碰撞与力标签始终来自完整 MuJoCo 几何；缓存还保留碰撞代理的 24³ SDF 作核查。接触带、净空、滑移和认证阈值已显式配置，正式对照前应固定。架构与梯度回归通过不能证明真实抓取成功或物理因果泛化，必须查看正式评估。

参考代码固定版本和授权见 [third_party/README.md](third_party/README.md)。用户方案文档保留为设计与验收依据，未把其预期效果作为已获得的结果。
