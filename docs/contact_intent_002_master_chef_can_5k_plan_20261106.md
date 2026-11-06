# 002_master_chef_can：5,000 次 SuperMimic 接触意图实验计划

## 实验边界

本实验只使用 DexYCB 的 `002_master_chef_can`，仓库中的对象编号是 `object_id=1`。训练使用 train split 的 20 条轨迹；新缓存 val 有 2 条，只用于检查阶段门槛；最终 test 使用 test split 的 4 条轨迹。test 轨迹和 test 标签不能进入训练 replay、接触候选库、奖励标定或超参数选择。

当前缓存审计已经确认：train 的 20 条轨迹和 test 的 4 条轨迹都有逐帧软的“拇指 + 其他手指”接触几何信号；但现有 `hint_confidence` 过滤后，train 只有 8/20 条和 test 只有 2/4 条仍有同时高置信窗口。这个过滤把 HOI 几何提示和机器人重定向可达性混在一起，不能作为接触意图的唯一门槛。审计文件保存在 `runs/analysis_contact_intent_002_20261106/data_audit.json`，不纳入 Git。

代码审查还发现当前 `info["opposed"]` 和 `bearing_certificate()` 将接触组 5 的 palm 也包含在 thumb 对侧组中，可能把“拇指 + 手掌”误认证为对侧抓握。新实现必须限定 thumb 组 0 对至少一个独立手指组 1–4；掌部载荷可参与总手部支撑，但不能单独认证抓持，并补充 palm-only 反例测试。

HOI 接触只表示“希望在哪个物体区域、按什么顺序形成接触”，不表示法向力、摩擦系数或机器人一定能够复现的抓姿。真实 MuJoCo/Warp 接触、冲量、桌面卸载、离桌和滑移仍是抓握成功的唯一物理标签。

## 稠密奖励的定义

当前奖励的问题不是缺少标量，而是大部分正奖励在没有接触时就已经得到：`A` 阶段有腕部跟随、包络和开手奖励，`G` 阶段仍有 `0.35 * enclosure`，因此策略靠近并保持开手即可得到约 0.54 的回报。新奖励采用“势能差 + 真实物理事件”的形式，所有距离项使用相邻状态差分，避免机器人停在一个高分几何位置刷分。

### 1. 从 HOI 轨迹构造时序接触意图

对每条训练轨迹、每个手指 `i`、每一帧 `t` 保留：

- `c[t,i]`：当前缓存中的软接触概率 `exp(-(distance/0.015)^2)`；
- `a[t,i]`：物体坐标系中的最近表面锚点；
- `n[t,i]`：锚点外法线；
- `conf[t,i]`：接触置信度的时间平滑版本。

对 `c` 做 5 帧平滑并取持久接触，得到事件序列：预接近、首个接触、拇指与任一其他指同时接触、抬升。`grasp_frame` 只作为初始时间提示，不能直接推动任务时钟。锚点应按连续接触片段平滑，避免跨物体两侧的接触切换直接求均值。根据完整网格的表面邻接关系，为 `a[t,i]` 建局部 patch，再映射到策略使用的 64 个表面点；不要对稀疏全局 top-k 点直接求均值，以免把物体两侧混成一个区域。审计观察到锚点最大帧间跳变约 6.4 cm，应对片段边界可视化抽查。

保存 `intent_anchor[t,5,3]`、`intent_normal[t,5,3]`、`intent_radius[t,5]`、`intent_confidence[t,5]`、`intent_phase[t,4]` 和 `intent_opposition[t]`。实现时接触置信度与接近速度使用不同变量名。`intent_confidence` 只由 HOI 的持续性、数据有效性和 patch 稳定性组成；重定向碰撞可达性作为另一个 `robot_reachability` 字段，不能把所有接触意图一起删掉。

### 2. 接触前的密集势能

把手指候选点变换到物体坐标系，计算每组候选点到对应目标 patch 的 soft-min 距离 `d_i`。FK 候选点的顺序是指尖五点、中节五点、近节五点、掌部一点；每指索引应为 `[i, i+5, i+10]`，手掌单独处理。为拇指和 index–pinky 分别计算：

```text
Phi_region = mean_i(conf_i * exp(-(d_i / sigma_d)^2))
Phi_normal = mean_i(conf_i * (1 + dot(v_approach_i, -n_i)/v0).clamp(0, 2)/2)
Phi_close  = mean_i(conf_i * normalized_finger_closure_i)
r_G_pre    = clip(gamma * Phi_region(next) - Phi_region(now), -0.2, 0.2)
             + 0.05 * (Phi_normal(next) - Phi_normal(now))
             + 0.05 * (Phi_close(next) - Phi_close(now))
```

其中 `sigma_d` 先取 8 mm，接触发生后退火到 4 mm；距离进展只在目标接触的时间窗和安全净空内生效。上式系数与 8/4 mm 仅是待校准初值，要用真实梯度和接触事件检查。闭合度不能假设关节角越大越闭；先按 Inspire URDF 限位与 MuJoCo 接触探针为六路驱动标定开合方向，再归一化 `Phi_close`。A 阶段保留碰撞检查后的腕部参考和安全速度项，但开手项只能在 A 生效；G 阶段移除 `finger_open`、示范腕轨迹和延长的开手参考。一次 G 尝试的目标 patch 必须固定，只有真实接触事件或一次重新规划才能改变目标，防止策略靠移动目标虚增势能差。

### 3. 真实接触后的密集物理奖励

使用每个控制步的真实接触读数，按物体重量归一化。接触组索引固定为 thumb/index/middle/ring/pinky/palm/table，即 `[0,1,2,3,4,5,6]`；对侧项只用 thumb 组 0 和 finger 组 1–4，支撑合力才汇总 hand 组 0–5：

```text
L_thumb = clamp(normal_load_thumb / weight, 0, 1)
L_other = clamp(max(normal_load_index..pinky) / weight, 0, 1)
L_opp   = 2 * L_thumb * L_other / (L_thumb + L_other + eps)
U       = smoothstep(clamp((1 - table_load/weight - 0.12) / 0.5, 0, 1))
H       = smoothstep(clamp((hand_upward_impulse/(weight*dt) - 0.25) / 0.5, 0, 1))
Q_slip  = exp(-(slip / 0.06)^2)
Q_clear = smoothstep(clamp((clearance - 0.006) / 0.012, 0, 1))
```

G 阶段奖励相邻步增量：

```text
r_contact = 0.25 * (L_opp(next) - L_opp(now))
r_unload  = 0.20 * L_opp(next) * (U(next) - U(now))
r_lift    = 0.20 * L_opp(next) * U(next) * (Q_clear(next) - Q_clear(now))
r_stable  = 0.20 * L_opp(next) * U(next) * H(next) * Q_slip(next) # 每个稳定步
```

接触前主项用势能差 `gamma * Phi_region(next) - Phi_region(now)`，不对高分位置每步发固定奖励。撞击、穿透、推滚、桌面侧向冲量、滑移和动作突变是连续惩罚。没有 `L_opp` 时卸载、抬升和稳定保持收益必须为零；单指或 palm-only 不能获得抓握收益。稳定项按每个稳定控制步给小额占有奖励，提供持续夹持梯度；真实执行连续 6 步（0.12 s）认证后才推进 G→C，最终评估仍需连续 2 s。调和最小值在任一对侧载荷为零时严格为零；`U`、`H`、`Q_clear` 使用零基线 smoothstep，避免 sigmoid 在无事件时产生虚假保持奖励。所有软代理只用于可微奖励，成功认证仍按真实物理阈值。

奖励接口需要同时接收 `(state_before, state_after, info, previous_info)`，并在真实采集和 WM 想象中使用同一公式。`previous_info` 只保存载荷、桌面冲量、净空和滑移等必要量，避免把当前奖励改成依赖不可复现的历史全量。

## 架构改动

### A/G/C 事件状态

在 `interaction.py` 增加独立的 `KAPPA` 意图进度和硬 `MODE`（A、G、C）。`TAU` 在 G 阶段冻结；只有真实物理事件满足“对侧有载荷 → 桌面卸载 → 连续 6 步承载”时才进入 C。失稳后暂停 `TAU`，返回 G 重新夹持。想象内使用停止梯度的模式选择和已校准的平滑代理，防止 Actor 通过改变连续阶段权重逃回 A。

### 参考目标与策略输入

在 `data/derived.py` 和 `data/library.py` 生成、插值并返回接触意图 patch。`goal_features` 加入物体坐标系的锚点 patch、外法线、半径、接触相位和拇指—其他指配对关系；G 时屏蔽原始手腕/手指参考，只保留物体位姿、意图区域和目标物体运动。同步更新 `models/policy.py`、`models/state.py` 的输入维度，移除硬编码 `GOAL_DIM=48`，从特征构造函数集中推导维度并递增 schema/checkpoint 版本。

### 动作与探索

在 `models/policy.py` 中将六路手指输出改为“绝对目标 + 阶段闭指残差”，G 阶段初始残差为零但不将绝对目标饱和到开手端；`trainer.py` 的结构化探针覆盖小幅闭指、逐指错相闭合、拇指先闭和抬腕四类动作。探针始终在真实物理环境执行，保存完整状态、执行器目标、任务记忆和来源 clip/frame；它们可以作为 WM 训练课程，不能计入桌面首帧成功率。

### Replay 与世界模型

在 `replay.py` 将样本按无接触、单侧接触、对侧接触、桌面卸载、承载、滑落、A/G 和 G/C 边界分层，并锁定稀有正样本，防止环形缓存覆盖。`models/world_model.py` 对接触载荷、冲量、滑移、手响应和物体 SE(3) 使用阶段均衡的多步损失；静置样本不能主导总体 WM loss。只有在同阶段真实闭指/松指/抬腕配对响应和 1/4/8 步预测都优于静止、匀速基线后，才递增对应 `trust_contact`、`trust_bearing` 和想象跨度。

## 5,000 次训练配置

先完成代码、缓存和单元检查，再启动一个全新的 run；不续训旧 `final.pt`。配置建议如下，保持 SuperMimic 的确定性 Actor + WM/BPTT + critic 尾项，不使用 PPO：

```yaml
paths:
  cache: artifacts/contact_intent_002_20261106
object_id: 1                 # 002_master_chef_can
device: cuda:1               # scripts/hm 会隔离为逻辑 cuda:0
backend: warp
num_envs: 2048
iterations: 5000
collect_steps: 8
wm_updates: 4
actor_updates: 1
batch_size: 512
wm_batch_size: 512
actor_batch_size: 512
wm_window: 8
horizon: 16
future_frames: 8
history: 3
hidden: 512
gpu_replay: true
replay_steps: 512
warmup_iterations: 50
ramp_iterations: 500
dynamic_starts: true
carry_starts: false
certify_steps: 6
lift_clearance: 0.012
max_slip: 0.05
checkpoint_every: 100
wall_checkpoint_minutes: 10
response_every: 50
gradient_every: 50
model_variant: contact_rigid
run_dir: runs/contact_intent_002_master_chef_can_5k_20261106
```

2048 环境、8 步采集，每轮 16,384 个环境转移；5,000 次共有 81,920,000 个环境转移。旧版 441 次迭代约 3 小时；新配置的前 100 次实际吞吐用于估算总时长，不能预先承诺固定墙钟时间。吞吐不足时先记录调整并降低环境数、WM 更新数或 batch，不能减少 5,000 次更新或改变对象/split。训练中将近物课程比例从 40% 降至 15%，桌面首帧比例从 30% 升至 70%，避免课程起点伪造最终成功；这些比例要实现成显式可记录的调度，现有 `Runner.reset()` 的固定比例不能直接满足该计划。

## 执行顺序

1. **数据与几何审计。** 只准备 `object_id=1` 的 train/val/test 到独立 cache `artifacts/contact_intent_002_20261106`；确认三个 split 无来源重叠。不要覆盖已有 `artifacts/dexycb`。当前旧缓存 SDF 标为无效且全部为正，新 cache 要重建场景、采样点、法线和 SDF；接触意图先用通过校验的表面点/法线，SDF 通过内部负点、外部正点及碰撞代理对照后才启用。
2. **不做独立 smoke 训练。** 先运行 Python 编译、`scripts/test -q`、意图字段/patch 平滑/奖励边界/JSON 报告单元测试；测试必须证明无接触时物理奖励为零、单指接触不能产生 `L_opp`、距离进展的静止状态增量为零、NaN/穿透会惩罚。
3. **启动 5,000 次正式 run。** 使用物理 GPU 1、共享 `/data1/jiaozx/DexEffect/.venv/bin/python` 和当前 Git 工作树；生成 source manifest、数据 hash、Git revision、requested config。禁止使用 test clip 采样接触候选或 replay。
4. **中途诊断。** 在完成 250、500、1000、2500、5000 次更新时保存 checkpoint 和指标，检查动作分布、单侧接触、真实对侧、卸载和短时离桌是否依次出现。仅学习指标落后时仍继续完成 5,000 次，并如实报告失败；只有发现数据错分、物理接触标签错算、NaN 或仿真不稳定等有效性问题才暂停修复，修复后用新 run 完整重跑 5,000 次。中途 checkpoint 不能冒充最终结果。
5. **固定同一 checkpoint 做评估。** 对 train 全部 20 条、val 2 条、test 全部 4 条从桌面静态起点评估；另列近物快照诊断，不把快照成功并入桌面成功率。生成 `eval_train`、`eval_test`、`physics_train`、`physics_test`、视频和 reward breakdown。

## 验收指标与消融

每个 split 报告：首次真实接触率、拇指—其他指同子步有载荷率、桌面卸载率、连续 0.12 s 承载率、连续 2 s 抓握率、完整搬运率、物体位置/旋转误差、滑落率、失败原因和每指动作饱和率。世界模型另报各阶段各跨度相对静止/匀速基线的 RMSE、接触载荷误差、闭/开/抬动作响应方向一致性及 trust。

5,000 次只做一个主实验；若门槛失败，再用同一数据和预算做三个短消融：

1. `no_intent`：保留真实物理奖励，屏蔽 HOI patch；
2. `intent_no_physics`：保留接触区域势能，屏蔽真实载荷奖励；
3. `intent_full`：完整方案。

三者必须使用相同 train/val/test、起点比例、随机种子和环境步数。只有 `intent_full` 在真实对侧接触和承载指标上超过两个消融，才能把 HOI 时序意图称为有效贡献；若三者真实事件都为零，优先检查动作分布、接触门和物理重置，不能用奖励均值或 WM loss 宣称成功。

## 命令与产物

实现后新增配置 `configs/contact_intent_002_master_chef_can_5k.yaml`，并执行：

```bash
scripts/hm prepare --config configs/contact_intent_002_master_chef_can_5k.yaml --split train --object-id 1 --limit 100
scripts/hm prepare --config configs/contact_intent_002_master_chef_can_5k.yaml --split val   --object-id 1 --limit 100
scripts/hm prepare --config configs/contact_intent_002_master_chef_can_5k.yaml --split test  --object-id 1 --limit 100
/data1/jiaozx/DexEffect/.venv/bin/python scripts/train_then_evaluate.py \
  --config configs/contact_intent_002_master_chef_can_5k.yaml \
  --run-dir runs/contact_intent_002_master_chef_can_5k_20261106 \
  --minutes 0
```

`--minutes 0` 表示由 `iterations: 5000` 控制结束；若机器时间预算另有限制，应明确记录未完成的迭代数，不能把中途 checkpoint 当成 5,000 次结果。所有 checkpoint、replay、日志和视频留在 `runs`，不进入 Git。

本计划只规定修改和验证路径；新奖励、接触意图、事件状态机和 5,000 次训练尚未实现，也没有将任何未完成训练报告为结果。
