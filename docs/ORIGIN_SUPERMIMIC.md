# 原始 SuperMimic 的 Inspire / DexYCB 适配

本分支 `origin-supermimic` 实现纯运动跟踪版本。训练入口为
`scripts/hm-supermimic`，代码在 `src/handmimic/origin_supermimic/`。
旧版 contact-intent / object-trajectory 模块保留以便比较，但新入口不调用这些
trainer、policy、world model、reward、task state machine 或评估指标。

## 来源与复现边界

1. **论文**：*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*，
   [arXiv:2610.28480](https://arxiv.org/abs/2610.28480)，核对 §3、附录 A/C/D/F。
   本次读取的 PDF SHA256 为
   `fe213017ab062f4acc3965da89abd3c29969163e144a2628a662b8ce46691009`。
2. **公开复现**：[SuperMimic-Repro-Sim2Real](https://github.com/NJU-R-L-Group-Embodied-Lab/SuperMimic-Repro-Sim2Real)，
   固定 commit `f8f60d7bbdba68468c050ef100af02d752ca238e`，该仓库基于
   [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)。
   **这是第三方复现，不称为作者官方代码**。其 `docs/METHOD.md` 区分论文规定与实现者选择。
3. `replay.py`、`schedule.py` 直接适配上述固定版本；网络、解析 head、积分、WM loss、
   BPTT、critic targets 和 reset sampler 按其实现核对后迁移到手部尺寸。
   MIT 授权保留在 `third_party/SuperMimic-LICENSE`。
4. 本次仅复现 motion-tracking interface。论文的 velocity interface、PPO 比较、多 GPU
   和真人形硬件部署不在此次手部训练范围内。

这是一份**保留原版网络架构、奖励公式及训练算法的形态适配**，不是 G1/BONES-SEED
实验的逐位复现。Inspire 的关节、腕部执行器、资产、数据和算力不同；500 次是用户指定
的预算，论文为 320,000 次，不能用未运行的 500 次实验声称达到了论文性能。

## 论文规定与本实现

| 项目 | 实现 |
|---|---|
| Dynamics MLP | `2048, 2048, 2048`；SiLU；末层零初始化 |
| Motion encoder | `2048, 1024, 512, 256` → 32 维 tanh latent |
| Shared decoder | latent + 10 帧 proprio history → `2048,1024,512,256` → 无界确定性动作 |
| Critic | 状态、goal、sim context → `256,128` → scalar |
| World-model heads | 学习动力学、学习终止概率；解析可微 observation / FK / reward |
| WM loss | 真实 replay 上 8 步自回归；归一状态误差平方**维度求和**；termination BCE 权重 1 |
| WM 优化 | Adam 2e-4；每次更新连续 10 个 batch，每个 2048 窗口；norm clip 1 |
| Actor | 4096 个 replay 初始状态；H=32；冻结 WM/critic 参数但保留输入梯度；`-J/H` |
| Actor 优化 | Adam，β=(.9,.95)，2e-4；先 norm clip 1，再逐元素 clip .1 |
| 目标 | `J = Σ γ^t c_t r_(t+1) + γ^H c_H V(s_H,g_H,ξ)`；`c_(t+1)=c_t(1-dhat_(t+1))` |
| Critic | 想象轨迹的固定 λ-return targets；γ=.99、λ=.95；5 epochs × 4 shuffled minibatches；MSE；norm clip 1 |
| Critic bootstrap | 当前 critic；**无 target/EMA critic**；actor terminal value 对状态可微 |
| 环境与 replay | 4096 个 MuJoCo Warp 环境；每环境容量 1000 步；真实终止额外写 terminal row |
| 控制频率 | dt=.02 s；4 个 .005 s physics substeps |
| 噪声 | 真实执行动作 `clean + N(0,.1²)`；replay 存 executed；history/smoothness 用 clean；想象无动作噪声 |
| Sensor noise | joints ±.01 rad、joint rates ±.5 rad/s、IMU angular ±.2、gravity ±.05；history term-major |
| Goal | 当前 t 到 t+9，序列末帧保持；原版各项及 6 维腕部坐标/速度适配 |
| 更新比率 | 每向量控制步积累 .4；每次更新 10 WM + 1 actor + 20 critic optimizer steps |
| LR | 按第三方实现把 cosine 周期同比缩至总预算的 250000/320000，下降到 .03× 后保持 |
| 训练终止 | root 高度误差 >.25 m 或两 root 局部重力 z 分量之差绝对值 >.8 |
| Timeout | clip end 或 10 s，仅 timeout，不作为 failure/termination BCE 正例；想象末帧保持 |

除尺寸外，SiLU、固定输入/误差尺度、显式速度积分、末层初始化、termination MLP(64,64)、
BCE 权重、40 步 fill、逐个 WM batch optimizer step、history padding、reset 噪声及 sampler
估计细节等是**论文未完全指定、从上述第三方实现选定的实现约定**。

### 唯一奖励：Table A.2 的八项

所有项乘控制周期 .02，正项理论上界合计为 .1/步；不裁剪总奖励。
Tracked bodies 为 URDF 的 base 与所有子连杆，anchor/root 均为自由腕 `base`。

| 项目 | 公式 / 尺度 | 权重 |
|---|---|---:|
| Body position | `exp(-mean_b ||pdes-p||²/.3²)` | 1 |
| Body orientation | `exp(-mean_b ||log(Rdes Rᵀ)||²/.4²)` | 1 |
| Body linear velocity | `exp(-mean_b ||vdes-v||²/1²)` | 1 |
| Body angular velocity | `exp(-mean_b ||wdes-w||²/3.14²)` | 1 |
| Root position | `exp(-||pdes-p||²/.3²)` | .5 |
| Root orientation | `exp(-||log(Rdes Rᵀ)||²/.4²)` | .5 |
| Action rate | `Σ(a_clean-a_clean_previous)²` | -.1 |
| Joint limit | `Σ[max(0,q-hi_soft)+max(0,lo_soft-q)]`，URDF range 的 .9 软范围 | -2 |

Body position/orientation 按 BeyondMimic 的 robot anchor XY + yaw 重锚；z/roll/pitch
保留 reference。Root 和速度项使用原始 world quantities。几何碰撞照常参与物理，
但无 self-collision penalty。没有物体、可供性、接触、对向接触、承载、抓握/搬运成功奖励，
没有 action magnitude / torque / hinge / safety reward，也没有 reference residual/hint controller。
数值 NaN/溢出会令训练异常退出并写 failure 文件，不伪装成一种新任务终止。

### 必须明确的手部适配

- **任务**：物体 ID 1 (`002_master_chef_can`) 只筛选数据。纯手部参考取现有缓存
  `raw_states[:,:37]`，不读取 contact/affordance/approach 字段。训练物理场景删除被操作
  物体及其资产，保留 Inspire 和地面/桌面，启用正常自碰撞、重力，去掉旧 gravcomp。
  所以这个实验不回答“能否抓起/搬运物体”，只回答手部动作跟踪。
- **轨迹**：沿用原始右手 retarget 及一次性 Z-up 标定。只保留原始手标签有效的最长连续
  区间；不会跨缺失标签插值或以旧版 collision-free approach 替换动作。以 50 Hz
  原始姿态重新计算 wrist linear / body-angular / joint derivatives；不继承旧缓存中的零速度。
- **状态**：37 维 `[p(3),q_wxyz(4),joint(12),v_world(3),w_body(3),joint_rate(12)]`。
  六个 mimic 关节仍有真实动力学/equality 约束及学习状态，FK 不强制抹去其动态误差。
- **动作**：12 维 = 6 维虚拟腕执行器 + 6 个指驱动。全部为绝对 PD setpoint，
  `q_sp=q0+alpha*a`，无 tanh、setpoint 累积、目标 drift clamp 或参考动作叠加。
  虚拟腕位移/旋转向量默认 `[0,0,.25,0,0,0]`，指驱动默认 0。
  手指 kp=8、kd=.15、effort=1 Nm；腕平移 kp=400、kd=40、force=60 N；
  腕旋转 kp=20、kd=1、torque=4 Nm，沿用现有 Inspire 有限 PD 的物理参数。
  依照公开 G1/BeyondMimic 的 `alpha=.25*effort/kp` 规则，腕平移 alpha=.0375 m、
  腕旋转 alpha=.05 rad、手指 alpha=.03125 rad。actuator 保留物理力限，关闭 ctrl clipping。
- **可观测性**：G1 的浮动 root 无直接 action，Inspire 自由腕却有 6 个外部 action。
  因此将腕部世界位置/旋转向量及线/角速度作为六维虚拟关节加入 proprio/goal，避免让
  绝对腕设定成为不可观测控制问题。54 维 proprio ×10 history；46 维 goal ×10 future。
  腕平移传感器噪声为 0，腕旋转坐标 ±.01；其余按原版对应项。
- **WM/Critic features**：保留完整腕部世界位置及 rot6d，39 维特征，而非 G1 的去 XY/yaw
  canonical state，以对应绝对世界腕 setpoint。Critic 无第三方代码的额外 root-error head。
  输入/输出层只因该维数改变，hidden widths 和优化流程维持原版。
- **可微动力学积分**：沿用公开实现的 heading-frame `dv/dp`，body-frame `dw/dtheta`、
  joint `dqd/dq`，先更新速度再积分 pose。输出尺度依次为 .3/.5/2/.01/.02/.02；
  状态 loss 的 p/rot/v/w/joint/joint-rate 尺度为 .05/.1/.5/1/.1/2。
- **随机化**：friction U[.3,1.2] 每 episode、关节 encoder bias U[-.01,.01] 每 episode，
  观测加 bias、驱动 setpoint 减 bias。G1 torso COM 改成 Inspire palm COM，startup
  沿用 x±.025 m、y/z±.05 m，不暗改范围；作为 16 维 ξ 送给 WM/critic。
  reset 时沿用公开实现 root pose、velocity、joint position 噪声，保留参考速度；
  joint reset clamp 到 soft limits。没有运行中 root push、额外 gain/mass/action-delay/IMU 随机化。
- **内存**：对 actor 和想象 step 做 PyTorch activation checkpoint，保持随机数重放、
  梯度和 batch/horizon 不变，不通过缩小网络或 batch 来隐藏显存不足。

## 数据范围、reset 与预算

manifest：`artifacts/object_reference_002_v3/split_manifest.json`。
原始手参考缓存：`artifacts/contact_intent_002_20261106`（名称含 contact，实际只读 raw poses
与来源/时间元数据）。Train 20 clips /2162 frames，Val 2/239，Test 4/437。
每条原始片段约 1.34–2.44 秒；不是对象-only 缓存中更长的物体轨迹，缺失手标签处不构造手动作。
三组 source 严格不重叠；只从 Train replay 更新网络。

Reset 采用 D.1 的 1 s bins 与 50% uniform +40% low-return softmax +10%历史权重。
Gmax=.1/(1-.99)=10，temperature=25；历史 EMA=.01，return estimate alpha=max(.05,1/(visits+1))。
后两者及 horizon-normalized return 是第三方实现选择；正常 clip-end 的短片段不会被误当作
10 秒截断丢弃，只有实际 10 秒 timeout 且剩余少于100步的样本不更新 sampler。
失败后未执行的参考余帧以零回报影响 difficulty。Sampler statistics 随 checkpoint 保存。

**500 次 = 500 个向量环境控制步，总计 2,048,000 个环境 transition**；前 40 次为 replay
warmup、从第40步开始累计 UTD=.4，预计184次 WM/actor update，1840 个 WM optimizer
steps、184 个 actor optimizer steps、3680 个 critic optimizer steps。学习率第390步到 floor。
这遵循固定公开版本把 iteration 理解为 vector env step 的口径，**不是旧版500×8步**。
训练结果会记录实际 update 数，不能把500次误写成500次梯度更新。

## 执行与产物

统一复用 `/data1/jiaozx/DexEffect/.venv/bin/python`，launcher 在导入 Torch 前强制
`CUDA_VISIBLE_DEVICES=1`，程序内逻辑 `cuda:0` 即物理 GPU 1。

```bash
# 数据/配置/来源审计，不训练
scripts/hm-supermimic audit --output artifacts/origin_supermimic_readiness_20261109.json

# 用户确认开训后：正式500次；不另做 smoke training
scripts/hm-supermimic train --config configs/origin_supermimic_can_500.yaml

# 正式训练结束后再评估全部26条序列，每条一次
scripts/hm-supermimic evaluate \
  --checkpoint runs/origin_supermimic_002_master_chef_can_500_gpu1/final.pt \
  --output runs/origin_supermimic_002_master_chef_can_500_gpu1/evaluation
```

正式训练拒绝 dirty Git tree、非空 run directory，保留 source/config/data SHA256、Git revision、
配置、各 update metrics、initial/每50次/final checkpoint、sampler 与 optimizer state。
源代码不复制到 runs，数据/环境/权重/参考 checkout/日志不进 Git。
checkpoint 可用于评估；本入口**不提供假装精确的 resume**，因为未序列化整个 simulator/replay/RNG。
训练异常不写 completed，未执行评估写 `evaluation_status=not_run`。

## 评估与验证口径

按 Appendix F：Train/Val/Test 中每条 clip 从第0帧确定性执行一次；friction=1，
无 reset/sensor/action/COM/bias 随机化，无10秒训练上限；只按原始 height/tilt 条件判断失败。
报告 full-motion normalized return、失败条数/原因及 root/body tracking errors，
保存逐序列 states/actions/reference。无物体/接触/抓握指标。

论文 §4 说 early termination 应降低分数，但第三方实现用已执行步数作分母；故明确区分：
主列 `normalized_return=Σr/(.1*reference_frames)`（未执行余帧零回报），
辅助列 `normalized_return_executed=Σr/(.1*executed_steps)` 用于对照公开实现。
不把这项有解释空间的分母选择包装成论文作者确认过的逐位协议。

验证以单元、解析公式、公开实现 parity、MuJoCo/Warp physics 和 BPTT 梯度回归为主，
这些不是预先训练一小轮、调参后再报“正式训练”。正式500次与最终评估在本次修改交付时
**尚未启动**；测试通过只能证明实现接口/数学性质，不能证明策略最终跟踪效果。
