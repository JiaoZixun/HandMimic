# HandMimic

将 DexYCB 人手 HOI 迁移到 Inspire 右手的可运行研究原型。使用一个联合手—物世界模型，按 SuperMimic 的在线物理采样、多步模型拟合、可微想象策略更新闭环训练。

代码、配置和文档统一通过 Git 管理，主分支为 `main`，远端为 `https://github.com/JiaoZixun/HandMimic.git`。数据集、运行环境、参考仓库 checkout、checkpoint、日志和视频保留在本地，按 `.gitignore` 排除；后续改动按独立工作单元提交。

**当前状态：数据处理、CPU/Warp 物理环境、WM/BPTT 训练与物理评估已接通。短训练验证不代表已经学会稳定抓取。所有 GPU 实验使用物理 GPU 1（配置写 `cuda:1`；启动器通过 `CUDA_VISIBLE_DEVICES=1` 隔离，进程内显示逻辑 `cuda:0`）。**

## 运行

直接复用 DexEffect 环境；以下命令不会安装或下载 Torch。

```bash
cd /data1/jiaozx/HandMimic
./scripts/hm doctor

# 官方 s0 划分；当前只取右手和 YCB object 1
./scripts/hm prepare --config configs/inspire.yaml --split train --limit 4
./scripts/hm prepare --config configs/inspire.yaml --split val --limit 1
./scripts/hm prepare --config configs/inspire.yaml --split test --limit 1

# 32 环境、30 轮试训练，验证、模型与日志保存在 runs/pilot_ycb1
./scripts/hm train --config configs/pilot.yaml

# 正式训练：GPU 1、2048 环境、3 小时，然后自动评估和三窗口视频
/data1/jiaozx/DexEffect/.venv/bin/python scripts/train_then_evaluate.py \
  --config configs/formal.yaml --minutes 180 \
  --run-dir runs/NEW_FORMAL_RUN

# 使用 checkpoint 中的网络尺寸、时序与数据设置；默认 cuda:1
./scripts/hm evaluate --checkpoint runs/pilot_ycb1/latest.pt \
  --split test --output artifacts/pilot_test

# 同一配置续训；iterations 是总目标轮数
./scripts/hm train --config configs/pilot.yaml --iterations 100 \
  --resume runs/pilot_ycb1/latest.pt
```

默认解释器是 `/data1/jiaozx/DexEffect/.venv/bin/python`。可用 `HANDMIMIC_PYTHON` 覆盖。训练使用其已安装的 MJLab/MuJoCo-Warp；不依赖导入 DexEffect 的任务代码。物体凸分解资产复用 `/data1/jiaozx/DexEffect/assets/objects`，未找到时才调用 CoACD。DexYCB、MANO 和物体数据不纳入版本管理。

`./scripts/bootstrap.sh` 检查现有运行时并拉取固定版本的参考仓库，不安装 Python 包。当前运行组合是 Torch `2.7.1+cu126`、MuJoCo / MuJoCo-Warp `3.11.0`、Warp `1.14.0`、DexEffect 的 MJLab `0fb8a68`。

## 方法对应

```mermaid
flowchart LR
    A[DexYCB 主相机 HOI] --> B[桌面坐标标定 + dex-retargeting]
    B --> C[不可行的手部软目标 + 物体轨迹 + 接触锚点]
    C --> P[参考动作 + 策略残差]
    P --> S[MuJoCo / Warp 有限力控制]
    S --> R[仅真实仿真转移的 replay]
    R --> W[一个联合手物 WM]
    W --> I[可微想象 + 同一解析奖励 + critic]
    I --> P
```

- **数据不物理可行是问题的输入条件。** 保留重定向穿透，输出比例和深度；不把示范差分作为 WM 监督。不从抓取后状态初始化，不给物体外力、不吸附、不将其设为 mocap。
- **单个 WM 预测手和物体。** 一个动力学网络输出 48 维增量，预测腕、12 个实际关节与物体的位姿和速度；执行器记忆按解析控制器精确更新。接触/失败是同一个 WM 的辅助头，不是第二个物体动力学模型。
- **关键目标是手—物关系。** 手部绝对跟随是有界软奖励，另加入物体坐标中的指尖关系、表面接触锚点、拇指与其他手指的真实接触，以及物体轨迹的位置和旋转。
- **先手部模仿，再增加操作权重。** 在线仿真先采集跟随与扰动数据；WM 通过独立 replay 段验证后才允许策略反传。推送、抓握、操作阶段使用不同权重。
- **受验证约束的想象长度。** 按物体误差和整体误差，从配置的 horizon 降到较短窗口；critic 补充末端价值。策略更新时冻结 WM/critic 参数，保留它们相对于状态/动作的梯度。

详细状态、奖励、与参考实现的对应关系见 [docs/design.md](docs/design.md)。

## 数据和检查

`prepare` 直接读取官方 `joint_3d`、`pose.npz` 和主相机深度，通过 AprilTag 标定与背景平面拟合得到桌面 Z-up 坐标。不需要重建 MANO；`data/mano.py` 只作为可选解码工具。无效标注只保留最长连续有效区间，不跨缺失帧插值。左手暂不使用，避免错误镜像非对称物体。

默认数据保存在 `artifacts/dexycb/{train,val,test}`，同一源序列的帧不会跨集合。单条序列可用 `--sequence SUBJECT/SEQUENCE` 指定；请使用它的官方划分。YCB ID 是 DexYCB 的 1–21 类别索引。`configs/inspire.yaml` 的 `object_id: null` 会让一套 WM/actor 在已准备的多个物体 bucket 间共享参数；当前实测覆盖 object 1。

```bash
./scripts/hm smoke --config configs/inspire.yaml --num-envs 4 --steps 20
./scripts/test -q
ruff check src tests
```

测试覆盖 Torch FK 与 MuJoCo、执行器记忆、真实物理窗口的 WM 拟合、动作梯度、reset 边界、抓握接触门控，以及 GPU 1 的 native/Warp 状态和控制一致性。

每轮 JSON 与 TensorBoard 写到 `run_dir`。`wm_validation_object`、`imagination_horizon`、`actor_grad` 用于确认策略更新是否可信。`latest.pt` 保存网络、优化器、困难采样器、随机数状态和配置；续训重采 replay，环境状态不会精确复现。数据清单变化会拒绝续训。

评估从每条轨迹首帧经无穿透初始化运行完整物理轨迹；记录失败、位置/旋转误差和双侧接触比例。归一化回报的分母包含失败后的未执行尾部。`success` 是当前原型的位置/旋转阈值指标，不等同于真实抓取成功认证。评估输出轨迹 NPZ，可供后续可视化。

当前限制包括固定参考时钟、无域随机化、力学参数为仿真设定、无真机部署、无物体旋转对称性等价评估。单个物体的短训练只验证工程闭环；稳定操作需要更长训练和独立评估。

## 参考代码

已拉取并检查两个用户指定仓库的 SuperMimic 实现；同时参考 DexTrack、Dex-Supermimic 和 DexMimicGen 的公开接口/目标设计。固定版本、采用和未采用的部分见 [third_party/README.md](third_party/README.md)。本仓库不导入这些仓库的人形状态或训练器。


## 2048 环境正式实验（2026-11-05）

当前正式目录为 `runs/formal_inspire_2048_3h_20261105`。在共享 DexEffect Python 环境中运行，`CUDA_VISIBLE_DEVICES=1` 隔离物理 GPU 1。未另跑冒烟测试，启动前通过 Ruff 静态检查与 Python 语法编译。本次从新网络开始，原计划训练 3 小时；按用户要求在约 134 分钟停止。评估使用最近完整落盘的第 1549 轮 checkpoint，停止前日志最后记录到第 1563 轮。

`configs/formal.yaml` 使用 2048 个物理环境；联合 WM 是 3 层 1024 隐藏单元，8 步拟合；10 个 WM 批次 × 2048 窗口、2048 个策略起点、最长 32 步想象，独立验证门控可缩短 horizon。该手部配置参考 SuperMimic 的 WM/BPTT 设置，但网络尺寸、采样频率、reset 采样和控制器是 HOI 适配，不能称作原论文所有超参数的逐项复现。

正式运行采用 GPU `[time, environment]` 环形 replay，记录真实仿真前后状态、动作、接触、episode ID 和绝对时间戳；窗口同时检查 episode 与覆盖边界。每十个环境留一个作为独立 WM 验证源，训练从不采样这些环境的轨迹。物理可行的预接触 reset 在首次使用时验证并缓存，再批量应用，避免对 2048 个环境逐个查询碰撞。当前 GPU replay 仅支持单物体 bucket。

数据范围仍是 Inspire 右手 + YCB object 1，官方 s0 划分中当前可用 **20 条 train、4 条 test**。train 评估上限为 100 条唯一序列；不足时使用全部可用数据，绝不重复凑数。test 使用全部可用序列。训练、评估与可视化直接使用仓库当前代码；`runs` 只保存配置、Git 版本、文件校验值和实验产物，不复制源代码。

训练结束自动生成：

- `eval_train/report.json`、`eval_test/report.json` 和完整物理轨迹 NPZ；
- `train_triptych.mp4`、`test_triptych.mp4`：固定取各集合第一条，不按成功与否挑选；
- 视频三窗依次为 **MANO 人手 HOI 运动学 / Inspire URDF 重定向运动学 / WM 训练策略在物理引擎中的实际交互**，共用时钟与相机。第三窗保留重力、碰撞与失败尾部；不是将 WM 数值输出当作已经满足物理规律的轨迹；
- `physics_train.json`、`physics_test.json`：在新鲜仿真转移上比较训练后 WM、未训练初始 WM、物体静止和匀速基线，区分接触/非接触，报告 1/4/8/32 步位置、旋转与速度误差及接触精确率/召回率；
- `EVALUATION.md`：最终指标汇总。

`pipeline_status.json` 表示整个流程状态，`progress.json` 是每轮训练心跳，`training.log`/`metrics.jsonl`/`tb` 为日志。检查 `physics_contact_*` 比仅看 WM loss 更有意义。接触位置误差优于两个简单基线只是必要证据之一，不能代替实际抓握成功率或跨物体泛化测试。网络和优化器每 25 轮或 10 分钟保存一次，预算按训练循环墙钟计时，最后一个完整迭代可能稍微超过预算。

MANO 视频逐帧更新前会显式绑定其 Renderer 的 OpenGL 上下文，避免三窗口切换后更新到错误窗口而显示静止初始网格。导出时另生成 `*_timeline.png`，展示多个时间点以检查运动同步。
