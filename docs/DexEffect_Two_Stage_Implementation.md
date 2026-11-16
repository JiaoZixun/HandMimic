# DexEffect 两阶段接触实验实施记录

2026-11-16。设计依据：[两阶段实验计划](DexEffect_Two_Stage_Contact_Experiment_Plan.md)。本次完成代码、配置、数据预处理和工程回归，**没有启动训练、适配器拟合或策略优化实验**，没有新的抓取或搬运成功率。

## 实现与计划对应

| 计划内容 | 当前实现 |
|---|---|
| MANO 与七手统一区域 | 复用 `functional_surface_v2` 的 18 部位 × P/L/D 固定表面身份；`two_stage/data.py` 保存 link 局部点、法向和 `supported_mask[54]`。LEAP、Allegro 的小指通道保持缺失掩码。 |
| 物体系区域—斑块关系 | 原始 30 Hz 时间戳、源帧映射、50 Hz 平移/Slerp 插值、持续掌侧接触区间、物体点 ID/法向/面积权重；每手保存替代关系、置信度、FK 同时可达帧及穿透筛选结果。 |
| 防止手背冒充指腹 | 离线 MANO 证据增加物体外侧半空间及手/物相向法向门控；在线碰撞点按 link 局部坐标及法向查同一表面图谱。P/L/D 独立记录，未知触点不能认证；只有掌侧的拇指与对侧功能接触可以认证交接、承载。 |
| 真实子步监督 | `region_contacts.py` 在 native/Warp 每个物理子步记录 54 通道载荷、目标斑块载荷、相对速度、自碰撞与未知载荷。共同接触要求必要功能在同一子步实际共存。 |
| A：固定物体、在线 WM/BPTT | `env.py` 使用 mocap weld 约束固定物体并保留碰撞、自碰撞；`train.py` 实现真实采样→WM 窗口拟合→冻结 WM 的短窗反传。远处使用 PD 响应先验，近物反馈根据实际目标载荷逐指停闭，并在相对速度过高时暂停闭合。 |
| A：奖励和交接快照 | `task.py` 实现有界距离势差、冲击/穿透/桌面/自碰撞代价及显式交接回报。连续 0.12 s 低速共同接触并有闭合余量后，保存真实物理与控制器快照、策略历史、目标及接触证据。 |
| B：真实释放 | 从 A 实际快照恢复位置、速度、PD 记忆、warmstart、约束和策略历史。支持直接释放及限力/限力矩弹簧辅助衰减；记录辅助力矩和功，不通过重写物体位姿实现辅助。 |
| B：真实 PPO 与可选想象 | 保留当次随机策略的原始动作及准确 tanh log-probability。反馈、探针、冻结 A 控制器的动作不进入 B 的 PPO surrogate。支持 `ppo` / `imagination` / `hybrid`。 |
| WM 训练及信任 | WM 输入实际命令、形态支持区和辅助状态；按接近、接触、承载、滑移、脱离均衡采样。训练集同快照动作干预用于监督；验证集比较 1/4/8 步静止/匀速基线及有实际差异的动作排序。无样本或等效动作不能开启信任；想象展开逐步重新检查状态分组。 |
| 零辅助评估 | B 从远端、物体自由且零辅助执行全流程。0.12 s/2 s 采用连续 6/100 控制步口径，同时要求掌侧共同载荷、向上手力、桌面卸载、净空和低滑移。按源序列报告未承载/掉落/承载未完成/完成四类互斥终局。 |
| 搬运路径 | 保留顺序路段及源时间，移动路段按真实 SE(3) 位移推进；跳到远处后原地等待不能继续收取后续路段进度。静止路段及终点保持分别计时。 |

入口为 `src/handmimic/two_stage/`，与历史实验配置分开。旧 WM 的附加条件维度默认为零；旧任务继续使用原入口。新 checkpoint 使用 `two_stage_contact_v1`，校验数据 manifest 哈希；A/B 策略尺寸、手型与控制频率必须一致。交接池也校验源序列切分、手型和 manifest 哈希，空池不能启动 B。

## 已执行的数据准备

生成目录：`artifacts/two_stage_contact_002_v1/`，由 Git 忽略。沿用 26 条原始源序列的 **20 train / 2 val / 4 test** 划分，七手关联轨迹不跨切分。未剔除不可达源序列来缩小指标分母。

下表是当前 `functional` 模式下，存在拇指与对侧同时接近、通过关节限制和采样点对物体凸包穿透筛选的**源序列数**：

| 手型 | 支持通道 | 候选覆盖 | 覆盖率 |
|---|---:|---:|---:|
| Inspire | 54 | 8/26 | 30.8% |
| Shadow | 54 | 11/26 | 42.3% |
| Ability | 54 | 2/26 | 7.7% |
| SVH | 54 | 3/26 | 11.5% |
| LEAP | 45 | 2/26 | 7.7% |
| Allegro | 45 | 4/26 | 15.4% |
| Aero | 54 | 7/26 | 26.9% |

这些是粗几何候选覆盖，**不是物理抓取成功率**。物体凸包检查可能较保守；精确自碰撞、桌面碰撞、驱动闭合余量和承载由在线物理验证。当前候选覆盖偏低，应结合缓存中的不可达标记和穿透值检查原因。没有执行不同 E0 表示的正式对比，也没有重新把这些数值解释成计划中的 P 软 IoU。

## 检查记录

- 完整 pytest：`142 passed, 1 skipped`。跳过项为需显式开启的历史超大规模 BPTT 内存回归。
- 新增 24 项两阶段回归，覆盖侧别/缺指/替代关系、消融点 ID 一致性、共同接触、防辅助误认证、PPO log-probability/GAE、回报排序、连续时长、路径推进、回放边界、native/Warp 固定与释放及快照恢复。
- 实际转移上的 WM loss 反传、A/B 四步策略→执行层→WM→任务奖励反传，以及实际 A 采样和 B 历史恢复集成检查均通过；这些测试没有执行优化器更新。排序回归使用构造的物理标签，不能替代正式 A/B 分支实验。
- `ruff check`、`compileall`、`git diff --check` 和 `two-stage check` 通过。渲染回归使用 `MUJOCO_GL=egl`，GPU 回归设置 `CUDA_VISIBLE_DEVICES=1`，复用 DexEffect 的 Python 环境。

MuJoCo Warp 对部分 cylinder/mesh 接触对给出仅生成一个接触点的已有 MULTICCD 提示；目前沿用场景碰撞代理。首次正式实验仍需检查真实触点分布与实际承载结果。

## 命令与输出

本次执行了数据准备与只读检查：

```bash
scripts/hm two-stage prepare --config configs/two_stage_contact_A.yaml
scripts/hm two-stage check --config configs/two_stage_contact_A.yaml
```

后续正式实验命令如下，**本次均未执行**：

```bash
# E1：Inspire A，256 环境、500 次迭代，近物低速反馈
scripts/hm two-stage train --config configs/two_stage_contact_A.yaml

# A 完成并产生非空真实 handovers.pt 后，执行同快照释放审计
scripts/hm two-stage audit-release --config configs/two_stage_contact_B.yaml \
  --output artifacts/two_stage_release_audit/report.json

# E3：B 的真实 PPO 基线
scripts/hm two-stage train --config configs/two_stage_contact_B.yaml

# 留出源序列 WM 动作干预验证
scripts/hm two-stage validate-wm --config configs/two_stage_contact_B.yaml \
  --checkpoint runs/two_stage_contact_B_002_seed1729/latest.pt \
  --output artifacts/two_stage_B_wm_validation.json

# 远端、自由物体、零辅助的测试集完整评估
scripts/hm two-stage evaluate --config configs/two_stage_contact_B.yaml \
  --checkpoint runs/two_stage_contact_B_002_seed1729/latest.pt \
  --split test --output artifacts/two_stage_B_test
```

正式训练会生成 `config.yaml`、`provenance.json`、`metrics.jsonl`、`latest.pt`、`handovers.pt`、`wm_validation.json` 和完成标记。provenance 保存 Git revision、源代码校验值和数据 manifest 哈希，直接执行仓库代码，不向 `runs` 复制代码。

E0 可通过独立配置/缓存的 `candidate_mode: functional / strict / shuffled / union` 比较；E1 全程想象对照设 `near_feedback: false`；E2 衰减释放设 `release_mode: decay`；E3 方法由 `stage_b_method` 选择。消融必须使用独立缓存和实验目录，防止表征与 checkpoint 混用。训练采样、动作干预、验证的真实转移分别计数，比较总物理预算时应相加；至少三个训练种子需要独立配置和目录。

## 当前边界

物理执行和专属适配器首轮只支持 **Inspire**；七手接触数据接口已接通，LEAP 及其余手的物理训练/适配器扩展仍属于 E4。轨迹优化诊断、A-PPO 对照、留一手训练和真机验证没有在本次实现或执行。当前没有已训练的 A 策略和真实交接池，因此 E1 交接率、E2 交接转化率及 E3 抓持/搬运成功率均待正式实验测量。
