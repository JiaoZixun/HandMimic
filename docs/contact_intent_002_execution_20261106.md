# 002 can 接触意图正式实验执行记录

本轮训练配置为 `configs/contact_intent_002_master_chef_can_5k.yaml`：2048 环境、每轮采集 8 步、5000 次更新、物理 GPU 1，不设墙钟提前终止。预期共 81,920,000 个真实环境转移。模型保持确定性 Actor、学习世界模型、短时想象 BPTT 与 Critic 尾项，不引入 PPO。

## 实现

- Cache/checkpoint/replay schema 升到 v3，旧 checkpoint 不续训。独立缓存保留 20 train、2 val、4 test，所有 clip 都是 object_id=1；来源 split 无重叠。此前计划的 1 条 val 是旧缓存覆盖不全，新数据准备得到 2 条。
- HOI 联系概率做时间平滑；每指锚点在 25 mm 邻域内取时间 medoid，避免跨侧平均。接触置信度不乘机器人重定向可达性，后者单独保留。完整网格连通且法线同向的局部 patch 保存 8 个表面点，并保存到 64 点描述子的映射权重。
- A/G/C 使用停止梯度的硬 mode；G 冻结物体参考时钟，连续 6 步真实承载才进入 C，失去承载立刻回 G 并暂停时钟。G 内目标 patch 固定。KAPPA 记录几何接近进度。
- G/C 策略输入屏蔽原始手腕及手指参考，G 也屏蔽腕部参考前馈。A 保持开手，G 六路绝对指目标初始化在非饱和区。
- G 奖励包含固定物体锚定下的 patch 势能差、法向接近与闭指增量，以及对侧载荷增量、桌面卸载、离桌和低滑移支撑。距离项实际使用 `Phi(next)-Phi(now)`，因此静止步精确为零；这与计划中的 `gamma*Phi(next)-Phi(now)` 有意不同。两档几何距离核为 35 mm/8 mm，分别提供接近和精细接触梯度；尚未实现按接触退火至 4 mm。
- 对侧物理认证及世界模型代理全部限定 thumb 对 finger 1–4；掌部只参与支撑合力。真实载荷为零时卸载、抬升和稳定抓持收益为零。软代理采用零基线 smoothstep；穿透、撞击、推滚、动作变化持续惩罚。
- 真实采集执行短闭指、错相闭合、拇指先闭及有对侧载荷后的抬腕探针，并保存动作来源。Replay 按接触/对侧/卸载/承载/滑移/探针/阶段边界分层，保留稀有对侧与滑移窗口，锁定最早的 64 个稀有窗口。
- 接触动力学 trust 同时依赖独立 clip 留出预测和真实配对动作响应。静止接触样本不能授予 contact/bearing trust；接触 trust 不足时想象跨度上限为 4 步。
- 训练起点从 30% 首帧、40% 近物逐渐调整至 70% 首帧、15% 近物。最终评估只统计首帧桌面起点，动态快照另列。

## 检查与产物

编译和 `git diff --check` 通过；完整 `scripts/test -q` 为 17 passed。最后两处奖励锚定/想象跨度调整后，相关 CPU 接口与奖励测试再跑为 5 passed。没有另做 smoke 训练。MuJoCo-Warp 的已有 MULTICCD 警告仍存在。

独立缓存 SDF 有 3040 个负格点，最小 -0.01894 m、最大 0.06229 m，标记有效；接触奖励使用表面 patch，不依赖 SDF 内插。数据审计位于缓存的 `intent_audit.json`。

正式流水线在 `runs/contact_intent_002_master_chef_can_5k_20261106`，启动时记录当前工作树 checksum 与 dirty Git revision；提交后补充 `committed_source_revision.json`，逐文件核对训练源码与提交一致，不中断正式训练。源码直接从仓库执行。

训练完成后流水线使用同一个 final checkpoint 对 train/val/test 做闭环评估、物理诊断与视频。视频失败单独记警告，不阻断后续 split 的数值评估。评估 JSON 增加首次接触、对侧、卸载、0.12 s 承载、2 s 抓持及六路动作饱和度和失败原因。

本记录描述实现、配置及已经执行的检查；5000 次训练和最终评估的完成状态以运行目录的 `training_result.json`、`pipeline_status.json` 及评估报告为准。
