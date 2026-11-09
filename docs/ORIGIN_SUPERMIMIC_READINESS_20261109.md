# Original SuperMimic 正式训练就绪记录（2026-11-09）

实现分支：`origin-supermimic`。实现提交：`c98734df1d8f032e60343cf585dc48d6ac5d8cc9`。
本记录提交仅追加验证文档，不改变经过检查的源代码。

为避免混入并发出现的两处 legacy 修改，工作位于独立 Git worktree：
`/data1/jiaozx/HandMimic-origin-supermimic`。
原工作区保留在 `main`，其 `envs/physics.py` 与 `test_physics_model.py` 的其他修改未纳入本分支。
本地准备数据通过 ignored `artifacts/` 下的链接复用；固定版本公开 checkout 仅为本地验证引用。

## 实际完成的检查

```bash
cd /data1/jiaozx/HandMimic-origin-supermimic
scripts/hm-supermimic audit --output artifacts/origin_supermimic_readiness_20261109.json
HANDMIMIC_FULL_BPTT_TEST=1 scripts/test -q --disable-warnings --maxfail=3
ruff check src/handmimic/origin_supermimic tests/test_origin_supermimic.py
ruff format --check src/handmimic/origin_supermimic tests/test_origin_supermimic.py
bash -n scripts/hm-supermimic
git diff --check
```

- 全库 **44 passed，5 warnings，52.02 s**。不是一次 smoke training。
- 新模块共16项检查，包括固定公开版本 reward parity、完整网络 widths、无界 action、
  零初始化常速动力学、10帧 history layout、sensor/calibration noise、八项奖励及原始 termination、
  FK link-origin 位姿/速度对 MuJoCo、native/Warp 控制一致性、RSI velocity、真实物理参数随机化、
  terminal row、跨 episode window 排除、executed/clean action 分离、GAE/terminal critic/survival 梯度、
  activation checkpoint 梯度等价、sampler、合成评估全覆盖以及 optimizer 调用次数。
  optimizer 调用次数检查使用 mock `step()`，不执行梯度更新。
- 正式维数 GPU 检查在**物理 GPU 1，A100 40 GB**运行，4096 个真实 physics worlds 与
  1000 steps/env replay 同时分配；2048×8 WM loss backward 与4096×32 Actor BPTT 均完成。
  **optimizer steps=0，formal_training_started=false**。
  PyTorch peak allocated 2.6066 GiB（不含 Warp 内存），当时设备仍空闲23.2532 GiB。
  这验证该尺寸在当前机器可用，不代表测得正式训练吞吐或策略性能。
- 所有形态适配、原版参数和来源边界见 [ORIGIN_SUPERMIMIC.md](ORIGIN_SUPERMIMIC.md)。

## 数据审计

| Split | 唯一 clips | 手部 reference frames | 1 s bins |
|---|---:|---:|---:|
| Train | 20 | 2162 | 58 |
| Val | 2 | 239 | 6 |
| Test | 4 | 437 | 11 |

仅对象1的原始 retarget 手部姿态，无 source 交叉，不读取修正 approach/contact/affordance 目标。
已检查 finite、单位四元数、50 Hz 时间、source/object 一致性；重新计算手部参考速度。
实际 formal config 为4096环境、500 vector steps（含40步填充），UTD=.4，预计184次update。

审计时 Git tree clean，implementation source-tree SHA256：
`f8f18aca21d860f48ff322bcb5658751d1c740bf37da25108b29b2efa6d3dff1`。
逐数据文件及源码 SHA256 保存在本地 audit JSON；正式训练会重新记录届时的 Git revision 和校验值。

## 当前状态与下一步

**实现及检查完成，可启动正式500次训练；本次尚未开训，也未进行实际训练后评估。**
`runs/origin_supermimic_002_master_chef_can_500_gpu1` 尚不存在；无正式 initial/final checkpoint。
本次合成评估协议测试不作为真实策略评估结果报告。

```bash
cd /data1/jiaozx/HandMimic-origin-supermimic
scripts/hm-supermimic train --config configs/origin_supermimic_can_500.yaml
```

待正式训练结束后，使用同分支的独立 `evaluate` 入口覆盖20/2/4全部序列；旧的
`train_then_evaluate.py` 不用于此实验。没有以奖励/梯度回归代替正式结果，也没有对500次
训练能否收敛作未经实验的保证。
