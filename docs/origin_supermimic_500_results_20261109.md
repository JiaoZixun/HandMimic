# Original SuperMimic：500步正式训练与评估结果

本轮训练与评估均已完成，但尚未学会稳定跟踪：最终模型26条序列全部触发原版root tilt终止。初始化模型也26/26失败，最终全序列归一化回报比初始化更低。

## 运行与可复现性

- 分支 `origin-supermimic`，训练代码 `6d144e0588747edbb97a6aa16dd51f56dca32db9`，启动时Git tree clean。
- 物理GPU 1；500个vector control steps（含40步fill），184次WM/Actor update，2,048,000个environment transitions；耗时869.29秒（14分29秒）。
- WM optimizer steps 1840、Actor steps 184、critic steps 3680；固定配置完成，中途没有调奖励、改参数或续训。
- 每条序列首帧确定性评估一次，无action/sensor/reset/COM/bias噪声；friction=1，无10秒上限。Train/Val/Test为20/2/4条，仅Train参与学习。
- 初始化对照另用initial.pt执行同样的全部26条评估，未挑选阶段checkpoint替换final.pt。
- 物体只筛选序列；无物体、可供性、接触、抓握奖励/指标。此结果不是抓取任务成功率。

## 正式评估

主回报 `Σr/(0.1×完整参考帧数)`；早停后未执行的参考余帧按零回报计。辅助列保留公开复现的已执行步数分母。

| Split | 失败/总数 | 初始主回报 | 最终主回报 | 相对变化 | 最终辅助回报 | 平均执行步数 |
|---|---:|---:|---:|---:|---:|---:|
| train | 20/20 | 0.009191 | 0.006174 | -32.8% | 0.208831 | 3.10 |
| val | 2/2 | 0.008191 | 0.005452 | -33.4% | 0.216148 | 3.00 |
| test | 4/4 | 0.010401 | 0.009693 | -6.8% | 0.183307 | 5.25 |

全部26次失败的原因均为root tilt；最终Train在2–6步终止、Val均3步、Test为3–12步，物理执行时间0.04–0.24秒。辅助回报明显高于主回报，因为它没有将未执行余帧计入分母。

| Split | 平均root位置误差 (m) | 平均root姿态误差 (rad) | 平均body位置误差 (m) | 参考帧覆盖率 |
|---|---:|---:|---:|---:|
| train | 0.1364 | 0.7700 | 0.1821 | 2.87% |
| val | 0.1581 | 0.7849 | 0.1354 | 2.51% |
| test | 0.1541 | 0.9744 | 0.1923 | 4.81% |

误差先在每条轨迹的已执行步内平均，再对clip平均。失败之后没有继续模拟，故这些误差仅描述极短的实际执行片段，不能代表完整动作跟踪。

## 训练信号及其局限

- 第一次WM update loss为127.430229，最后一次为0.674116（含状态项及termination BCE）。这是变化中的训练replay上的loss，不是独立长时域泛化误差。
- 真实采样每步平均reward：前40步0.030289，后40步0.028491。reset分布随sampler变化，不能把这两个窗口当作相同起点的对照。
- 最后想象平均reward=0.039178、32步survival=0.957476、actor objective=4.078481，与真实评估的极早终止不一致；这些是想象模型预测，不是真实存活率。
- 证据支持“模型在训练replay上拟合改善，但本轮策略没有获得稳定的真实闭环跟踪”，不能据此声称复现成功或单凭500步判定原论文算法无效。
- 后续优先核查自由腕绝对PD/default pose与参考初始姿态的匹配、reset物理可执行性，以及短episode数据对想象终止/critic的校准。本轮没有为改善结果临时改变这些设置。

## Train/Test可视化

按source字典序各取第一条，不按回报或存活时长选。左栏为完整retarget参考，右栏为已保存的最终模型真实评估状态；同一固定相机与时间轴。源动作50Hz、视频10fps，播放速度0.2倍。终止后右栏定格并标红终止时刻，定格不计执行或存活时间。没有补做rollout。

- train: `20200709-subject-01/20200709_141754`，6步/0.12秒，root_tilt。
  - 视频：`/data1/jiaozx/HandMimic-origin-supermimic/runs/origin_supermimic_002_master_chef_can_500_gpu1/visualization/train_reference_vs_policy.mp4`
  - 四帧预览：`/data1/jiaozx/HandMimic-origin-supermimic/runs/origin_supermimic_002_master_chef_can_500_gpu1/visualization/train_storyboard.jpg`
- test: `20200820-subject-03/20200820_135508`，3步/0.06秒，root_tilt。
  - 视频：`/data1/jiaozx/HandMimic-origin-supermimic/runs/origin_supermimic_002_master_chef_can_500_gpu1/visualization/test_reference_vs_policy.mp4`
  - 四帧预览：`/data1/jiaozx/HandMimic-origin-supermimic/runs/origin_supermimic_002_master_chef_can_500_gpu1/visualization/test_storyboard.jpg`

复现可视化命令：

```bash
cd /data1/jiaozx/HandMimic-origin-supermimic
scripts/hm-supermimic visualize \
  --evaluation runs/origin_supermimic_002_master_chef_can_500_gpu1/evaluation \
  --output runs/origin_supermimic_002_master_chef_can_500_gpu1/visualization
```

## 本地产物

运行目录：`/data1/jiaozx/HandMimic-origin-supermimic/runs/origin_supermimic_002_master_chef_can_500_gpu1`。权重/日志/逐帧NPZ/视频保持在ignored runs中，不提交Git。

- `training_result.json`：完整训练状态及评估路径。
- `result_summary.json`：训练/评估/初始对照/可视化汇总与SHA256。
- `evaluation/report.json`、`evaluation/EVALUATION.md`：final.pt的正式结果；train/val/test各clip逐帧NPZ。
- `evaluation_initial/report.json`：initial.pt的完整对照。
- `visualization/visualization.json`：选取规则、真实终止时刻、轨迹与MP4 SHA256。
- final.pt SHA256：`86a6d3fec03a65bfe994f967577831872b141956a782162d62d49d0f4d95c744`。
