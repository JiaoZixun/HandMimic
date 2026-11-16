# MANO / 多形态灵巧手功能接触分区小实验

> 此页保留未区分掌背的 v1 历史结果。它的 18 通道会混合指腹、指背与手背，
> 不适合作为抓握接触奖励。当前配置和结果已升级为
> [模型表面统一分区 v2](FUNCTIONAL_SURFACE_V2_20261116.md)，旧指标不代表新版结果。

已在当前 `002_master_chef_can` 的 26 条 DexYCB 参考序列上完成 DexRetargeting：
1,719 个连续有效 GT 帧、七种机器人手、182 条重定向轨迹。固定选取三条训练集序列，
生成 MANO + 七种手的统一分区图、高斯接触图、物体正反面编号图、视频和交互 HTML。
本实验验证几何对应关系，没有进行策略/WM 训练或动力学抓握验证。

主要结论：可以统一**功能区定义与软标签通道**，但单纯的位置重定向尚不能保证接触区域对齐。
四指手缺失小指，不能满足与 MANO 所有区域逐一对应的要求；相关区域明确保留为空。

## 范围与形态

- 保持现有 manifest 的 20 train / 2 val / 4 test，分别为 1,309 / 145 / 265 帧。
- 预定主形态：Inspire、Shadow、Ability、Schunk SVH、LEAP。
- 预定保留形态：Aero Hand Open、Allegro。本次只做分析，没有用它们拟合任何模型。
- 右手、物体原尺寸；没有缩放手物场景以提高重定向指标。
- 在现有手关节/物体有效参考段内，进一步截取 MANO 也有效的最长连续区间；
  保留原始 30 Hz 帧号，不跨缺失标签插值。MANO 解码关节逐序列与测量标签核对。
- 世界坐标复用现有桌面标定，只做一次 XY 中心化；可视化的共同相机可随序列调整取景，
  不改变保存的世界坐标。

## 18 个共同功能区

同一编号在 MANO 和机器人上表示同一预定义接触角色。指端、指中、指根分别表示
精细接触、包络接触、根部支撑；这里是几何功能代理，不是由接触力测量得到的功能分类。

| 区域 | 指端 / 精细接触 | 指中 / 包络接触 | 指根 / 支撑 |
|---|---:|---:|---:|
| 拇指 | 1 | 2 | 3 |
| 食指 | 4 | 5 | 6 |
| 中指 | 7 | 8 | 9 |
| 无名指 | 10 | 11 | 12 |
| 小指 | 13 | 14 | 15 |
| 掌部 | 16：桡侧支撑 | 17：中央支撑 | 18：尺侧支撑 |

每指以根到指尖的骨架归一化弧长 `u∈[0,1]` 定义三个高斯软归属，中心为
`[5/6, 1/2, 1/6]`，宽度 0.14，逐点归一化。MANO 再乘以对应手指的蒙皮权重；
掌部蒙皮质量分给三个由腕部和 MCP 几何锚定的支撑区，中央锚点使用掌宽中点，
保证左右对称且不随中间手指数量跳变。机器人按真实手指连杆拓扑
映射到相同坐标，掌部使用同样的锚定规则。标签固定在中性表面上，随 MANO 蒙皮或
机器人连杆运动，避免逐帧重新划区造成语义跳变。MANO 的中性参考是该受试者形状下的
零 PCA 系数姿态（包含官方 hand mean），并非完全伸直姿态。

LEAP、Allegro 的 13–15 通道恒为零，`support_mask` 标为 false；不把无名指重命名为小指。
掌部尺侧支撑区仍存在，但不会被当作缺失的小指区。

## 重定向与高斯接触

使用外部 DexRetargeting 0.5.0 的 position 模式、自由基座和原有独立关节/mimic 定义；
指尖目标重复两次，另加每指中段与根部位置目标，逐帧 warm start，不做时间低通滤波。
求解器本身允许约 0.001 rad 的边界余量，因此先将 mimic 限位反推到独立关节，
再显式投影独立坐标并重新展开 mimic；所有指标都在此最终姿态上计算。
求解后记录的限位违反量、mimic 方程误差均为 0；从 float32 存盘关节值独立复核时，
最大限位误差为 `2.77e-8 rad`，mimic 残差为 `5.96e-8 rad`，均在 `1e-6` 容差内。
最大投影改变量为 0.001449 rad。
这个处理只约束关节范围，不解决自碰撞、手物穿透或接触力。

Aero 本地资产只有 MJCF，实验将其编译后的刚体树、关节轴、限位和网格变换导出为
运动学 URDF 后交给 DexRetargeting。与原生 MuJoCo 的 22 个连杆在中性及五组随机姿态
逐一比较，最大位姿矩阵元素误差为 `5.70e-12`。该转换没有复现肌腱、弹簧和驱动约束，
不能据此声称 Aero 的动态动作可执行。

令手表面点的功能软归属为 `w_r(x)`，接触强度为：

```text
g(d) = exp(-d² / (2 σ²)), σ = 8 mm；d > 24 mm 时置零
hand_contact_r(x) = w_r(x) * g(distance(x, object_surface))
object_contact_r(p) = max_{x in 32 nearest hand samples} w_r(x) * g(||p-x||)
```

每种手全分辨率表面按面积固定采样 8,192 点；物体固定采样 2,048 点，
所有序列、形态共用物体局部坐标中的这批点。物体距离用 65,536 个密集表面采样点加原网格
顶点构建 1 mm unsigned distance grid。独立表面探针的最近采样距离均值/P95 为
0.456 / 0.890 mm；距离网格相对密集点 KD 查询的绝对误差均值/P95/最大为
0.274 / 0.503 / 0.710 mm。后者是接触邻域随机探针上的测量，并非全空间误差上界。
显示网格作 2 mm 聚类简化，接触采样使用完整网格。
机器人表面取自 visual meshes，包含的几何细节不能替代仿真 collision 模型的接触验证。

保存两组独立的物体软标签：MANO 给出的“应该由哪个功能区接触”和机器人重定向后的
“实际上哪个功能区靠近”。两组标签没有相互覆盖。18 个通道允许共同激活；
`1-max_r(contact_r)` 可作为无接触置信度，条件分区概率可用 `contact/sum(contact)`
得到，但不能用条件归一化消除无接触状态。

这些量是**无符号几何接近程度**。GT 自身可能穿透物体，深穿透也不等价于合法接触；
这里没有估计接触力、摩擦锥、力闭合或抗扰动稳定性。

## GT 对照结果

物体表面上按同编号软标签逐点求 `sum(min(GT, actual))/sum(max(GT, actual))`，
跨帧、跨序列累计后报告 micro IoU。下表的 IoU 仅包括该手支持的区域；
七种形态使用同一设置，没有在 val/test 上选阈值或调参。

| 手 | train IoU | val IoU | test IoU | test 指尖误差 / mm | test 缺失 GT 标签质量 |
|---|---:|---:|---:|---:|---:|
| Inspire | 0.467 | 0.489 | 0.474 | 10.18 | 0 |
| Shadow | 0.499 | 0.500 | 0.503 | 7.94 | 0 |
| Ability | 0.499 | 0.489 | 0.528 | 10.45 | 0 |
| SVH | 0.539 | 0.575 | 0.553 | 8.48 | 0 |
| LEAP | 0.445 | 0.390 | 0.445 | 8.66 | 15.26% |
| Allegro | 0.350 | 0.313 | 0.356 | 7.61 | 15.26% |
| Aero | 0.433 | 0.468 | 0.487 | 11.05 | 0 |

缺失质量是 `sum(GT[..., unsupported])/sum(GT)`，不是物体表面硬面积比例。
逐区 IoU、包含缺失区的整体验证值和 18×18 软共激活矩阵都在 `report.json` 中。
四指手的 supported IoU 不能直接当作完整五指对应的性能。

测试集 MANO 标签质量的 48.4% / 25.7% / 15.7% / 10.2% 分别来自指端、指中、指根、掌部。
SVH 的指端 IoU 为 0.659，掌部为 0.239；Allegro 为 0.528 和 0.001。
Allegro 虽有较小指尖误差，指中/指根 IoU 仅 0.108 / 0.037。
因此下一步应在共同物体坐标中加入功能区接触匹配、碰撞/穿透约束及形态支持掩码，
再用仿真筛选可行接触；目前的结果不支持直接把位置重定向当作物理可行的抓握 GT。
仅一个物体、26 条短有效段也不足以证明跨物体的功能等价性。

## 可视化与文件格式

输出根目录：`artifacts/functional_contact_002_20261116/`（忽略入 Git）。

- [可视化总览与全部下载链接](../artifacts/functional_contact_002_20261116/index.html)
- [统一分区图谱](../artifacts/functional_contact_002_20261116/functional_partition_atlas.png)
- [序列一交互页面](../artifacts/functional_contact_002_20261116/20200709_141754.html)：subject-01，原始帧 9–71；最大/末次接近帧 59 / 71。
- [序列二交互页面](../artifacts/functional_contact_002_20261116/20200903_103554.html)：subject-04，原始帧 13–73；最大/末次接近帧 73 / 73。
- [序列三交互页面](../artifacts/functional_contact_002_20261116/20200928_143249.html)：subject-07，原始帧 7–73；最大/末次接近帧 54 / 73。

三条序列在查看结果前固定选定，来自原有 train 集。每条均有：
`*_partitions.png`、`*_contact.png`、`*_last_contact.png`、`*_object_regions.png`、
`*_contact.mp4` 和独立 HTML。HTML 支持旋转、缩放、逐帧、播放、单区查看、
MANO 物体目标/机器人实际接触切换，以及关闭手表面检查物体。
原始数据 30 Hz；视频每三帧采样并以 10 fps 播放；HTML 额外保留最大和末次接近帧，
按源帧时间间隔播放。HTML 颜色为 uint8 预览，训练软标签为 float16。

“末次接近”定义为当前保留有效段内，物体点 `mean(max_r(object_contact_r))>0.02`
的最后一帧。本实验三条序列都延续到有效段末尾仍接触；不能把它解释成真实释放瞬间。

| 文件 | 主要字段 |
|---|---|
| `surfaces/<hand>.npz` | 连杆局部显示网格、`partition[V,18]`、表面采样点/软归属/连杆、`support_mask[18]`、关节/连杆名 |
| `surfaces/object.npz` | 共同物体局部采样点 `points[2048,3]`，显示网格和最近采样点索引 |
| `sequences/<id>/mano.npz` | GT 世界坐标网格、关节、物体位姿、源帧号、该受试者软分区和采样重建信息 |
| `sequences/<id>/<hand>.npz` | `qpos`、世界坐标连杆 `poses`、源帧号、支持掩码、误差 |
| 上述两类轨迹文件共同字段 | `object_field[T,2048,18]`、`vertex_contact[T,V]`、`sample_contact[T,8192]` |
| `report.json` | 分区编号/颜色、GT 对照指标、split、FK 与距离精度检查、源代码/资产 SHA256、运行时长 |
| `validation.json` | 全量数据、三条视频解码和三个浏览器页面的验收结果 |

通道 `r-1` 即编号 `r`。机器人对应的 MANO 物体监督直接取同目录 `mano.npz` 的
`object_field`，实际接触取该手文件；两者均使用同一 `object.npz` 点序。
手上的 18 通道接触标签由 `vertex_contact[...,None] * partition[None,...]` 得到。
图中的区域边界和编号用于展示，数值文件保留全部软标签。

## 复现与验收

```bash
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data1/jiaozx/DexEffect/.venv/bin/python scripts/analyze_functional_contacts.py
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 \
  /data1/jiaozx/DexEffect/.venv/bin/python scripts/analyze_functional_contacts.py --render-only
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 \
  /data1/jiaozx/DexEffect/.venv/bin/python scripts/check_functional_contact_artifacts.py --browser
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src \
  /data1/jiaozx/DexEffect/.venv/bin/python -m pytest -q tests/test_functional_contact.py
```

使用既有环境，没有安装模型或新建环境；数值分析和离线渲染使用 CPU，浏览器使用软件 WebGL。
外部依赖包括 DexRetargeting、Numba、imageio/ffmpeg；可选浏览器验收另用 Chrome 和 websockets。
配置保存于 `configs/functional_contact_002.yaml`，网格/数据/MANO 参数仍留在外部原位置。
资产许可来源见 `third_party/README.md`。

已执行六项功能标签单元测试、Ruff 检查、全量数值/源帧/缺失通道/限位/mimic 检查，
逐帧解码三条视频，并在 Chrome 中检查三个 HTML 的 WebGL、编号、播放、区域选择、
目标切换和相机取景；同时人工查看分区图谱、接触图、物体编号图及浏览器截图。
这些是数据与展示验收，没有开展新的正式训练或物理成功率评估。
