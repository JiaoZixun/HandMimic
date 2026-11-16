# MANO 与多形态灵巧手的统一模型表面分区 v2

原来的 18 区只表达手指/掌部位置，把同一位置的掌侧与背侧放进同一通道。
这会把手背接近物体误当作指腹或掌面接近。新版在模型表面固定
`部位 × 表面侧别` 身份，MANO、Inspire、Shadow、Ability、SVH、LEAP、Allegro、
Aero 使用相同的 54 通道语义。侧别与当前物体位置、视角、重定向误差无关。

## 统一定义

| 部位编号 | 含义 | 每个部位的三个表面身份 |
|---|---|---|
| 1–3 | 拇指指端、指中、指根 | P 掌侧/指腹；L 侧面；D 背侧/指背 |
| 4–6 | 食指指端、指中、指根 | 同上 |
| 7–9 | 中指指端、指中、指根 | 同上 |
| 10–12 | 无名指指端、指中、指根 | 同上 |
| 13–15 | 小指指端、指中、指根 | 同上；LEAP、Allegro 缺失 |
| 16–18 | 桡侧、中央、尺侧掌部 | P 掌面；L 边缘；D 手背 |

例如 `4P` 与 `4D` 都属于食指指端，但分别表示指腹与指背。
54 维数组的下标为 `3*(region_id-1)+side_index`，侧别顺序固定为
`[palmar, lateral, dorsal]`；`report.json.surface_taxonomy` 给出完整映射。
五指手支持 54 个通道；四指手支持 45 个，其余 9 个小指通道恒为零。

部位沿用 v1 的骨架归一化弧长与软分区。掌侧方向由右手腕部、食指至小指的
MCP 几何构造，指部将该方向投影到最近骨段的法平面，避免弯曲手指沿用
同一个世界轴。修正网格朝向后，以表面外法线与掌侧方向的点积 `c` 定义：

```text
P = clip(( c - 0.25) / 0.5, 0, 1)
D = clip((-c - 0.25) / 0.5, 0, 1)
L = 1 - P - D
surface_partition[r,s] = partition[r] * side_weights[s]
```

每点的侧别权重和、54 通道权重和均为 1。`P` 与 `D` 没有重叠；背向掌面的
法线没有掌侧权重。L 保留过渡带；侧面接触可以独立分析，但本次保守的
抓握候选只采用 P。该设置不表示所有任务都禁止侧面接触。

MANO 在每个受试者形状的中性网格上标定顶点与面积采样点，随其固定拓扑运动；
机器人在 URDF visual 网格上标定，保存连杆局部坐标与所属 link，随 FK 运动。
Aero 由本地 MJCF 导出并验证运动学 URDF。腕部安装件、前臂不纳入分区。
目前仅标定这些右手；新形态需要提供真实连杆拓扑并重新核验表面方向。
这里的 visual 表面分区还没有迁移到仿真 collision 几何。

## 接触证据与训练接口

接触仍使用宽度 8 mm、24 mm 截断的几何高斯核，并增加外法线朝向门控：
物体点必须位于该手表面的外向半空间，才能贡献物体接触证据。
这防止薄手指的另一侧在高斯邻域内被误匹配为指腹接触。
小于 1 mm 的距离网格最近点误差带只用于手表面接近图，不放宽物体点场的朝向门控。

| 字段 | 含义 |
|---|---|
| `schema_version` | 必须为 `functional_surface_v2` |
| `partition[V,18]` | 原部位软权重；单独使用仍然不能区分掌背 |
| `side_weights[V,3]` | 固定表面侧别 |
| `surface_partition[V,54]` | 完整表面身份 |
| `sample_side_weights[N,3]`、`sample_surface_partition[N,54]` | 全分辨率面积采样点的身份 |
| `object_surface_field[T,2048,54]` | 物体点上的全部表面接触证据，P/L/D 独立保存 |
| `object_field[T,2048,18]` | 只抽取 P 的抓握候选；不能混入 D |
| `vertex_contact[T,V]` | 原始、含各侧别的朝向门控接近程度 |
| `vertex_grasp_contact[T,V]` | `vertex_contact * side_weights[:,P]` |

机器人静态网格字段位于 `surfaces/<hand>.npz`。MANO 的受试者专属分区位于
各序列 `mano.npz`；`surfaces/mano.npz` 只用于第一条序列形状的图谱预览。
MANO 采样点沿三角面重心坐标重建，不另存一份逐帧采样点轨迹。

MANO 的目标和机器人实际接触仍独立计算，使用相同的物体采样点与通道顺序。
需要完整表面对应时比较 54 通道；只监督抓握候选时比较 18 个 P 通道。
不能把 `partition` 与未经侧别筛选的 `vertex_contact` 相乘后当作抓握奖励。
背侧证据可用于构建错误接触惩罚；本次没有修改或训练策略。

## 本次结果与验收

已重新计算 `002_master_chef_can` 的 26 条参考序列、1,719 个连续有效 GT 帧，
包含 182 条机器人重定向轨迹。训练/验证/测试分别为 20/2/4 条序列、
1,309/145/265 帧。下表比较同一物体采样点、同一表面身份上的 MANO 目标与
机器人实际几何证据；软 IoU 按所有测试帧和物体点累积交并集，排除机器人缺失部位。

| 模型 | 有效表面通道 | 全部 P/L/D 软 IoU | 掌侧 P 软 IoU | 指尖误差 / mm |
|---|---:|---:|---:|---:|
| MANO | 54 | 目标 | 目标 | — |
| Inspire | 54 | 0.276 | 0.156 | 10.18 |
| Shadow | 54 | 0.334 | 0.241 | 7.94 |
| Ability | 54 | 0.302 | 0.226 | 10.45 |
| SVH | 54 | 0.346 | 0.226 | 8.48 |
| LEAP | 45 | 0.286 | 0.201 | 8.66 |
| Allegro | 45 | 0.231 | 0.188 | 7.61 |
| Aero | 54 | 0.316 | 0.202 | 11.05 |

LEAP 与 Allegro 在统一 54 维数组中保留 9 个空的小指通道；测试集对应的
MANO 掌侧目标质量占 20.15%，单独报告为不支持部分。Allegro、Aero 仍属于
保留形态的分析结果，本次没有用这些数据训练或选择策略。

全量 MANO 几何证据的 P/L/D 质量占比分别为 17.61%/38.17%/44.22%。
这说明不能把各侧别混合后直接解释为有效抓握接触；这些数值是 8 mm 高斯核下
软证据的质量比例，不是实际接触面积、接触次数或背侧碰撞率。
新版掌侧指标也不能与未区分掌背、未加入朝向门控的 v1 指标直接比较。

验收结果：

- 全量数据的表面权重非负且归一；P/D 权重互斥；每条 MANO 序列的受试者专属分区通过检查。
- 208 份逐帧手数据（26 × 8）均保留完整 54 通道，掌侧 `object_field` 与其中 P 通道逐元素相同；背侧顶点的抓握候选权重为零。
- 10 项单元检查通过，包含刚体旋转不变性、弯曲骨段的局部掌侧方向、薄手指背侧不能穿透匹配到指腹。
- 182 条机器人轨迹的实测最大关节越界为 2.77e-8 rad，最大 mimic 残差为 5.96e-8 rad；Aero 六组姿态的 FK 最大矩阵元素误差为 5.70e-12。
- 三个视频的 21/21/23 帧全部解码通过；三个交互页在 Chrome 中通过播放、旋转、逐区、P/L/D/全部表面及目标/实际证据切换。
- 已逐一检查八种模型的掌面/背面图谱及接触预览。1 mm 距离格点近似误差的均值/p95/最大值为 0.274/0.503/0.710 mm。

完整数值位于输出目录的 `report.json` 和 `validation.json`。
本次仍是几何软标签，没有测量接触力或验证物理成功率；表面分区与策略奖励的接入是后续独立工作。

## 查看与复现

输出位于 `artifacts/functional_contact_002_palmar_v2_20261116/`，不提交数据或网格。

- [统一表面分区图谱：掌面与背面](../artifacts/functional_contact_002_palmar_v2_20261116/functional_partition_atlas.png)
- [结果总览](../artifacts/functional_contact_002_palmar_v2_20261116/index.html)
- [序列一：可切换 P/L/D/全部表面](../artifacts/functional_contact_002_palmar_v2_20261116/20200709_141754.html)

图谱中掌侧使用原部位颜色，侧面混入琥珀色，背侧混入深灰色，并以 P/L/D 标注。
交互页支持侧别、部位、目标/实际接触、播放与旋转；默认显示掌侧接触证据。

```bash
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /data1/jiaozx/DexEffect/.venv/bin/python scripts/analyze_functional_contacts.py
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 \
  /data1/jiaozx/DexEffect/.venv/bin/python scripts/check_functional_contact_artifacts.py --browser
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src \
  /data1/jiaozx/DexEffect/.venv/bin/python -m pytest -q tests/test_functional_contact.py
```

代码与配置使用 Git；数据报告记录生成时的 Git 基线及代码/配置/资产 SHA256。
外部资产与许可证沿用 [third_party/README.md](../third_party/README.md)。
