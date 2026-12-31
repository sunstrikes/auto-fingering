# V5 指法模型结构与样本优化实验计划

**以效果最优为唯一准则，融合 L1-L4 连续流形三维物理引擎、锚点夹逼边监督补全、谱面音乐语义、二阶切片手型格与隐把位门控的分阶段消融方案**

| 属性 | 说明 |
| :--- | :--- |
| **状态** | Approved / 待排期执行 |
| **负责模块** | 指法神经网络、离线三维物理图谱与结构化解码器 (`python/fingering_v2/`, `scripts/fingering/`, `server/`, `src/solver/`) |
| **策略基调** | **效果优先（不设模型槽位数、参数量或包体硬上限）**；全程兼容并只读复用工作树 `services/hand_physics/` 的 L1-L4 连续流形物理优化 |
| **排除范围** | 不回滚或篡改 `services/hand_physics/` 工作树物理改动；未经显式确认不覆盖 `models/local-service/` 生产权重 |
| **关联文档** | [3D 手部物理模型通用化重构方案](../hand-physics-general-optimization-plan.md)、[尺侧肌腱粘连自适应指法方案](../ulnar-coupling-beginner-fingering-plan.md)、[钢琴指法公开语料](training-data.md)、[模型结构实验记录](model-structure-experiments.md) |
| **目标读者** | 指法建模、生物力学仿真与求解器研发工程师 |

---

## 1. 核心结论与总体实验路线

本计划通过 **5 个递进实验波次（Wave 0 至 Wave 4）** 突破当前生产模型 `V4.5-UlnarCond3` 的精度与物理可演奏性天花板。实测诊断表明，当前模型的瓶颈已不在常规序列层堆叠，而集中在五处机制断层：离线物理图谱仍锚定旧版固定前垫点目标而未吃进 L1-L4 连续流形与肌腱协同矩阵、精雕乐谱域 `90%+` 持音/和弦/声部边监督失明、MusicXML 四大核心谱面语义在特征提取前被丢弃、一维音符拍平链截断多声部记忆、以及单峰分布对多解把位求均值导致内指（`finger 4`）坍缩。

由于部署侧明确采取**效果优先、不受体积与模型数量限制**策略，本计划解除此前单次推理仅限 3 至 4 个小模型的约束，允许最终生产形态采用**异构多骨干强集成（4 至 6 模型）串联 5-Fold OOF 二阶段物理状态精炼器（`DualHandPhysicsRefiner`）与多代 Born-Again 自蒸馏增强**，同时保留全精度 FP32 下数学等价的分块注意力优化以兼顾响应速度。利用本机 7 张健康 A100（`GPU 0,1,2,3,4,6,7`，硬性禁用故障 `GPU 5`），预计在约 **7.5 小时总墙钟时间**内完成全部单因素快筛、双种子复验与留出门禁验收。

```mermaid
flowchart LR
    W0["Wave 0 (0.8h)<br/>解码修复与 L1-L4 图谱对齐<br/>Bethe 互信息 + 流形 K_bio 图谱 v2"] --> W1["Wave 1 (1.6h)<br/>样本监督与谱面语义<br/>Anchor-Clamped EM + 24维谱面特征 + Bag-CRF"]
    W1 --> W2["Wave 2 (2.2h)<br/>核心架构跃迁<br/>二阶10态切片格 + 隐把位门控 + K模态头 + 100K预训练"]
    W2 --> W3["Wave 3 (2.0h)<br/>多阶段精炼与 3D 仿真闭环<br/>5-Fold OOF Stage-2 + L1-L4 MuJoCo 轨迹 DPO"]
    W3 --> W4["Wave 4 (0.9h)<br/>全精度集成与五重门禁<br/>异构强集成 + Stage-2 串联 + 四曲 3D 物理验收"]
```

核心量化验收目标（对比现行生产基线 `V4.5-UlnarCond3`）：
- **主测试集 `test_v2`（`7,994` 标，零泄漏）**：求解器匹配率从 `72.32%` 提升至 **`>= 74.20%`（`+1.88 pp` 以上）**，校准负对数似然 `NLL <= 0.705`；
- **三大结构性短板分桶（`test_v2`）**：
  - `k=2` 双音整对精确匹配率：`60.1% -> >= 66.0%`（`+5.9 pp`）；
  - `over_held` 持音中加单音准确率：`64.85% -> >= 69.50%`（`+4.65 pp`）；
  - `finger 4` 召回率：`60.5% -> >= 66.5%`（`+6.0 pp`），连续 `>=3` 音 `±1` 相位漂移占比下降 `>= 25%`；
- **L1-L4 连续三维物理四曲联合基准与初学尺侧门禁**：在《武昌》、《风に吹かれて》（标准/初学双档）、`zuiweida.mxl`、`liszt-s141-la-campanella.mxl` 四曲连续 MuJoCo 评测中实现 `Overlap>5mm == 0`、无鹅颈反折与鹰爪手型回归、无序琶音与过渡期 `EXTRA_KEY` 较现行指法显著下降；初学尺侧基准（`flex34=0.20, flex45=0.30`）`Mean Tendon Energy <= 0.0350`、`Gentle F4 Retention == 100.0%`。

---

## 2. 目标、非目标与物理兼容性契约

### 2.1 目标与非目标

- **目标**：在零数据泄漏前提下，逐项量化样本补全、谱面语义、流形物理图谱、切片手型格、隐把位门控、OOF 二阶段精炼与 MuJoCo 仿真在环 DPO 的真实增益，产出效果最优的 `V5` 全精度生产集成流水线。
- **非目标（显式边界）**：
  1. **不回滚、不覆盖工作树中的物理模型代码**：`assets/hands/m-hand.blend` 与 `services/hand_physics/` 下的 L1-L4 改动保持原样只读调用，指法侧仅通过公开接口（`HandIKSolver.build_key_regions`、`solve_ik_with_regions`、`_biomechanical_energy`、`compute_ulnar_tendon_energy` 及 `wuchang_benchmark.py`）消费最新物理能力；
  2. **不为一味压缩体积而牺牲精度**：不做有损 INT8 量化，不强行裁减有效异构专家或 Stage-2 精炼层；
  3. **不重跑已证伪方向**：不重复测试单骨干盲目扩宽（`d_model > 384` 已证伪提早过拟合）、纯因果自回归 `ArMotorNet`、双手切片交叉注意力 `Slice-ARGI`（`-0.66 pp`）与旧 `V2.8/V3.1` 教师蒸馏；
  4. **不擅杀宿主机已有进程**：评估统一走离线脚本或独立随机空闲端口，不触碰线上运行中的 `:8179` 或 `:5173` 实例。

### 2.2 与当前 L1-L4 物理优化的接口对齐契约

核查工作树 [controller.py](../../services/hand_physics/app/controller.py#L1960-L2095) 与 [build_physics_atlas.py](../../python/fingering_v2/build_physics_atlas.py#L135-L215) 发现一处关键代差：工作树物理引擎已完成锥台黑键（顶宽 `10.6mm`）、全白键连续 L/T 接触流形、`28x28` 肌腱-拉普拉斯协同矩阵 $\mathbf{K}_{\text{bio}}$ 与手腕矢状进出/偏航导纳释放，但 `build_physics_atlas.py` 仍在调用兼容层旧接口 `build_targets + solve_ik`（将白键触点锁死在固定前垫 `x_pref, y_pref`，且用独立对角权重 `_JOINT_W` 估算努力度）。

为彻底吃满当前物理优化成果，确立三条对齐契约：
1. **图谱烘焙切换至连续流形 SQP**：在 `build_physics_atlas.py` 中新增流形模式（保留旧模式开关供 A/B 对照），改为调用 `regions = solver.build_key_regions("RH", notes)` 与 `q, chosen_xy = solver.solve_ik_with_regions("RH", notes, regions, ulnar_flex=ulnar_flex)`，使双黑键夹缝上走廊可达域与自然释放的 `wrist_ty / wrist_yaw` 直接写入 `single_wrist_rel`、`pair_static` 与 `pair_trans`；
2. **能量与间隙度量统一为 L3/L2 原生真值**：图谱中的关节努力度直接读取 `_biomechanical_energy`（基于 `build_biomechanical_precision_matrix` $\mathbf{K}_{\text{bio}}$ 叠加 `compute_ulnar_tendon_energy`），指间最小安全间隙由粗略的指尖站点点距升级为 MuJoCo 胶囊/椭球真实三维几何有向距离 `mj_geomDistance`；
3. **标准解剖恒等性不变量继承**：继续严格遵守 `normalize_ulnar_flex` 规范，当 `ulnar_flex` 为 `None` 或 `(1.0, 1.0)` 时，`3x3` 尺侧差量图谱锚点值恒等于 `0.0`，与 `HandAnatomyFiLM` 零偏置恒等特性保持逐位兼容。

### 2.3 实验防混淆铁律

1. **选型集与留出集硬隔离**：超参网格、模块晋级与集成配权仅允许使用 `dev_v2.json`（`8,697` 标）与 `dev_gated_v31_holdout.json`（`18,944` 标，按曲目级 `source_piece_id` 零泄漏隔离）；`test_v2.json`（`7,994` 标）及 `chopin / mut / abc` 全程封存至阶段门禁一次性评测。
2. **单因素同种子锚定**：Wave 1 与 Wave 2 统一以 `HierarchicalSliceNoteNet`（`d_model=320, d_slice=256, n_layers=2, params=8.1M`）为锚定骨干，固定 `seed=4317, eval_style_id=0, flip_hand_p=0.0, epochs=16`，每次仅变动单一实验变量；单种子胜出项必须在 `seed=4504` 第二随机种子复验一致后方可进入组合集成。
3. **环境与硬件红线**：固定使用 `/root/venv-314/bin/python3`（PyTorch）与 `.venv-physics/bin/python`（MuJoCo 4.2.0），所有训练与采样脚本入口硬断言 `assert gpu_id in {0, 1, 2, 3, 4, 6, 7}`（严禁触碰故障 `GPU 5`），并限制单进程线程 `OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`。

---

## 3. 已核实基线与根因证据表（Grounding）

下表所列事实全部核实自代码库（基准提交 `ab04682` 加当前 L1-L4 物理工作树）与 `.scratch/fingering/v2/` 实测统计：

| 编号 | 已核实事实与量化基线 | 代码与数据溯源 |
| :--- | :--- | :--- |
| **G1** | 现行生产 `V4.5-UlnarCond3`（3 模型 `22.9M`）在 `test_v2` 上达到 `marg 72.32% / vit 71.50% / NLL 0.7332`；离线含手腕闭环与伪标自蒸馏的 4 模型 `v45_new4`（`29.8M`）已达 `marg 72.73% / solver 72.92% / NLL 0.7219`，且 `Top-2` 高达 **`91.16%`**（与 `Top-1` 相差 `18.43 pp`）。 | `models/local-service/README.md`, `.scratch/fingering/v2/evals_v4/holdout_v45/v45_new4.log` |
| **G2** | `test_v2` 全部 `2,180` 处错误中，`|pred - gt| == 1` 邻指偏差占 **`74.9%`**（`1,632` 处），连续 `>=3` 音同向 `±1` 把位平移占 **`15.0%`**（`328` 处）；分指召回率呈现严重“外强内弱”：`finger 1` `82.1%`、`finger 5` `80.2%`，而 `finger 2` `67.8%`、`finger 3` `69.5%`、**`finger 4` 仅 `60.5%`**。 | 实测 `v45_new4__test_v2.json` 逐音混淆矩阵 |
| **G3** | 多声部弱桶高度集中：`test_v2` 整和弦全中率在 `k=3` 三和弦为 `75.0%`（`66/88`），但在自由度更高的 **`k=2` 双音上暴跌至 `60.1%`（`286/476`）**；`over_held`（持音中加单音）准确率仅 **`64.85%`（`463/714`）**，低于单音（`73.96%`）达 `9.11 pp`。 | 实测 `v45_new4.log` 分桶表 |
| **G4** | 权重最高（`1.0-1.4`）的精雕乐谱域（`755,143` 音）总标注密度仅 **`13.2%`**；因成对损失与手腕速度损失要求双端同时有标，精雕域有效监督覆盖率仅为：**`held` 边 `3.2%`**（`2,836/87,801`）、**`intra` 边 `5.3%`**、**`voice` 边 `7.9%`**、**手腕速度 `L_vel` `9.7%`**。 | [train_v4.py](../../python/fingering_v2/train_v4.py#L587-L632) 及 `encoded_v4_real.pt` 全量扫描 |
| **G5** | 真实训练集软教师 `teacher_logits_v4_real.pt` 采用无条件推理（`anchors=None`）生成，未钳制已知人工真值 `y > 0`，在未标区间存在软蒸馏目标与相邻人工锚点把位相位冲突。 | [generate_v4_teacher.py](../../python/fingering_v2/generate_v4_teacher.py#L286-L295) |
| **G6** | 旧版 `mujoco_physics_atlas.npz` 中单指 `wrist_yaw` 全部死锁在 `0.000 ± 0.001 rad`，且因旧前垫 `-133.5mm` 硬截断墙导致混合和弦单指平均腕深与真实多指腕深偏差达均值 `9.1mm`、P90 `19.7mm`、最大 `65.8mm`。 | [physics_prior.py](../../python/fingering_v2/physics_prior.py#L140-L157), [build_physics_atlas.py](../../python/fingering_v2/build_physics_atlas.py#L138-L145) |
| **G7** | 推理与导出存在三处断层：[export_onnx.py](../../scripts/fingering/export_onnx.py#L731-L960) 未导出 `held_pair_head`、`slice_unary_head` 及 `use_wrist_feedback`；生产配置设 `transition: 0.0` 使已计算的 `voice_pairs` 乘零丢弃。 | [export_onnx.py](../../scripts/fingering/export_onnx.py#L731-L960), [fingering_service.py](../../server/fingering_service.py#L350-L410) |

---

## 4. Wave 0：解码链路修复与 L1-L4 连续流形图谱对齐（预计墙钟 0.8h）

**阶段结论先行**：在启动大规模重训前，先修复推理链路中无需重训即可回收精度的 **Bethe 后验互信息分解、`held_pair_head` 持音排斥与 `use_wrist_feedback` ONNX 导出**，并基于当前工作树 L1-L4 物理控制器烘焙新一代连续流形物理图谱 `Atlas v2`。

> **Why & What - Bethe 精确后验互信息替代 `transition: 0.0`**
>
> **What:** 直接利用 [crf_np.py](../../python/fingering_v2/crf_np.py#L230-L301) `crf_125_marginals_np` 已算出的相邻联合后验 $q_{t-1,t}$ 与单点边缘 $q_t$ 导出对数互信息 $\psi_{t-1,t}(a,b) = \log \frac{q_{t-1,t}(a,b)}{q_{t-1}(a)\,q_t(b)}$ 作为前端 `transition` 势能，并将 `held_pair_head` 接入跨切片持音评分。
>
> **Why:** 现行 `unary` 已是积分过全链转移的 $\log q_t$，若再叠加原始转移矩阵会重复计数局部耦合；但强设 `transition: 0.0` 会退化为逐音独立 Argmax，在双峰等价把位处产生半途模态拼缝（导致跳指或同指重用）。树图 Bethe 分解 $\log P(\mathbf{y}) = \sum_t \log q_t + \sum \log \frac{q_{t-1,t}}{q_{t-1}q_t}$ 在数学上严格零双重计数且完整保留相邻路径相干性。该项不解决 $k \ge 3$ 和弦跨切片高音旋律截断问题（由 ch. 6.1 解决）。
>
> **Alternatives considered:**
> - *直接输出 125 态 Viterbi 硬序列跳过前端结构化求解：* 会丢失节点级置信度分布，导致前端结合用户手动 `Finger Anchor`、尺侧护栏及跨切片长持音 A* 搜索时无法按不确定度柔性让步。
>
> **Fallback:** 若跨声部非链边引入环路近似偏差，仅对相邻时间步主链边注入 Bethe 互信息，其余辅助边保持阻尼权重 `<= 0.15`。

> **Why & What - 基于 L1-L4 连续流形与肌腱协同矩阵重烘焙 3D 物理图谱（Atlas v2）**
>
> **What:** 升级 [build_physics_atlas.py](../../python/fingering_v2/build_physics_atlas.py) 调用工作树 `HandIKSolver.build_key_regions`、`solve_ik_with_regions`、`_biomechanical_energy` 与 `mj_geomDistance`，烘焙包含锥台黑键上走廊可达性、$\mathbf{K}_{\text{bio}}$ 肌腱应变能与真实 `wrist_ty / wrist_yaw` 的 `mujoco_physics_atlas_v2.npz` 及配套 `3x3` 尺侧差量图谱。
>
> **Why:** 旧图谱在旧版前垫硬墙（`-133.5mm`）下烘焙，把大量在真琴上完全舒适的“拇指黑键 + 长指白键上走廊”（如 `Bb4(1)-G5(4)`、`F#4(2)-G4(3)`）误标为高误差/拧腕高能耗状态，误导了神经网络的 `PhysicsPotentialLayer`；同时旧图谱 `wrist_yaw == 0` 使手腕第 3 通道完全退化。切换至 L1-L3 流形求解器只需约 35 秒离线 CPU 烘焙，即可将物理侧重构红利无损传导至指法网络，且运行时仍保持 100% 纯张量查表（零运行时 MuJoCo 依赖）。该图谱仍为二元音对级静态/单步摘要，连续多音动力学效应留待 ch. 7.2 解决。
>
> **Alternatives considered:**
> - *维持旧版 `mujoco_physics_atlas.npz` 不变以避免物理权重重新适应：* 会导致神经网络内嵌的物理直觉与下游 L1-L4 3D 仿真验证器自相矛盾（网络刻意避开上走廊指法，而仿真器恰恰擅长上走廊自然手拱）。
>
> **Fallback:** 将新图谱保存为独立文件名 `mujoco_physics_atlas_v2.npz`（不覆盖 V4.5 现役图谱），在 Wave 1 做同种子严格单因素 A/B（`W1.0` 旧图谱 vs `W1.0m` 新流形图谱），仅在 `dev_v2` 与 3D 物理指标占优时切换。

### 4.1 Wave 0 执行清单与门禁

| 实验 ID | 具体动作 | 修改/新增路径 | 验证方式与晋级门禁 |
| :--- | :--- | :--- | :--- |
| **W0.1** | 导出精确 Bethe 互信息转移矩阵，在 `v45_new4` 与 `V4.5-UlnarCond3` 上扫描 `transition in {0.0, 0.15, 0.30, 0.50, 0.75}` | [crf_np.py](../../python/fingering_v2/crf_np.py)、[predict_eval_v4.py](../../python/fingering_v2/predict_eval_v4.py)、[fingering_service.py](../../server/fingering_service.py) | `dev_v2` 与 `gated31` 匹配率不降且至少一集提升 `>= +0.15 pp`，`quickReuse` 下降 |
| **W0.2** | 在 `.pair.onnx` 与服务端补齐 `held_pair_head` 推理，对比后端 `_held_mean_field_refine` 与前端 [solveFingering.ts](../../src/solver/solveFingering.ts) 持音对直连 | [export_onnx.py](../../scripts/fingering/export_onnx.py)、[types.ts](../../src/prior/types.ts)、[solveFingering.ts](../../src/solver/solveFingering.ts) | `dev_v2` `over_held` 分桶提升 `>= +0.40 pp`，`gated31` `held_steal_rate` 下降 `>= 0.40 pp` |
| **W0.3** | 为 `V4PhysicsHeadOnnxMixin` 与 `V4HierarchicalSliceNoteOnnxWrapper` 补齐 `use_wrist_feedback` ONNX 图导出 | [export_onnx.py](../../scripts/fingering/export_onnx.py) | 对 `v45_hier_selfdist_wfb_ctrig_s2.pt` 校验 FP32 ORT vs PyTorch `max_logit_diff <= 1e-5` |
| **W0.4** | 新增 `--manifold-v2` 模式调用 L1-L3 `solve_ik_with_regions` + `_biomechanical_energy` + `mj_geomDistance`，烘焙 `mujoco_physics_atlas_v2.npz` 与 `mujoco_physics_atlas_ulnar_v2.npz` | [build_physics_atlas.py](../../python/fingering_v2/build_physics_atlas.py)、[physics_prior.py](../../python/fingering_v2/physics_prior.py) | 核验 `single_wrist_rel` 释放非零生理 `wrist_yaw`，混合双音 `Bb4(1)-G5(4)` `tip_err < 1.5mm` 且 `(1.0, 1.0)` 差量严格全零 |

---

## 5. Wave 1：样本监督补全、谱面语义与流形图谱单因素快筛（7 卡并行，预计墙钟 1.6h）

**阶段结论先行**：固定同一 `8.1M` `HierarchicalSliceNoteNet` 骨干与 `seed=4317`，在 7 张 A100 上同步单因素检验 **L1-L3 新流形物理图谱**、**Anchor-Clamped Soft-EM 边监督补全**、**24 维 MusicXML 谱面语义** 与 **多演奏家 Bag-CRF 集合损失**。

> **Why & What - Anchor-Clamped Soft-EM 消除 90%+ 精雕边监督盲区与教师相位冲突**
>
> **What:** 在真实部分标注语料上，将已知人工指号 `y_obs > 0` 作为观测锚点传入 `crf_125_marginals_np(lg, anchors=y_obs, obs_noise=0.003)`，用两端人工真值夹逼出的高置信条件后验 $Q(y_t \mid x, y_{\text{obs}})$ 与 $Q(y_u, y_v \mid x, y_{\text{obs}})$ 软监督 `held/intra/voice` 成对头、手腕速度 `L_vel` 与主干 KL 蒸馏。
>
> **Why:** 精雕乐谱仅在 `13.2%` 的换把/难点处印指号，导致双端同时有标的 `held` 边仅占 `3.2%`、`intra` 边仅占 `5.3%`；且无条件教师在未标音符上常输出与相邻人工锚点相反的把位相位。在两端人工真值与 3D 物理约束联合夹逼下，中间未印顺指（尤其是被大量省略的 `3, 4` 指）条件后验高度确定（通常 `>98%`），可直接将精雕域成对边与手腕速度监督量放大 `10-25 倍`，同时校正“只印 1 指穿指、漏印 4 指顺指”的 MNAR 采样偏置。该项不解决整段无任何人工标指曲目的多解性（由 ch. 5.2 `W1.5` 解决）。
>
> **Alternatives considered:**
> - *直接用 Viterbi 硬填充 `y == 0` 作为伪真值：* 在离人工锚点较远的真正多解区会强灌过自信单一标签，实测劣化概率校准 `NLL`。按后验置信度门控（$\max Q \ge 0.80$ 或熵加权）的软交叉熵可自然衰减模糊区梯度。
>
> **Fallback:** 若主干单点软 KL 在高标注密度源（如 `pig_v2`）产生过平滑，仅对标注密度 `< 60%` 的部分标注源启用主干夹逼 KL，全源保留成对边与 `L_vel` 软后验监督。

> **Why & What - 注入 24 维 MusicXML 谱面语义并配 `p=0.25` Metadata Dropout**
>
> **What:** 将 [parser.ts](../../src/musicxml/parser.ts#L1250-L1275) 已解析的节拍强弱相位、`<slur>` 连线/跳音/踏板、显式 `<voice>` 符干归属及倚音/琶音/调号地形编码为 `24` 维 D4 对称特征（`F_DIM: 240 -> 264`），训练期按序列以 `p = 0.25` 随机整块置零。
>
> **Why:** 相同毫秒时值的音符流在 `4/4`（4 音组）与 `6/8`（3 音组）中指法周期完全不同；连线边界决定能否自然抬手复位而免于拧腕穿指；显式 `<voice>` 符干能在同手双声部交叉或大跳时避免贪心最近音高启发式接错声部线。`p = 0.25` Metadata Dropout 保证纯 MIDI 或无标记简谱（`has_markup_mask == 0`）输入时平滑回退至几何时值推理。代价是需同步维护 Node 提取脚本、TS 请求构造器与 Python `features.py` 的 24 维契约及跨端单测。
>
> **Alternatives considered:**
> - *将完整乐谱序列化为 MusicBERT / SMT-ABC 复合 Token 重头训练 Transformer：* 放弃了已验证极高效的 D4 严格手性对称连续几何坐标系与 3D MuJoCo 物理张量逐位对齐结构，标注样本效率远低于在 240 维几何底座上增量正交注入 24 维谱面语义。
>
> **Fallback:** 通过 `W1.3`（节拍+调性）与 `W1.4`（连线+声部+奏法）拆分消融，仅合入带来正净增益的特征子块。

### 5.1 新增 24 维谱面语义通道定义（`cols 240..263`）

- **节拍强弱与律动分组（`240..247`，8 维）**：小节相位 $\sin/\cos(2\pi \phi_{\text{bar}})$、拍内细分相位 $\sin/\cos(2\pi \phi_{\text{beat}})$、小节强拍 `is_downbeat`、次强拍 `is_secondary_beat`、三连音/复拍子三分组 `is_ternary_subdiv`、弱起小节 `is_anacrusis`。
- **连线呼吸、奏法与踏板（`248..255`，8 维）**：处于连线内 `in_slur`、连线起点 `slur_start`、连线终点（允许呼吸抬手）`slur_end`、跳音 `is_staccato`、保持音/重音 `is_tenuto_accent`、踏板激活 `pedal_active`、换踏边界 `pedal_change`、全谱有效表情标记掩码 `has_articulation_markup`。
- **显式声部、装饰音与调性地形（`256..263`，8 维）**：同手外侧主旋律声部 `is_outer_voice`、同手内侧伴奏声部 `is_inner_voice`、前/后同 `<voice>` 符干延续标志（同时用于修正 `voice_u -> voice_v` 图连边）、紧邻前倚音标志 `has_grace_prefix`、琶音记号 `<arpeggiate>`、调号自然音阶内音 `in_key_scale` 与临时变化音 `is_accidental`（D4 镜像增强时按五度圈镜像同步变换调号）。

### 5.2 Wave 1 七卡并行实验表（统一骨干 `hier_slice_note 8.1M`，`seed=4317`，`epochs=16`）

| GPU | 实验 ID | 单一变动变量（对照基准 `W1.0`） | 关键考核指标（`dev_v2` & `gated31`） |
| :---: | :--- | :--- | :--- |
| `0` | **W1.0 (`ctrl_old_atlas`)** | 严格控制组：`F_DIM=240`，`ctrig=True, wfb=True`，现役 `Atlas v1`，纯真实硬标签 | 锚定同超参零点基准 |
| `1` | **W1.1 (`manifold_atlas_v2`)** | 仅将物理引擎底层图谱切换为 L1-L3 连续流形 **`Atlas v2`**（ch. 4.1 `W0.4`） | 检验上走廊解锁与真实 `wrist_yaw/ty` 对混合和弦、`k=2` 及手腕轨迹损失的净增益 |
| `2` | **W1.2a (`clamped_edges`)** | 仅启用 **Anchor-Clamped 软后验监督 `held/intra/voice` 成对头与手腕速度 `L_vel`** | 检验精雕域边监督 `3.2% -> 90%+` 对 `over_held`、`k=2` 与 `held_steal_rate` 改善 |
| `3` | **W1.2b (`clamped_full`)** | `W1.2a` + 部分标注源主干 CRF 锚点夹逼软 KL 蒸馏（`0.25 -> 0.05` 末期退火） | 检验消除教师相位打架与 MNAR 偏置后 `finger 4` 召回率与 `cal_nll` 提升 |
| `4` | **W1.3 (`sem_meter_key`)** | 仅拼接节拍强弱层级 + 调性地形（`+10` 维，`metadata_drop_p=0.25`） | 检验连续 `>=3` 音 `±1` 相位漂移削减率 |
| `6` | **W1.4 (`sem_slur_voice`)** | 仅拼接 `<slur>`/奏法/踏板 + 显式 `<voice>` 符干与声部修正连边（`+14` 维，`metadata_drop_p=0.25`） | 检验连线断句与同手双声部分离对 `over_held` 与复调谱增益 |
| `7` | **W1.5 (`bag_crf_multi`)** | 将 `pig_v2` 同曲多演奏家标注（150 曲 309 套）与多版本古典谱聚合成多参考包，最小化集合负对数似然 $-\log \sum_{k=1}^K \frac{1}{K} P(\mathbf{y}^{(k)} \mid x)$ | 检验消除多解梯度撕裂后 `Top-1` 匹配率与内指置信度锐度 |

**Wave 1 晋级判据**：单因素相对 `W1.0` 在 `dev_v2` 上 `cal_marg - 0.06 * cal_nll` 提升 `>= +0.20 pp`（或目标弱桶提升 `>= +1.20 pp` 且全局 `cal_nll` 与 `gated31` 不劣化），并通过 `seed=4504` 第二种子复验及“谱面扩展维全置零纯 MIDI 兼容测试”，全部胜出因素合并为 **Wave 1 数据底座 `D_v5`**。

---

## 6. Wave 2：核心模型结构跃迁与无标预训练消融（7 卡并行，预计墙钟 2.2h）

**阶段结论先行**：在 `D_v5` 数据底座上，单因素测试三项针对多声部拍平与把位模糊的原生架构升级（**二阶 10 态切片手型格主解码器**、**隐把位场粘滞门控递推**、**$K=3$ 多假设轨迹头**）以及 **10 万无标双谱表钢琴曲自监督预训练**，最终构建高多样性异构集成教师。

> **Why & What - 二阶 10 态切片手型格（2nd-Order Slice-State Lattice CRF）升级为主解码器**
>
> **What:** 将主输出图模型从音符级一维拍平 125 态链升级为切片级单调手型状态格（每切片 $k \in 1..5$ 对应 $\binom{5}{k} \le 10$ 个严格单调指法状态，构建跨切片二阶手型状态转移与切片级三维手腕最小加加速度势能）。
>
> **Why:** 音符一维拍平链在 `k=2` 双音中割裂了高低两声部的同步手型转移，在 `k >= 3` 和弦进行中因同切片内音耗尽 2 步马尔可夫窗口而彻底丢失前一和弦高音旋律连接。在切片元组空间直接建图（平均每切片仅 `5.6` 个有效状态，序列长度 $M \approx 0.78 T$），使平行双音 `(1,3) -> (2,4) -> (3,5)` 成为原子的单步状态转移，并从状态空间定义上保证 `0%` 和弦重指或逆序。该层不单独覆盖跨多个切片的超长持音排斥（由 `held_pair_head` 与 ch. 7.1 二阶段物理状态机协同处理）。
>
> **Alternatives considered:**
> - *保留 125 态音符主链，推理期外挂 `lattice_blend` 重排：* 已在 V4.5 P3 实验证伪（`dev_v2 NLL 0.7656 -> 0.8703`），因为两套不同配分函数的对数边缘事后相加会造成严重的和弦内部相关性过计数。
>
> **Fallback:** 对极罕见 `k >= 6` 单手多音和弦（占比 `< 0.05%`），按单点先验保留 Top-10 合法单调子集，维持批量矩阵树归约固定宽度 `MAX_STATES = 10`。

> **Why & What - 隐把位场换把门控（Latent Hand-Frame Shift-Gate）与 $K=3$ 多假设轨迹头**
>
> **What:** 在切片流中加入受三维手腕跳变监督的换把门控 $g_s \in [0, 1]$，执行粘滞状态递推 $\mathbf{z}_s = (1 - g_s)\mathbf{z}_{s-1} + g_s \tilde{\mathbf{z}}_s$ 锁定同把位隐向量；在输出端并行预测 $K=3$ 组完整轨迹势能与句级模态权重 $\pi_k$，以退火 Winner-Takes-All 损失训练并在推理时择一全局最优模态。
>
> **Why:** 钢琴演奏约 `75%` 的步长处于固定五指把位内，粘滞门控可从结构上阻止同把位内部手腕隐状态微漂引发的 `±1` 指滑移；而当一整句客观存在高/低两种合理把位时，单峰 CRF 被迫输出两者的均值分布，导致处于交叠区的 `2, 3, 4` 指概率扁平模糊。$K=3$ 假设头允许每个分支专注拟合一种锐利自洽的把位流，推理时选整句最优分支而非对多分支求糊平均。
>
> **Alternatives considered:**
> - *改用因果自回归 Transformer Decoder 逐音采样：* 历史 `ArMotorNet` 实验与 `decoder-architecture.md` 已证实，缺少全局双向精确配分函数的逐音自回归易发生暴露偏差累积，在开发集上落后双向结构化模型约 `3 pp`。
>
> **Fallback:** 若 $K=3$ 分支在部分小曲风上发生赢家通吃坍缩（仅单个分支更新），加入 `0.02` 批次模态均衡熵正则，或退回单分支 `Hand-Frame Shift-Gate`。

### 6.1 Wave 2 七卡并行结构消融与异构集成构建

| GPU | 实验 ID | 架构与单一结构变量（基于 `D_v5` 数据底座） | 核心验收重点 |
| :---: | :--- | :--- | :--- |
| `0, 1` | **W2.1 (`slice_lattice_2nd`)** | `hier_slice_note` 主头升级为 **2nd-Order 10-State Slice-Lattice CRF**（双种子 `4317, 4504`） | `k=2` 双音整对匹配率（目标 `>= +2.5 pp`）、多音和弦旋律连贯度、全局 `cal_nll` |
| `2, 3` | **W2.2 (`hand_frame_gate`)** | `hier_slice_note` 接入 **`HandFrameShiftGate` 粘滞把位递推**（由夹逼 3D 手腕位移 `|\Delta w_x| > 0.75 wk` 提供 `0.10` 辅助监督，双种子 `4317, 4504`） | `finger 4` 召回率（目标 `>= +2.0 pp`）、连续 `>=3` 音 `±1` 相位偏移削减率 |
| `4` | **W2.3 (`k3_plausible_modes`)** | 在 `W2.2` 上叠加 **$K=3$ 多假设轨迹头**（温度退火 `1.0 -> 0.25` Winner-Takes-All） | 多解古典谱整手完全一致数（`Whole-Hand`）与 `Viterbi` 路径命中率 |
| `6, 7` | **W2.4 (`pdmx100k_pretrain`)** | 从本地 `mxl.tar.gz` 抽取 `100,000` 条零泄漏无标双谱表序列，做 3 轮 **掩码切片音高/声部重建 + 无监督期望 L1-L3 物理能量最小化** 预训练，随后在 `D_v5` 微调 `hier_slice_note`（GPU 6）与 `hybrid_conformer`（GPU 7） | 复杂织体、罕见调号及 `dev_gated_v31_holdout` 泛化增益 |

**异构强第一阶段集成（`V5-Stage1-Ensemble`）训练**：
汇总 Wave 2 胜出结构组件，利用全部 7 张健康 A100 训练 **5 至 6 个真正异构的第一阶段专家模型**（覆盖 `HierarchicalSliceNoteNet` 原向与 D4 翻转、`HybridConformerGraph`、`PolyGraphBiLSTM`、`PhysicsSliceBiLSTM`，以及融合 `30,000` 手 `pdmx_unlabeled` Born-Again 强伪标的多代学生专家）。鉴于部署规模不受限，凡在 `dev_v2 + gated31` 联合凸优化选型中获得非零正权重且提升袋外校准的异构专家全部保留入列。

---

## 7. Wave 3：5-Fold OOF 二阶段物理精炼器与 L1-L4 MuJoCo 仿真闭环 DPO（预计墙钟 2.0h）

**阶段结论先行**：在部署不受限条件下，正式启用两层串联架构，用严格的 **5-Fold Out-of-Fold (OOF)** 训练 66 维显式五指寄存器状态精炼器 `DualHandPhysicsRefiner`，并用当前工作树 L1-L4 连续 MuJoCo 物理仿真器执行轨迹级硬负例挖掘与直接偏好优化（Sim-in-the-Loop DPO）。

> **Why & What - 5-Fold OOF 激活二阶段 `DualHandPhysicsRefiner` 串联部署**
>
> **What:** 按作品级 `source_piece_id` 将训练集切分为 5 个零重叠折，用袋外 `V5-Stage1` 温度校准概率构造 [dual_hand_physics_refiner.py](../../python/fingering_v2/models/dual_hand_physics_refiner.py#L43-L195) 的 66 维连续状态特征（5 指实时期望持音占用率 `held_occ[0..4]`、每指最近触键位置/时间差、期望三维手腕速度/加速度、全曲重复动机留一法共识 `q_motif` 及对侧手同时刻后验），训练残差精炼网络并在生产推理中直接串联运行。
>
> **Why:** 第一阶段网络在单次前向中无法显式追踪“第 3 指当前正被 E4 按死，因此接下来 400ms 内 1、2 指被拓扑锁在 E4 左侧，4、5 指被锁在右侧”的动态手指寄存器占用，而这正是 `over_held` 落后单音 `9.11 pp` 的核心根因。此前二阶段原型失败（`dev NLL 0.7690 -> 0.9871`）的唯一原因是使用了训练集同样本（in-sample）过自信概率，使精炼器退化为恒等复读机并在开发集崩溃。5-Fold OOF 配合训练期边缘概率温度抖动（`T ~ Uniform(0.9, 1.4)`）彻底消除训练/测试置信度失配；在部署不受限前提下，仅 `2.1M` 参数的精炼器串联运行仅增延迟 `< 8%`，却能直接提供跨小节动机一致性与五指占用状态机。
>
> **Alternatives considered:**
> - *仅把 Stage-2 蒸馏回 Stage-1 而不在线串联运行：* 单阶段网络受限于无显式手指占用递归寄存器，难以 100% 拟合长时程跨小节持音排斥与全曲远距动机共识；在线保留 Stage-2 效果上限更高（同时仍可把 Stage-2 软分布反哺给下一代 Stage-1 形成双向增益）。
>
> **Fallback:** 在推理串联时通过 `dev_v2 + gated31` 校准残差融合步长 `stage2_alpha in [0.25, 1.0]`；零初始化输出头保证最差退化严格不低于 `V5-Stage1-Ensemble`。

> **Why & What - L1-L4 MuJoCo 连续仿真器在环轨迹偏好微调（Sim-in-the-Loop Trajectory DPO）**
>
> **What:** 在多声部、快速左手琶音、跨手重叠与大跨度训练片段上采样模型 Top-6 候选指法路径，调用工作树 L1-L4 `services/hand_physics/` 连续仿真与校验器（配点样条 QP + 2ms 投影 CBF + `validator.py`）实测三维接触质量，将“高模型概率但触发三维碰撞/轻触漏音/额外误触/反折高能”的路径作为硬负例 $\mathbf{y}^-$，执行带 KL 锚定的序列级 DPO 微调。
>
> **Why:** 静态二元图谱无法覆盖连续高速多音运动中的三维刚体惯性超调、跨黑键棱线刮擦与双手空间交错干涉。离线多进程调用真实 MuJoCo 仿真器筛选偏好对，无需物理引擎可微即可让神经网络直接学会“在符号先验相近的两套指法中，主动选三维连续轨迹零刮擦、零碰撞的那一套”。
>
> **Alternatives considered:**
> - *仅靠调大前端 `ergonomic` 静态手工启发式权重压制物理告警：* 调大静态 2D 惩罚会普遍误伤肖邦/李斯特等浪漫派合法大跨度指法，曾实测导致 `test_v2` 符号匹配率大幅滑坡 `> 1.0 pp`。
>
> **Fallback:** 锁定参考分布 KL 系数 $\beta \ge 0.25$、小学习率 `1.5e-4` 微调 `2-3` 轮，确保符号 `dev_v2` 匹配率波动在 `±0.10 pp` 以内而三维物理违规显著下降。

### 7.1 Wave 3 实施流程

1. **步骤 W3.1（5-Fold OOF Stage-1 后验生成与 `DualHandPhysicsRefiner` 训练，约 60 分钟）**：
   - 7 卡并行训练 5 折袋外代表模型（每折严格按 `source_piece_id` 划分），生成全量真实训练集与双开发集的袋外温度校准边缘分布；
   - 扩展 `DualHandPhysicsRefiner` 同步支持 `anatomy_vec = [span_scale, flex34, flex45]` 条件输入（零偏置 `HandAnatomyFiLM`，保证标准档零漂移），训练并校准最优 `stage2_alpha`。
2. **步骤 W3.2（L1-L4 连续 MuJoCo 轨迹硬负例采样与 DPO + 尺侧双轨精调，约 60 分钟）**：
   - 抽取 `1,800` 段高难度多声部/琶音/黑键混合片段，采样 Viterbi 与 5 条温度路径，用 24 核 `.venv-physics/bin/python` 只读调用工作树 L1-L4 物理管线评分，构建约 `5,000` 组三维物理偏好对 $(\mathbf{y}^+, \mathbf{y}^-)$：
     $$\mathcal{L}_{\text{DPO-3D}} = -\log \sigma\!\left(\beta \Big[\log \frac{P_\theta(\mathbf{y}^+\mid x)}{P_{\text{ref}}(\mathbf{y}^+\mid x)} - \log \frac{P_\theta(\mathbf{y}^-\mid x)}{P_{\text{ref}}(\mathbf{y}^-\mid x)}\Big]\right)$$
   - 同步联合 [generate_ulnar_counterfactual.py](../../python/fingering_v2/generate_ulnar_counterfactual.py) 基于 `Atlas v2` 生成的 6 档尺侧反事实软分布执行双轨混合精调（专家轨锚定真实标注 + DPO-3D，初学轨优化反事实 KL + 物理单调性正则 `loss_mono`）。

---

## 8. Wave 4：全精度服务端集成、无损分块加速与五重验收门禁（预计墙钟 0.9h）

### 8.1 全精度推理管线升级（零精度妥协）

1. **服务端与 ONNX 原生支持 `Stage-1 异构集成 -> Stage-2 Refiner` 串联**：
   - 扩展 [export_onnx.py](../../scripts/fingering/export_onnx.py) 与 [fingering_service.py](../../server/fingering_service.py)（含 PyTorch 与 ONNX 双后端），完整导出 `V5-Stage1` 全部胜出异构专家、`held_pair_head`、`use_wrist_feedback`、切片格解码头及 `DualHandPhysicsRefiner.onnx`，全部保持 **FP32 无损全精度**。
2. **数学逐位等价的 $O(T \cdot 3W)$ 分块局部注意力**：
   - 将 V4/V5 Conformer 与 `SliceRoPEAttention` 的 ONNX 包装器从 `(1, 1, T, T)` 稠密掩码升级为 `TiledConformerOnnxWrapper` 同款 $(W, 3W)$ 分块矩阵乘（数学误差 `< 1e-5`），确保在专家数扩充与串联 Stage-2 后，桌面端单首长曲推理依然维持秒级流畅响应。

### 8.2 五重硬性发布验收门禁（定稿一次性解锁）

最终 `V5` 候选系统必须**同时满足**以下 5 项门禁，方可提请用户确认上线：

| 门禁 | 验收内容 | 评测工具与基准集 | 硬性通过指标（对比现行生产 `V4.5-UlnarCond3`） |
| :--- | :--- | :--- | :--- |
| **Gate 1** | **零泄漏符号留出集全满贯** | `predict_eval_v4.py` + `eval_v2.mjs --breakdown` 跑 `test_v2`、`test_v2 --locks`、`dev_gated_v31_holdout`、`chopin`、`mut`、`abc` | `test_v2 >= 74.00%`（基线 `72.32%`），全部 6 个未见测试集全面正增长；`k=2`、`over_held`、`finger 4` 三大弱桶显著拉升，`chordPairs == 0` |
| **Gate 2** | **纯 MIDI 退化安全与标准解剖恒等** | 谱面扩展维全置 `0` 退化评测 + `anatomy = [1.0, 1.0, 1.0]` vs `None` 单测 | 无谱面元数据输入下准确率不低于 240 维同构基线；标准解剖向量下 `HandAnatomyFiLM` 与尺侧差量严格为零（`np.array_equal`） |
| **Gate 3** | **L1-L4 四曲连续 3D 物理联合基准** | 只读调用工作树 L1-L4 物理引擎跑《武昌》、《风に吹かれて》（标准/初学双档）、`zuiweida.mxl`、`liszt-s141-la-campanella.mxl` | 全四曲 `Overlap>5mm == 0`、零鹅颈反折/鹰爪手型畸变；有序触键命中率、过渡期 `EXTRA_KEY` 与跨手 `missing-contact` 均优于或持平 V4.5 指法输入 |
| **Gate 4** | **初学尺侧 3D 肌腱痛点基准** | `.venv-physics/bin/python scripts/fingering/eval_ulnar_benchmark.py`（`12` 用例 × `std/dev/beg`） | `beg (0.20, 0.30)` 档 `Mean Tendon Energy <= 0.0350`，`Fast Osc <= 3`，`Held Locks == 0`，`Gentle F4 Retention == 100.0%`，`Mean Wrist Shift <= 8.5 mm` |
| **Gate 5** | **ONNX 全精度对齐与全量回归单测** | `export_onnx.py`、`fingering_service.py`、`npx vitest run`、`.venv-physics/bin/pytest` | FP32 ONNX 与 PyTorch 端到端边际对数概率 `max_diff <= 1.0e-5`；前端 Vitest 套件与物理后端 Pytest 套件 100% 通过 |

---

## 9. 收益、工程代价与残余风险

### 9.1 收益与代价

**预期收益：**
- **天花板级符号与物理双优表现**：解除部署体量束缚后，异构多模型集成 + OOF 二阶段五指状态机 + L1-L4 连续流形物理闭环可同时吃尽局部几何、长程乐句动机、谱面连线/节拍语法与连续三维动力学收益；
- **两套核心子系统真正同频**：指法网络内嵌的 `Atlas v2` 及轨迹 DPO 与下游三维手部展示后端共享同一套 L1-L4 锥台黑键流形与 $\mathbf{K}_{\text{bio}}$ 解剖能量定义，彻底消除“指法器觉得好弹、三维手模却反折擦键”的模型错位。

**必须承担的工程代价：**
- **包体与磁盘体积增长**：采用 5 至 6 个 FP32 异构 Stage-1 专家加 Stage-2 Refiner 后，本地服务 ONNX 压缩包体积预计从 `76.5 MiB` 增至 `130-165 MiB`（因 `fingering_service.py --oneshot` 支持按模型顺序流式加载后即刻释放，峰值内存仍仅相当于单个模型，不影响小内存机器稳定性）；
- **跨语言 264 维特征契约维护**：Node 语料构建、TypeScript `remoteService.ts` 与 Python `features.py` 必须同步升级至 264 维，并通过 `scripts/fingering/check-features.mjs` 逐维数值回归测试锁死；
- **图谱与物理参数联动更新**：若未来 `services/hand_physics/app/controller.py` 再次大幅调整 $\mathbf{K}_{\text{bio}}$ 刚度，需运行一次约 35 秒的 `build_physics_atlas.py --manifold-v2 --ulnar-grid` 刷新图谱。

### 9.2 残余风险与禁忌事项

1. **风险：多演奏家流派在单曲内混杂**：虽然 Bag-CRF 允许模型学习不同专家流派，但若集成中各专家分别偏向不同流派，简单对数平均仍可能在局部产生折中。通过 Stage-2 `DualHandPhysicsRefiner` 的全曲动机共识特征 `q_motif` 与二阶切片格全局解码可确保单曲内部指法风格前后统一。
2. **禁忌事项（What NOT to do）**：
   - **严禁**使用未经 K-Fold OOF 隔离的训练集同样本 Stage-1 预测去训练 Stage-2 精炼器；
   - **严禁**在未加 `metadata_drop_p` 的情况下训练 264 维特征模型，防止纯 MIDI 或无 `<slur>` 乐谱输入出现悬崖式掉点；
   - **严禁**在实验脚本中硬编码操作 `GPU 5` 或修改工作树中未提交的 `services/hand_physics/` 源码。

---

*本文档第 3 节为已核实代码与实测基线事实，第 4 至 9 节为经确认策略（效果优先、兼容现行 L1-L4 物理优化）后的正式实验执行方案；待下达开跑指令后按 Wave 0 -> Wave 4 顺序推进。*
