# 3D 手部物理模型通用化重构方案：连续键面流形、肌腱协同先验与无碰配点轨迹

**以四层统一连续优化架构替代 `services/hand_physics/` 中的离散盒切换与启发式姿态状态机，在不修改 `Key Contact v1` 协议与线上 V4.5 指法权重的前提下根治白键上走廊锁死、鹅颈反折、鹰爪钩指与过渡期擦键。**

| 项目 | 内容 |
| :--- | :--- |
| **状态** | Draft / Design-agreed (待实施) |
| **负责模块** | 物理仿真后端与单源资产管线 (`services/hand_physics/`) |
| **作用范围** | `services/hand_physics/blender_tools/`、`services/hand_physics/assets/piano_hands_m.xml`、`services/hand_physics/app/{controller,planner,validator}.py`；显式冻结 `src/handSim/protocol.ts` 与线上 V4.5 ONNX 指法权重 |
| **关联文档** | [ADR 0006: MuJoCo 后端与单源 Blender 手模资产](adr/0006-mujoco-backend-and-blender-hand-assets.md)、[尺侧肌腱粘连自适应指法方案](ulnar-coupling-beginner-fingering-plan.md) |
| **目标读者** | 物理控制、生物力学建模与指法引擎开发者 |

---

## 1. 核心结论与方案总览

我们建议对 `services/hand_physics/` 执行四层通用化重构（L1 几何校准、L2 连续接触流形、L3 解析肌腱与跨指拉普拉斯协同、L4 少配点无碰样条与 2ms 投影控制屏障滤波），并彻底移除 `Stage 1b` 二阶段上走廊切换、硬编码 MIDI 姿态修正与近千行过渡相位特判。

实测表明，当前模型在混合和弦与纯白键七和弦中强行将长指弯折到白键下部，根源并非单一阈值偏差，而是五重机制耦合：MuJoCo 黑键碰撞体缺失顶面收窄锥度（顶宽 `13.80mm` 挤占双黑键夹缝至 `11.67mm`）、白键前垫上界硬截断在 `-133.5mm`（令最长指 `F3` 全琴上走廊可用率跌至 `0%`）、指内缺失 `DIP-PIP` 肌腱耦合诱发鹅颈反折与鹰爪代偿、手腕矢状轴 `wrist_ty` 被二值先验锁死，以及关节空间开环线性插值引发高频擦键。

本方案将全部特例收敛为具有统一物理量纲的连续二次规划（SQP/QP）与原生三维有向距离屏障（`mujoco.mj_geomDistance`）。预期收益是消除反折与鹰爪畸形、打通全部 7 个白键的上走廊连续可达域、显著压降过渡期 `EXTRA_KEY` 与跨手 `missing-contact`，同时保持 1 秒流式窗口单核耗时 `<= 350ms`（`>= 2.8x` 实时）。主要代价是单次 IK 迭代需增加约 6 至 12 次微秒级凸原语距离查询，且需一次性重新导出 `piano_hands_m.xml` 碰撞几何并重新标定 `controller.py` 的统一刚度超参。

---

## 2. 目标、非目标与术语定义

### 2.1 目标与非目标

**目标（Goals）：**
1. **打通全白键连续纵深可达域**：消除前垫 `-133.5mm` 虚拟截断墙与 `D/G/A` 双夹缝硬禁令，使 `F2/F3/F4/F5` 在纯白键与黑白混合和弦中均可按三维几何间隙连续进入白键上部。
2. **根除解剖学病态代偿手型**：在全域消除鹅颈反折（`MCP/PIP` 强屈 + `DIP` 过伸）与鹰爪钩指（`MCP < 0` 反弓 + `PIP > 72 deg` 死钩），激活指与悬空被动指由同一组协同方程导出。
3. **收敛轨迹规划复杂度并压降动态违规**：用配点轨迹 QP 与闭环速度阻尼屏障替代手工相位分支，消除跨手硬锁高导致的 `missing-contact` 并大幅压降过渡期 `EXTRA_KEY`。
4. **反膨胀干净替换**：不引入 `v1/v2` 运行时双引擎开关，删除过时的规则补丁死代码，同时保持现有 82 项物理回归测试与 `ulnar_flex = None` 对 `(1.0, 1.0)` 的比特级等价不变量。

**非目标（Non-goals，显式保持不变）：**
1. **不修改 `Key Contact v1` 通信契约**：[`src/handSim/protocol.ts`](../src/handSim/protocol.ts) 与 [`services/hand_physics/app/protocol.py`](../services/hand_physics/app/protocol.py) 中的 `HAND_SIM_PROTOCOL_VERSION = 1`、28-DoF 关节顺序 `M_HAND_JOINT_NAMES`、骨骼长度与 `M_HAND_PAD_RADIUS_MM` 协议常量保持冻结。
2. **不改动前端渲染管线与 GLB 蒙皮网格**：浏览器端 Three.js 正交顶视透明叠层（`ThreeHandOverlay`）与 2D SVG 88 键键盘（`UnifiedPiano88.tsx`）零改动。
3. **本周期不重训或替换线上 V4.5 指法模型权重**：[`python/fingering_v2/mujoco_physics_atlas.npz`](../python/fingering_v2/mujoco_physics_atlas.npz) 的重烘焙与指法序列评估留作物理后端验收通过后的独立单因素消融实验。

### 2.2 核心术语定义

- **白键上走廊（Upper corridor）**：白键位于黑键前沿线 `y = -117.5mm` 至琴盖前缘 `y = -19.58mm` 之间的窄柄区域（对应 MJCF 中的 `rear_geom`）。
- **鹅颈反折（Swan-neck / Z-fold）**：激活指指尖落于自身掌指关节（MCP）后方（`tip_y - pp_y < -10mm`），伴随 `mcp_flex > 60 deg`、`pip_flex > 45 deg` 且 `dip_flex < 0 deg` 反向过伸的折叠畸形。
- **鹰爪钩指（Intrinsic-minus claw）**：掌指关节背伸反弓（`mcp_flex < -5 deg`）同时近端指间关节剧烈屈曲（`pip_flex > 72 deg`）的代偿姿态。
- **自然手拱投影初值（Natural-arch FK seed）**：手腕置于当前音组几何中心、手指保持解剖静息微曲拱形时，由正向运动学求出的各指尖坐标向目标琴键 L/T 合法多边形做最近点投影所得的初始触点 `(c_x0, c_y0)`。

---

## 3. 现状实测基线与机制级根因（Grounding）

表 1 汇总了基于代码库基线（锚定提交 `ab04682` 及当前 `.venv-physics` MuJoCo 4.2.0 实测探针）核实的物理事实，用以区分「已验证现状」与 ch. 4 的「拟建方案」。

| 编号 | 已核实事实与实测数字 | 代码与资产溯源 |
| :--- | :--- | :--- |
| **F1** | Blender 视觉黑键网格采用顶宽收窄系数 `0.86`（`11.87mm`）与前端 `5mm` 斜切，但 MJCF 导出器直接按底宽 `13.80mm` 生成直立 `box` 碰撞体，使 `G4/A4` 黑键间净缝缩至 `11.67mm`（可用半径 `5.84mm`），`D4` 缩至 `13.08mm`（可用半径 `6.54mm`）。 | [`build_m_hand_blend.py`](../services/hand_physics/blender_tools/build_m_hand_blend.py#L378-L386), [`export_assets.py`](../services/hand_physics/blender_tools/export_assets.py#L427-L437) |
| **F2** | 指节碰撞体为各向同性正圆胶囊：`F3` 的 `dp/mp/pp` 直径达 `13.60/14.55/15.37mm`，`F4` 达 `12.80/13.70/14.46mm`，在刚体几何上无法进入 `11.67mm` 的 `G/A` 夹缝。 | [`build_m_hand_blend.py`](../services/hand_physics/blender_tools/build_m_hand_blend.py#L791-L804), [`piano_hands_m.xml`](../services/hand_physics/assets/piano_hands_m.xml#L636-L642) |
| **F3** | `_build_key_surface_region` 对全部 7 个白键施加 `y_hi = -117.5 - r_m - 9.5`（约 `-133.5mm`）；`_build_upper_corridor_region` 封禁 `D/G/A` 与 `F1`，并将平齐白键缝计入侧壁，导致单八度 35 种 `(指, 白键)` 组合中 `F3` 可用率为 `0/7`，`F2` 仅 `2/7`（`C/E`），`F4` 仅 `4/7`（`C/E/F/B`）。 | [`controller.py`](../services/hand_physics/app/controller.py#L372-L389), [`controller.py`](../services/hand_physics/app/controller.py#L477-L559) |
| **F4** | `Stage 1b` 仅在 `has_black=True` 时事后触发且采取全有或全无重解：纯白键 `RH C4(1)-E4(2)-G4(3)-C5(5)` 中 `F3` 被锁在 `-133.8mm` 弯出 `mcp=-13.7 deg, pip=+77.6 deg` 鹰爪手型；混合四音 `RH Bb4(1)-D5(2)-F5(4)-Bb5(5)` 中 `F4` 以 `y=-138.5mm, mcp=51.7 deg, pip=77.8 deg` 绕过触发条件，未进入 `F5` 上走廊。 | [`controller.py`](../services/hand_physics/app/controller.py#L1700-L1791) |
| **F5** | 指关节正则项为独立对角阵 `w_reg = 0.008`，无 `DIP-PIP` 肌腱耦合；仅约束末节高度差 `d_cur[2] - p_cur[2] >= min_arch_dz` 时，求解器在 `RH Bb4(1)-G5(4)` 上产出 `mcp=+69.4 deg, pip=+61.5 deg, dip=-2.3 deg`（`dip/pip = -0.04`）的鹅颈反折解。 | [`controller.py`](../services/hand_physics/app/controller.py#L833-L845), [`controller.py`](../services/hand_physics/app/controller.py#L1266-L1273) |
| **F6** | `planner.py` 将预测腕深硬编码为 `0.224m`（含黑键）或 `0.258m`（纯白键），并在持音相邻时以 `wrist_prior_xy_weight = 45~320` 同权锁死 `wrist_tx` 与 `wrist_ty`（较默认 `0.08` 放大 `560~4000` 倍）。 | [`planner.py`](../services/hand_physics/app/planner.py#L324-L336), [`planner.py`](../services/hand_physics/app/planner.py#L468-L484) |
| **F7** | 子求解器（`solve_held_transition`、`solve_substitution_bridge`、`_solve_layered_posture_pack`）均只使用前垫盒；跨手分层硬锁 `target_z = 102~112mm` 导致 `LH(F2->G#4)` 指尖最低仅达 `z = 5.74mm`（压底需 `10.60mm` 触点中心），产生 `missing-contact`。 | [`controller.py`](../services/hand_physics/app/controller.py#L1937-L2044), [`planner.py`](../services/hand_physics/app/planner.py#L658-L753) |
| **F8** | MuJoCo 4.2.0 原生支持 8 顶点凸棱台 `mesh` 与各向异性 `ellipsoid` 间的精确 GJK/EPA 有向距离及最近点线段查询（`mujoco.mj_geomDistance`），本机单次调用实测耗时 `2.99 us`；当前 3.0 秒双音轨窗口总仿真耗时 `974.7 ms`（`3.1x` 实时）。 | 本机 `.venv-physics` 基准实测 |

---

## 4. 四层通用化架构设计

### 4.1 L1 几何与软接触层：真琴锥台黑键与各向异性椭球指节

L1 在单源资产生成器中恢复真实三角钢琴的三维垂直锥度与手指横向扁平解剖截面，从物理几何上解除双黑键夹缝死锁，同时严守 2D SVG 顶视对齐与协议常量不变量。

1. **黑键 8 顶点凸棱台碰撞体（Tapered convex frustum）**：
   - 在 [`build_m_hand_blend.py`](../services/hand_physics/blender_tools/build_m_hand_blend.py) 与 [`export_assets.py`](../services/hand_physics/blender_tools/export_assets.py) 中，黑键底面（`z = 0mm`）半宽保持 `hw_bot = 6.90mm`（全宽 `13.80mm`，前端 `y = -117.5mm`），严格对齐前端 2D SVG 黑键投影外框与白键 `rear_geom` 切槽，确保 88 键静态零穿插。
   - 黑键顶面（`z = +12.0mm`）半宽收窄至真琴规范 `hw_top = 5.30mm`（顶面全宽 `10.60mm`），前端向琴盖方向斜切 `6.0mm`（顶面前沿 `y = -111.5mm`），在 MJCF 中导出为共享或按类复用的 8 顶点凸 `mesh` 碰撞体，`key_{midi}_front` 站点坐标保持不变。
   - 几何增益：当白键被压下（`z = -10mm`）时，穿行于 `z = +4 ~ +12mm` 区间的指节在 `G/A` 键上获得的净走廊宽度从 `11.67mm` 提升至 **`14.2 ~ 14.9mm`**，`D` 键提升至 **`15.6 ~ 16.3mm`**。
2. **各向异性指节椭球与渐进软指腹（Anisotropic phalanx colliders）**：
   - 协议常量 `M_HAND_PAD_RADIUS_MM`（`{1: 8.0, 2: 6.6, 3: 6.8, 4: 6.4, 5: 5.7}`）继续作为指腹背腹向（Z 轴法向）接触厚度半径 $r_z$，保证 `contact_z` 计算与 `hand-manifest.json` 校验零漂移。
   - 将 `f2..f5` 的远端与中节碰撞体（`dp_col`, `mp_col`）在 MJCF 中升级为横向扁化胶囊或超椭球/椭球组合：横向半宽取 $r_x = 0.84\, r_z$（例如 `F3 dp` 横向全宽由 `13.60mm` 降至 `11.42mm`，`F4 dp` 由 `12.80mm` 降至 `10.75mm`），并配置渐进阻抗 `solimp = "0.82 0.97 0.0015 0.5 2"` 模拟 `1.0 ~ 1.5mm` 指腹软组织受压顺应变形。

> **Why & What - 单源锥台黑键与扁平指节碰撞体**
>
> **What:** 在单源 Blender 至 MJCF 导出管线中将黑键碰撞体改为底宽 `13.8mm`、顶宽 `10.6mm` 的 8 顶点凸棱台 `mesh`，并将 `f2..f5` 远中节碰撞体横向收窄 `16%` 搭配渐进软接触阻抗。
>
> **Why:** 真人能在 `G/A` 双黑键间自然落指，靠的正是黑键上窄下宽的梯形截面与手指横向窄于腹背向的解剖形态。不修正这 `3.2mm` 的三维间隙误差，任何上层算法都只能在“禁入夹缝反折”与“允许穿模误触黑键”之间二选一。该选择本身不解决非凸拐角寻优问题（由 ch. 4.2 解决）。
>
> **Alternatives considered:**
> - *保持现有 `piano_hands_m.xml` 直立 `13.8mm` 方盒不动，仅在 IK 中关闭黑键侧壁排斥：* 最强理由是零资产重导出成本且 `test_assets_and_mjcf.py` 无需适配 `mesh` 类型。但动力学仿真步（`mj_step`）仍使用 MJCF 真实几何，直径 `13.6mm` 的 `F3` 进入 `11.67mm` 夹缝会在物理步中直接把两侧黑键挤下触发 `extra-key`，因此不可行。
> - *仅修改 `export_assets.py` 而不更新 `m-hand.blend`：* 虽省去 headless Blender 构建步骤，但破坏了 ADR 0006 确立的“`m-hand.blend` 为唯一几何真源”不变量。
>
> **Fallback:** 若椭球碰撞体在极端掠射角下出现接触点抖动，可退回横向半径 `0.84 * r_z` 的细胶囊加指腹偏心接触球（双原语组合，仍为原生解析 GJK 原语）。

---

### 4.2 L2 统一连续接触流形层：自然手拱初值 + 连续 L/T 包络 + 原生三维距离屏障

L2 彻底废除 `_build_key_surface_region`、`_build_upper_corridor_region` 与 `Stage 1b` 的二盒割裂架构，对所有 88 键、所有子求解器统一采用**单阶段连续流形 SQP**。

1. **单一连续键面参数域 $\mathcal{S}_k$**：
   - 任意琴键 $k$ 的合法触点 $(c_x, c_y)$ 定义在完整纵向区间 $y \in [y_{\text{front},k}, y_{\text{rear},k}]$ 上（白键 `[-155.0, -35.0]mm`，黑键 `[-109.5, -35.0]mm`），彻底取消 `-133.5mm` 前垫封顶线。
   - 白键左右边界表示为关于 $y$ 的 $C^1$ 光滑过渡包络（过渡中心位于 $y_{\text{cut}} = -117.5\text{mm}$，平滑尺度 $\delta = 2.5\text{mm}$，$s(y) = \sigma((y - y_{\text{cut}})/\delta)$）：
     $$x_L(y) = (1 - s(y))\,x_{L,\text{front}} + s(y)\,x_{L,\text{rear}}, \quad x_R(y) = (1 - s(y))\,x_{R,\text{front}} + s(y)\,x_{R,\text{rear}}$$
     其中 $x_{L,\text{rear}}, x_{R,\text{rear}}$ 仅取本键 `rear_geom` 自身的物理边缘内缩 `1.2mm` 防滑裕量（相邻平齐白键在 $z > 0$ 无侧壁，不再按整颗指腹半径重复扣减）。
   - 在每次 SQP 迭代 $(q^{(t)}, c^{(t)})$ 中，将上述光滑包络围绕 $c_y^{(t)}$ 一阶泰勒展开为两条标准线性不等式并入 OSQP 约束矩阵 $A_{\text{ineq}}$：
     $$x_L(c_y^{(t)}) + x_L'(c_y^{(t)})\,\Delta c_y - \Delta c_x \le c_x^{(t)}, \quad \Delta c_x - x_R'(c_y^{(t)})\,\Delta c_y \le x_R(c_y^{(t)}) - c_x^{(t)}$$
2. **自然手拱正向运动学投影初值（Natural-arch FK projection seed）**：
   - 非凸 L/T 键面在 $y = -117.5\text{mm}$ 存在几何鞍点：若白键触点固定从 `y = -143mm` 出发且横向偏离走廊中心，黑键前壁的距离梯度指向 `-Y`，会将触点推离走廊入口。
   - 通用解法：求解前先将手腕置于音组加权几何中心（由各指解剖自然弧长偏移 $(\Delta x_f^{\text{rest}}, \Delta y_f^{\text{rest}})$ 最小二乘解出 $(w_{x0}, w_{y0})$，无需 `has_black` 分支），代入静息自然微曲手拱 $\bar{q}_{\text{arch}}$ 执行一次 `mj_kinematics`，将得到的各指尖世界坐标 $(p_{x,f}^0, p_{y,f}^0)$ 欧氏投影至目标键 L/T 合法域 $\Pi_{\mathcal{S}_k}(p_f^0)$ 作为 $(c_x^{(0)}, c_y^{(0)})$。
   - 机制效果：当 `F1` 按黑键 `Bb4`（$y \approx -102\text{mm}$）时，长指 `F4` 的自然手拱 FK 初值天然落在 $y \approx -84\text{mm}$，投影后直接位于 `G5` 上走廊中心线内，**单次连续 SQP 即可全局收敛**，无需枚举盒组合。
3. **基于 `mj_geomDistance` 的三维配置空间碰撞屏障（CBF Inequalities）**：
   - 在每步 SQP 迭代中，对「激活指 `dp_col / mp_col` 对相邻黑键凸棱台」、「悬空指碰撞体对下方黑/白键顶面」以及「相邻手指碰撞体对」调用 `mujoco.mj_geomDistance`（截断距离 `distmax = 0.025m`）。
   - 对所有 $d_{a,b}(q^{(t)}) < 0.015\text{m}$ 的活跃几何对，由返回的最近点对 `fromto[0:6]` 计算精确接触法向 $\mathbf{n}_{a,b}$ 与相对雅可比 $\mathbf{J}_{a,b} = \mathbf{n}_{a,b}^T (\mathbf{J}_b - \mathbf{J}_a)$，向 OSQP 注入带软松弛变量 $\xi \ge 0$（高权重惩罚防极端初值无解）的线性控制屏障约束：
     $$d_{a,b}(q^{(t)}) + \mathbf{J}_{a,b}\,\Delta q + \xi_{a,b} \ge d_{\text{safe}}$$
   - 彻底移除手写的 `prox_alpha` 末节抬高启发式与单侧排斥势能，斜向八度伸入夹缝时能进多深完全由三维实体胶囊与锥面黑键的真实几何间隙连续决定。
4. **全入口统一收口**：
   - `get_posture_pack`、`solve_held_transition`、`solve_substitution_bridge` 与跨手姿势求解全部调用同一带 $\mathcal{S}_k$ 流形与距离屏障的 `solve_manifold_ik`，消除保持音中途被拽出上走廊的跳变。

> **Why & What - 自然手拱初值引导的单阶段连续 L/T 流形 SQP**
>
> **What:** 用光滑 $x \in [x_L(y), x_R(y)]$ 线性化包络与 `mj_geomDistance` 屏障不等式统一表示全键面，并以自然手拱 FK 在 L/T 键面上的几何投影作为唯一连续 SQP 初值。
>
> **Why:** 离散前/后双盒切换无论怎么调触发阈值，都会在边界附近产生姿态跳变与组合爆炸；而自然手拱投影利用手掌固有指长差（`F3` 比 `F1` 长 `24mm`）直接将需要进上走廊的手指初始化在鞍点内侧，单次求解即可覆盖纯白键、混合双音与多音八度。该机制不提供关节内部的生理自然度分布（由 ch. 4.3 负责）。
>
> **Alternatives considered:**
> - *混合整数二次规划（MIQP）显式分支前盒与后盒：* 最强理由是每个子问题均为严格凸盒约束，理论上可搜出全局最优盒分配。但五指和弦至多有 $2^5 = 32$ 个分支，会使流式窗口规划延迟膨胀一个数量级，且在 $y = -117.5\text{mm}$ 切缝处仍无法安放跨缝触点。
> - *纯软罚函数无约束优化：* 虽省去不等式矩阵组装，但罚权重过小会刮碰黑键触发 `extra-key`，过大则导致 Hessian 病态与 SQP 步长震荡。
>
> **Fallback:** 若极端反常交叉指法下自然手拱投影落在走廊外侧而存在更优内侧盆地，仅在收敛后检测到激活指残余应变能超过阈值（$E_{\text{bio}} > E_{\text{high}}$）时补跑一次走廊中心种子并取能量更低解（最多 2 次，无规则分类）。

---

### 4.3 L3 生物力学协同与准静态力平衡层

L3 用具备解剖学与力学意义的**非对角协同精度矩阵 $\mathbf{K}_{\text{bio}}$ + 各向异性腕导纳 + 琴键杠杆力矩平衡**，一次性替换 `controller.py` 中所有防反折阈值与悬空指姿态分类树。

1. **解析肌腱与跨指拉普拉斯协同精度矩阵 $\mathbf{K}_{\text{bio}}$**：
   将关节正则代价写为统一马氏二次型 $\frac{1}{2}(q - \bar{q}_{\text{arch}})^T \mathbf{K}_{\text{bio}}(u)\,(q - \bar{q}_{\text{arch}})$，其中 $\mathbf{K}_{\text{bio}}(u) = \mathbf{K}_{\text{intra}} + \mathbf{K}_{\text{inter}} + \mathbf{K}_{\text{ulnar}}(u)$：
   - **指内屈肌腱与虫状肌耦合块 $\mathbf{K}_{\text{intra}}$**：对每根手指 $f \in \{2..5\}$，建模指深屈肌腱（FDP）与斜支持韧带（ORL）的生理联动 $k_{\text{orl}}(\theta_{\text{dip},f} - 0.62\,\theta_{\text{pip},f})^2$，并在 OSQP 线性约束中加入解剖可行锥 $0.25\,\theta_{\text{pip},f} - 0.05 \le \theta_{\text{dip},f} \le 0.85\,\theta_{\text{pip},f} + 0.15$；同时在 $(\theta_{\text{mcp},f}, \theta_{\text{pip},f})$ 之间引入平滑拱形协方差核，抑制「MCP 负反弓 + PIP 急剧弯折」与「MCP 过屈 > 65 deg + PIP 折叠」两类极端代偿。
   - **跨指拉普拉斯调和协同块 $\mathbf{K}_{\text{inter}}$**：在相邻指射线 $(2,3), (3,4), (4,5)$ 的外展角与掌指/近端屈曲角上建立图拉普拉斯平滑项 $\sum_{(a,b)} w_{ab}\|(q_b - \bar{q}_b) - (q_a - \bar{q}_a)\|_D^2$，并在 OSQP 中统一保留相邻射线外展无交叉线性不等式 $q_{\text{abd},f+1} - q_{\text{abd},f} \ge \delta_{\text{min}}$（配合前伸有效投影雅可比门控）。根据高斯马尔可夫随机场性质，当激活指受触键约束固定时，**任意组合的悬空被动指均由精度矩阵的条件期望 $\mathbb{E}[q_{\text{idle}} \mid q_{\text{active}}]$ 加上 ch. 4.2 的键面高度屏障自动唯一确定**，自然呈现均匀扇形展开与微卷悬停，直接删除 `inner_mixed_bridge`、`trailing_ulnar`、`compact_white`、`wide_white_pair` 等手写分支。
   - **个人尺侧耦合增量块 $\mathbf{K}_{\text{ulnar}}(u)$**：严格继承现有 `ulnar_flex = (flex34, flex45)` 参数语义；当 `ulnar_flex` 为 `None` 或 `(1.0, 1.0)` 时，$\mathbf{K}_{\text{ulnar}} \equiv \mathbf{0}$，保证两者比特级完全一致。
   - **可扩展协方差接口**：$\mathbf{K}_{\text{intra}} + \mathbf{K}_{\text{inter}}$ 封装为单一正定稀疏/稠密 `28x28` 矩阵常量与基准向量 $\bar{q}_{\text{arch}}$，未来可直接离线代入真人三维钢琴动作统计精度矩阵而无需改动求解器逻辑。
2. **各向异性手腕导纳（释放矢状轴 In-Out 自由度）**：
   - 废除 `planner.py` 中 `0.224m / 0.258m` 的二值腕深硬编码与同权 XY 锁死。连奏/持音平滑先验改为对角各向异性权重 $\mathbf{\Lambda}_{\text{wrist}} = \text{diag}(\lambda_x, \lambda_y, \lambda_z)$，其中纵向进出权重 $\lambda_y \le 0.15\,\lambda_x$，并放开 `wrist_yaw` 与 `wrist_ty` 的协同调节，让手腕随黑白键几何需求自然前后平移与微旋。
3. **琴键弹簧力矩平衡与前馈驱动（替代经验 `base_od` 表）**：
   - 铰链琴键在触点纵深 $c_y$ 处压至底止点所需的静态法向力为：
     $$f_{\text{key}}(c_y) = \frac{k_{\text{hinge}}\theta_{\max} + \tau_{\text{preload}}}{y_{\text{hinge}} - c_y}$$
   - 在 IK 目标函数中加入关节抗力矩范数代价 $\frac{1}{2}\alpha_\tau \|\mathbf{J}_{c,z}^T f_{\text{key}}(c_y)\|_{\mathbf{W}_\tau}^2$：当手指无需反折即可在下部轻松触键时，短力臂区更高的关节力矩代价会自然将触点稳定在舒适前中段；一旦退到下部会导致指关节折叠应变剧增，生物力学弹性能 $\mathbf{K}_{\text{bio}}$ 则主导手指顺畅推入上走廊。
   - 在 [`apply_hand_impedance_control`](../services/hand_physics/app/controller.py#L2047-L2060) 中，对处于接触按压相的激活指直接叠加雅可比转置前馈力矩 $\tau_{\text{ff}} = \mathbf{J}_c^T [0, 0, -1.25\,f_{\text{key}}(c_y)]^T$，将虚拟运动学穿透统一简化为恒定微顺应余量（`2.0mm`），消除因短力臂压不到底或过度穿透顶翻手腕的现象。

> **Why & What - 解析肌腱-拉普拉斯协同矩阵与琴键反力前馈**
>
> **What:** 用 `28x28` 非对角肌腱-跨指拉普拉斯精度矩阵 $\mathbf{K}_{\text{bio}}$ 统一求解激活指与悬空指姿态，释放手腕 `ty` 导纳，并在控制律中注入杠杆感知的雅可比前馈压键力矩。
>
> **Why:** 鹅颈反折、鹰爪钩指和悬空指乱戳黑键的共同根源，是把紧密联动的人手 20 个指关节当成了彼此独立的自由标量。引入 `DIP-PIP` 肌腱约束和跨指拉普拉斯先验后，不自然的关节角组合在能量曲面上自动位于高势垒区，悬空指姿态作为线性方程组的调和插值解自然涌现。该层不负责音段切换过程中的动态轨迹避障（由 ch. 4.4 负责）。
>
> **Alternatives considered:**
> - *引入外部真人 3D 钢琴数据集（如 Stanford FürElise）拟合神经姿态先验（VAE/扩散模型）：* 最强理由是能捕获更细腻的演奏家风格习惯。但 *FürElise* 基于非商业 MANO 网格参数化，引入外部权重与重定向管线既与 ADR 0006 的纯 Apache-2.0 资产红线冲突，也会显著增加单帧推理开销；解析精度矩阵已能精确表达解剖硬约束并预留了未来的协方差矩阵热替换槽位。
>
> **Fallback:** 若纯雅可比力矩前馈在高速重音击键瞬态初期冲量不足，保留与力臂成反比的轻量刚度补偿项 $\Delta z_{\text{od}} = f_{\text{key}}(c_y) / k_{\text{eff}}$（由物理刚度解析算出，零分类分支）。

---

### 4.4 L4 轨迹规划与闭环安全滤波层

L4 将 [`planner.py`](../services/hand_physics/app/planner.py) 中逾千行的手工相位切片、特殊 MIDI 角度补丁与硬锁高跨手分层，收敛为**规划期少配点无碰样条 QP + 控制期 2ms 解析投影 CBF 防擦键滤波器**。

1. **双手联合几何距离避碰（替代固定 `z_layered = 112mm`）**：
   - 删除 `_solve_layered_posture_pack` 中硬锁 `target_z = 102 ~ 112mm`（权重 `240`）的启发式分层。
   - 当左右手时间重叠且横向接近（$|x_{\text{LH}} - x_{\text{RH}}| < 0.18\text{m}$）时，在双手联合 56-DoF 流形 SQP 中直接启用左右手掌/指胶囊间的 `mj_geomDistance(LH, RH) >= 0.008m` 线性屏障不等式，同时保持各激活指的键底触达约束。求解器会在**确保所有手指压到底的前提下**自动分配最小必要的上下腕高差、前后错位（In-Out stagger）与前臂旋前角，从根源消除跨手 `missing-contact`。
2. **规划期少配点无碰最小加加速度样条 QP（Collocation Trajectory QP）**：
   - 对相邻音段边界 $[t_0, t_1]$（过渡窗口 $\Delta T \in [24, 95]\text{ms}$，由端点关节位移与最大关节速度解析确定），固定首末边值 $(q(t_0), \dot{q}(t_0))$ 与 $(q(t_1), \dot{q}(t_1))$，仅优化 $M = 2 \sim 3$ 个内部配点 $\{q_1, \dots, q_M\}$ 的 $C^2$ 五次/三次样条：
     $$\min_{\{q_1,\dots,q_M\}} \sum_{m=0}^{M} \|q_{m+1} - 2q_m + q_{m-1}\|_{\mathbf{W}_{\text{jerk}}}^2$$
   - 在内部配点上施加三类统一线性几何不等式（围绕首末连线中点做 1 至 2 次 SQP 线性化）：
     1. **释放指廓清**：离开琴键的手指在 $m=1$ 配点处法向高度 $z_{\text{tip}}(q_1) \ge z_{\text{key\_top}} + r_z + h_{\text{clear}}$（同键连击自动确保琴键回弹高度，无需独立 `reset_lead_sec` 特判树）；
     2. **黑键棱线越障**：横跨黑键移动的手指在中间配点满足 `mj_geomDistance(finger, crossed_black_keys) >= 4mm`；
     3. **持音钉住与双手避碰**：跨段持续持音的手指在所有配点保持 $z_{\text{tip}}(q_m) \le z_{\text{press}} + 1.0\text{mm}$，跨手过渡满足双手胶囊距离屏障。
   - 性能预算：每个音段过渡仅求解一个 `56 ~ 84` 维稀疏小 QP（耗时 `< 0.4ms`），1 秒窗口平均 5 至 8 次过渡总计 `< 3.5ms`。
3. **控制期 2ms 轻量投影 CBF 防刮擦安全滤波器（Closed-loop Anti-Scrape Filter）**：
   - 在 `apply_controls`（每 `2ms` 物理子步）中，从样条读取名义期望 $(q_{\text{des}}, \dot{q}_{\text{des}})$ 后，仅对**当前非目标且非刚释放宽限期内琴键**检测指尖/远端椭球距离 $d_j(q_{\text{cur}})$。
   - 仅当存在 $d_j < 5.0\text{mm}$ 的近距潜在误触键（绝大多数子步活跃约束数 $k = 0$，开销为零；过渡近距时通常 $k \in \{1, 2\}$）时，执行一次解析低秩正交投影修正期望速度与位置增量（无需在 2ms 循环内构造 Python OSQP 对象）：
     $$\dot{q}_{\text{safe}} = \dot{q}_{\text{des}} + \mathbf{W}^{-1}\mathbf{J}_{\mathcal{A}}^T \left(\mathbf{J}_{\mathcal{A}}\mathbf{W}^{-1}\mathbf{J}_{\mathcal{A}}^T + \lambda\mathbf{I}\right)^{-1} \max\!\left(\mathbf{0},\; -\alpha\,\mathbf{d}_{\mathcal{A}} - \mathbf{J}_{\mathcal{A}}\dot{q}_{\text{des}}\right)$$
   - 单次活跃投影仅涉及 `k <= 4` 阶小矩阵求逆（纯 NumPy 耗时 `< 15 us`），在动力学阻尼滞后或大跳惯性超调时刚性抬升掠过键面的指尖，闭环阻断 `EXTRA_KEY`。

> **Why & What - 规划期少配点样条加 2ms 解析投影 CBF 滤波**
>
> **What:** 规划期用 2 至 3 个内部配点的最小加加速度无碰样条生成 $C^2$ 参考轨迹，控制期在 2ms 子步上用低秩解析 CBF 投影对非目标琴键施加单侧法向速度阻尼。
>
> **Why:** 纯靠规划期开环轨迹无法抵消 MuJoCo 刚体惯性与 PD 相位滞后带来的动态擦键；反之若在全部 500 个 2ms 子步上完全依赖在线微分 QP 寻路，既缺乏跨越黑键的前瞻抬指高度（易在狭窄夹缝陷入死锁），又会让 Python 求解器调用开销击穿 `3x` 实时流式预算。双层分工同时兼顾了前瞻越障、动态防擦键与低延迟。该设计不建模手臂肩肘近端惯性甩动（当前模型根节点为前臂平动与旋转）。
>
> **Alternatives considered:**
> - *在线滚动时域接触隐式 MPC（如 MJPC）：* 最强理由是能直接在动力学层联合优化冲击力与轨迹。但在双 28-DoF 手加 88 键接触场景下，Python/CPU 端无法达到 `>= 2.8x` 实时流式窗口吞吐，不适合小型桌面硬件（如 Mac Mini）本地运行。
> - *保留现有 `planner.py` 相位分支仅外挂 CBF 滤波器：* 虽能减少部分擦键，但无法消除千行特判状态机之间的边界跳变与维护负担。
>
> **Fallback:** 若极高速十六分音符轮指（段长 `< 45ms`）无足够时间容纳 3 配点窗口，配点器自动按段长连续退化为 $M = 1$ 单中点抬升抛物线样条，仍走同一套廓清约束方程。

---

## 5. 收益、代价与残余风险

### 5.1 收益与代价（Benefits and Costs）

**收益：**
- **几何与姿态真实度**：全琴 7 个白键（含 `D/G/A` 双夹缝）对 `F2/F3/F4/F5` 连续开放，彻底消除纯白键鹰爪手与混合和弦鹅颈反折。
- **代码大幅瘦身与可维护性**：预计从 [`controller.py`](../services/hand_physics/app/controller.py) 与 [`planner.py`](../services/hand_physics/app/planner.py) 净删减 `600 ~ 900` 行启发式规则分支与硬编码 MIDI 补丁，所有子求解器收口至单一连续流形模型。
- **动态可靠性**：跨手段落按真实三维几何按需分层，避免悬空漏键；闭环 CBF 阻断过渡擦键。

**代价（必须承担的工程成本）：**
- **单次 IK 几何查询开销增加**：引入 `mj_geomDistance` 后，单次姿态求解增加约 `60 ~ 150 us` C 层距离计算（可通过 `get_posture_pack` LRU 缓存与 `distmax = 25mm` 空间包围盒预筛控制在流式预算内）。
- **单源资产需重编译落盘**：需通过 `/usr/bin/blender --background` 重新运行单源构建与导出脚本，更新 `assets/hands/m-hand.blend` 与 `services/hand_physics/assets/piano_hands_m.xml`，并同步更新 `test_assets_and_mjcf.py` 中假设黑键必为 `mjGEOM_BOX` 的几何类型断言。
- **放弃局部“打补丁修单音”的快捷方式**：重构后若某小节姿态不理想，开发者不能再写 `if notes == [...]` 硬调角度，必须通过调整连续流形边界、物理阻抗或 $\mathbf{K}_{\text{bio}}$ 协方差权重并在全基准集上回归验证。

### 5.2 残余风险与禁忌事项（Residual risks and what not to do）

1. **风险：窄夹缝内物理摩擦自锁（Wedge jamming）**
   - 当手指斜向压入 `G/A` 锥台夹缝底部时，若黑键侧壁摩擦系数过高（当前 `friction = 0.45`），侧向擦碰可能产生向下分力连带拉动相邻黑键。
   - **缓解措施**：黑键锥台侧壁采用各向异性或低侧擦摩擦配置（或保持键顶接触面高摩擦、利用 L2 的 `d_safe = 0.6mm` 距离屏障使稳态按压零侧壁接触），并用 `test_real_fingerpad_contact_depresses_c4_without_neighbor_cross_talk` 同构测试覆盖 `D4/G4/A4` 上走廊按压。
2. **禁忌事项（What NOT to do）**：
   - **严禁**在 L2/L3/L4 中重新引入按具体音高集合（MIDI 编号）、具体音符数量（如 `len(notes) >= 3`）或 `has_black` 布尔开关硬切接触域的分支。
   - **严禁**破坏 `ulnar_flex = None` 与 `ulnar_flex = (1.0, 1.0)` 的比特级输出一致性（`np.array_equal`）。
   - **严禁**擅自终止宿主机上已运行的开发服务进程（如线上 `:8179` 物理后端），测试与基准评估一律通过独立进程或 `TestClient` 执行。

---

## 6. 分步实施清单与量化验收门禁

### 6.1 模块级实施清单

1. **任务 A（L1 单源锥台黑键与各向异性指节导出）**
   - **修改文件**：[`services/hand_physics/blender_tools/build_m_hand_blend.py`](../services/hand_physics/blender_tools/build_m_hand_blend.py)、[`services/hand_physics/blender_tools/export_assets.py`](../services/hand_physics/blender_tools/export_assets.py)、[`services/hand_physics/assets/piano_hands_m.xml`](../services/hand_physics/assets/piano_hands_m.xml)、[`services/hand_physics/tests/test_assets_and_mjcf.py`](../services/hand_physics/tests/test_assets_and_mjcf.py)。
   - **具体变更**：黑键碰撞体改为底宽 `13.8mm`、顶宽 `10.6mm`、前斜切 `6.0mm` 的 8 顶点凸棱台 `mesh`；`f2..f5` 的 `dp_col / mp_col` 横向半径收窄至 `0.84 * r_z` 并更新渐进 `solimp`；保留骨骼、GLB 顶点与 `hand-manifest.json` 协议字段不变；更新资产测试中的黑键包络与无穿插校验以支持凸 `mesh`，新增 `D4/G4/A4` 上走廊压键零串扰测试。
   - **验证命令**：`blender --background --python services/hand_physics/blender_tools/build_m_hand_blend.py && blender --background assets/hands/m-hand.blend --python services/hand_physics/blender_tools/export_assets.py && .venv-physics/bin/pytest services/hand_physics/tests/test_assets_and_mjcf.py -q`

2. **任务 B（L2 + L3 统一连续流形与肌腱协同 IK 求解器）**
   - **修改文件**：[`services/hand_physics/app/controller.py`](../services/hand_physics/app/controller.py)、[`services/hand_physics/tests/test_biomechanics_and_validator.py`](../services/hand_physics/tests/test_biomechanics_and_validator.py)、[`services/hand_physics/tests/test_ulnar_strain.py`](../services/hand_physics/tests/test_ulnar_strain.py)。
   - **具体变更**：实现光滑 L/T 键面包络 $x_L(y) \le c_x \le x_R(y)$、自然手拱 FK 投影初值、`mj_geomDistance` 线性屏障不等式、`28x28` 肌腱-拉普拉斯协同精度矩阵 $\mathbf{K}_{\text{bio}}$、各向异性腕导纳与 `apply_hand_impedance_control` 琴键杠杆反力前馈；统一 `get_posture_pack`、`solve_held_transition` 与 `solve_substitution_bridge` 入口；彻底删除 `_build_upper_corridor_region`、`Stage 1b` 及悬空指分类规则树。
   - **验证命令**：`.venv-physics/bin/pytest services/hand_physics/tests/test_biomechanics_and_validator.py services/hand_physics/tests/test_ulnar_strain.py -q`

3. **任务 C（L4 少配点无碰样条、双手几何避碰与 2ms 投影 CBF 滤波）**
   - **修改文件**：[`services/hand_physics/app/planner.py`](../services/hand_physics/app/planner.py)、[`services/hand_physics/tests/test_articulations.py`](../services/hand_physics/tests/test_articulations.py)、[`services/hand_physics/tests/test_spec_7_5.py`](../services/hand_physics/tests/test_spec_7_5.py)。
   - **具体变更**：用双手联合 `mj_geomDistance(LH, RH)` 避碰替换硬锁 `target_z = 102~112mm` 的 `_solve_layered_posture_pack`；用 2 至 3 内部配点无碰最小加加速度样条替换手工过渡相位分支并删除 `_apply_posture_refinements` 硬编码 MIDI 补丁；在 `apply_controls` 中接入 2ms 低秩投影 CBF 非目标键防刮擦滤波器。
   - **验证命令**：`.venv-physics/bin/pytest services/hand_physics/tests/ -q && npm test`

4. **任务 D（四曲联合基准审计与同基准消融报告）**
   - **评估对象**：
     1. [`test-corpus/05-realworld-wuchang.musicxml`](../test-corpus/05-realworld-wuchang.musicxml)（`wuchang_benchmark.py` 全曲物理步验证）；
     2. `uploaded-scores/Kaze Ni Fukarete.musicxml`（`standard` 与 `beginner (0.2, 0.3)` 双档全曲 362 步手型畸变与擦键审计）；
     3. `uploaded-scores/zuiweida.mxl`（高频跨手分层触键准时率与 `VAL_FAIL` 审计）；
     4. `uploaded-scores/liszt-s141-la-campanella.mxl`（双八度大跳与高速同音轮指压力基准）。
   - **验证命令**：`.venv-physics/bin/python -m services.hand_physics.benchmarks.wuchang_benchmark` 及四曲统一审计脚本。

### 6.2 准入与交付硬门禁（Acceptance Criteria）

实施完成合入前，必须同时满足以下 6 条可独立复验的量化门禁：

1. **单元与契约回归全绿**：`services/hand_physics/tests/` 现有 82 项（及新增上走廊/协同测试）100% 通过，前端 `npm test`（Vitest）100% 通过；GLB 与 MJCF 正向运动学对齐误差 `<= 0.05mm`；`ulnar_flex = None` 与 `(1.0, 1.0)` 输出严格 `np.array_equal`。
2. **上走廊全域解锁**：在 `C, D, E, F, G, A, B` 全部 7 个白键上，当 `F1` 按相邻黑键构成六度/七度/八度混合双音及三/四音和弦时，`F2/F3/F4` 均能无碰撞进入 `y > -117.5mm` 上走廊或锥面喉部，相邻黑键误压深度 `< 0.5mm`。
3. **零鹅颈反折与零鹰爪钩指**：在四曲基准全部有效击键帧上，满足激活指鹅颈反折帧数 `= 0`（无 `mcp_flex > 65 deg` 且 `dip_flex < -1 deg`），纯白键与混合和弦鹰爪钩指帧数 `= 0`（无 `mcp_flex < -5 deg` 且 `pip_flex > 72 deg`），`IDLE_STAB = 0`，`FINGER_CROSS = 0`。
4. **跨手与真实曲目通过率提升**：`wuchang_benchmark` `pass_rate_pct` 不低于现有基线且 `missing_contact_steps` 下降；`Kaze Ni Fukarete`（`standard` 与 `beginner`）及 `zuiweida` 跨手段落的 `VAL_FAIL` 与 `EXTRA_KEY` 步数较提交 `ab04682` 基线显著下降（其中跨手高腕悬空导致的 `missing-contact` 归零，`Kaze Ni Fukarete` `EXTRA_KEY` 压降 `>= 60%`）。
5. **实时流式性能门禁**：在单核 CPU 上，1.0 秒标准双音轨流式窗口冷启动仿真耗时 `<= 350ms`（实时倍率 `>= 2.8x`）。
6. **反膨胀代码卫生**：`controller.py` 与 `planner.py` 中不存在任何硬编码 MIDI 音高元组特判，不存在 `Stage 1b` 事后重解分支与 `v1/v2` 兼容开关。

---

## 7. 待决问题（Open Questions）

当前设计树核心分支均已对齐，仅留一项后置衔接决策在物理后端验收通过后触发：

- **OQ-1（物理图谱重烘焙时机，负责人：指法模型维护者）**：待 ch. 6.2 全部 6 项物理门禁达标后，是否在独立分支将 [`python/fingering_v2/build_physics_atlas.py`](../python/fingering_v2/build_physics_atlas.py) 切换至新 `solve_manifold_ik` 重烘焙 `mujoco_physics_atlas(_ulnar).npz`，并在 `test_v2` 留出集上做同种子单因素指法准确率消融。

---

*本文档 ch. 3 所列基线数据与代码定位均为基于当前仓库与 MuJoCo 4.2.0 实测的已验证事实；ch. 4 至 ch. 6 为经设计访谈确认的通用化重构规格，确认无误后即可按 ch. 6.1 顺序进入实施与消融验证。*
