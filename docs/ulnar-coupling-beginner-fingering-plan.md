# 面向初学者 3–4 / 4–5 尺侧肌腱粘连的自适应指法优化方案

- **状态**：`draft / design-agreed (rev.2 — 已融合评审补丁与代码级适配)`
- **日期**：`2026-12-29`
- **关联范围**：`src/domain/`、`src/solver/`、`src/prior/`、`src/musicxml/`、`src/practice/`、`src/components/`、`src/handSim/`、`src/persistence/`、`services/hand_physics/`、`python/fingering_v2/`
- **向后兼容不变量**：当 `flex34 = 1.0, flex45 = 1.0`（`standard` 档位）或缺省 `ulnarByHand` 时，所有新增护栏势能、风险温度调制、二阶尺侧状态分裂与扩束系数均严格退化为零值/单位元，输出指法与现行版本逐音一致。

---

## 1. 问题背景与代码根因定位

### 1.1 生理与教学痛点

现有钢琴指法模型（包括 V4.0 3D-MuJoCo 物理增强模型与内置浏览器轻量模型）在古典与专业谱例上匹配率较高，但初学者普遍面临一个与“整体手掌大小”正交的解剖痛点：

- 人手尺侧（尤其是 **3–4 指**，以及同属伸肌腱间结合 *juncturae tendinum* 链条的 **4–5 指**）天然存在指蹼筋膜偏紧与伸肌腱联动耦合。
- 许多成人初学者整体手掌并不小（1–5 仍可轻松触及八度），但 3–4 / 4–5 未经长期独立性训练时，在面对**横向大跨度（含逆指长弧度的黑白键深度剪力）**、**一指持音另一指独立抬落**以及**高速 3–4 / 4–5 交替颤音或分解和弦**时，极易产生手背拉扯、手腕尺偏代偿僵硬、相邻键连带误触或提前松键（`Early Release`）。

### 1.2 现有代码根因定位（共 5 处）

1. **训练语料偏向专业演奏与独立性训练导向**（[`docs/fingering/training-data.md`](fingering/training-data.md)）
   - 语料主要来自 Mutopia、RANOTE（车尔尼、拜厄、哈农）与 PDMX 古典谱，其中印刷指法要么假设已具备成熟演奏者的 3–4–5 独立性，要么（如车尔尼/哈农）本身就是为了**刻意锻炼 3–4 拉伸与独立抬指**而编写。
2. **手型跨度缩放为全局等比，无法解耦“手大但 3–4/4–5 未开”**（[`src/solver/keyboard.ts`](../src/solver/keyboard.ts)、[`src/domain/types.ts`](../src/domain/types.ts)）
   - 当前 `HandSpanProfile` 仅有 `preset: "S" | "M" | "L"`，所有指对统一乘以 `0.82 / 1.0 / 1.18`。选 `S` 会连带过度压缩 1–5、1–3 等正常跨度；选 `M` 时 `BASE_MAX_SPAN["3,4"] = 2.4`、`BASE_MAX_SPAN["4,5"] = 2.6`（近大三度/四度），对初学者偏宽。
3. **远程结构化神经先验会压缩人体工学惩罚**（[`src/prior/remoteService.ts`](../src/prior/remoteService.ts)、[`src/solver/solveFingering.ts`](../src/solver/solveFingering.ts)）
   - `remoteService.ts` 默认 `structuredWeights.ergonomic = 0.4`。在 `solveFingering.ts` 的 `jointCost` 与 `computeAnchorLookahead` 中，只要未触发 `hasUnreachableSpan`，常规人体工学惩罚均被乘以 `0.4`，导致专业神经模型高置信度的 `3-4` / `4-5` unary 与 5×5 transition logits 轻易压过前端软约束。
4. **前端三层搜索（反向 DP / A* / Beam）均为一阶状态，缺乏二阶尺侧振荡感知**（[`src/solver/solveFingering.ts`](../src/solver/solveFingering.ts)、[`src/solver/costModel.ts`](../src/solver/costModel.ts)）
   - 当前无持音乐段走一阶精确反向 DP（`traceUnheldPath`），有持音乐段走一阶可采纳 A*（`solvePhraseSegmentAStar`），超预算退化为一阶 Beam（`solvePhraseSegmentBeamFallback`），均无法直接识别并拦截 `3-4-3`、`4-3-4`、`4-5-4`、`5-4-5` 或平行双音往复交替带来的肌腱疲劳与粘连拖拽。
5. **V4 离线 3D MuJoCo 物理图谱与物理层仅覆盖单档标准 M 手**（[`python/fingering_v2/build_physics_atlas.py`](../python/fingering_v2/build_physics_atlas.py)、[`python/fingering_v2/physics_prior.py`](../python/fingering_v2/physics_prior.py)）
   - `mujoco_physics_atlas.npz` 仅基于单一标准 `M` 手关节权重预计算，`BiomechanicalPhysicsEngine` 中的 `ulnar_strain` 仅作用于同时/持音（`is_sim_25`），且权重完全从专业标注拟合，无法随演奏者尺侧灵活度动态调节。

---

## 2. 已确认的核心设计决策

通过逐分支设计树推演与架构评审补丁校核，确立以下 9 项核心决策作为统一设计契约：

1. **产品与教学哲学 — 分级护栏 + 渐进成长**：
   - 硬性避开超出当前能力红线的 3–4 / 4–5 拉伸、持音锁死与高速交替，防止代偿僵硬与挫败；
   - 保留普通邻键顺指下的温和 4 指使用（不把 4 指彻底架空）；
   - 支持随练琴熟练度提升逐步放宽尺侧护栏。
2. **解剖学建模范围 — 3–4 与 4–5 全尺侧耦合链（含 `3–5` 串联边界）**：
   - 同时覆盖 **3–4 指（核心重权重）**、**4–5 指（同构略轻权重）**，并对 **3–5 极限跨度**施加串联次级衰减（保留三/四度舒适替代通道，防止五度以上硬撑倾泻到 `3–5`）；
   - 统一建模四类机制：三层解耦跨度限位、基于指长差的有向黑白键深度剪力、持音相邻尺侧指独立抬指受限、高速交替与二阶往复振荡拖拽。
3. **技术架构路线 — 双引擎演进**：
   - **阶段一（零重训、全模式即刻生效）**：前端求解/解码期注入独立满权尺侧护栏势能、风险前瞻温度软化与 4-bit 声部对齐二阶振荡追踪，覆盖本地 V4 服务与全部浏览器离线先验模式；
   - **阶段二（原生条件化模型）**：在 MuJoCo 引入非对称 3–4 / 4–5 伸肌腱耦合约束烘焙 `3×3` 二维图谱，结合风险窗口温度软化的物理反事实全局重解，蒸馏出接收连续解剖向量的条件化 V4 模型。
4. **舒适度 vs 音乐性替代梯队**：
   - **第一优先（强指重排与主动换把）**：优先提前调整 `Hand Position`、增加穿指/手腕平移，将压力转移给 `1–2–3` 强指或舒适区间内的 `3–5`；
   - **第二优先（有门控的语境化呼吸微断奏）**：通过全谱连线覆盖率门控避免误伤无 `<slur>` 巴洛克/简版谱，仅在踏板激活、真实休止/跳音间隙或可靠非连线边界，且前方存在尺侧风险窗口时适度减免换把/微抬手惩罚；
   - **第三保底（联动乐谱可演奏性修复，严防误报）**：仅当生理硬不可达或所有可行指法均残留极高尺侧硬红线时，联动 [`src/solver/scoreRepair.ts`](../src/solver/scoreRepair.ts) 提出可选的琶音化（`arpeggiate`）、跨手分担（`hand-redistribution`）或微缩持音（`clip-duration`）建议，绝不对常规四音和弦误报改谱。
5. **个人画像获取与演进 — 三层递进（左右手独立，防代偿与防幸存者偏差）**：
   - **默认层**：设置面板提供分档预设与连续滑块（左右手独立）；
   - **标定层**：连接 `MIDI Input Device` 时提供 **30 秒双指锚定键盘实测标定**（`1+3` 锁腕测 4 指、`1+4` 锁腕测 5 指，左右手镜像探键防手腕尺偏代偿，加 3 秒交替测速）；
   - **演进层**：在 `Waiting Mode` 练琴中捕捉尺侧连带误触、`Early Release` 与交替卡顿；升级建议仅统计**具备实质跨度/速度挑战**的片段，单次建议步长限制在 `+0.08` 并引导「10 秒 MIDI 复测确认」，**绝不静默篡改正在练习曲目的指法**。
6. **一期冲突仲裁 — 护栏势能剥离满权 + 风险前瞻软化 + 全路径二阶振荡覆盖**：
   - 将尺侧护栏势能与标准人体工学彻底去重：尺侧刚度统一收口于 `costModel.ts` 的 `guardrailCost`，不受 `ergonomic = 0.4` 压缩，普通乐句完整保留原专业先验；
   - 在风险前瞻窗口内适度软化尖锐的专家 unary 先验温度，并对**无持音乐段**启用稀疏二阶精确前向 DP、**有持音乐段**在保持 A* 严格可采纳性前提下扩展 4-bit 掩码状态、**Beam 兜底**启用自适应扩束。
7. **二期模型训练范式 — `3×3` 二维 MuJoCo 图谱双线性插值 + `HandAnatomyFiLM` + 温度软化反事实蒸馏**：
   - 无需收集初学者人工标注：`flex = 1.0` 严格锚定真实专家标注保零回退，`flex < 1.0` 用「风险窗口温度软化的冻结 V4 势能 + 一期尺侧护栏 + `3×3` MuJoCo 物理势能」执行全局精确反事实解码（并可结合 CRF 边缘软分布 KL 蒸馏），配合单调正则训练条件化模型。
8. **产品可解释性与 3D 手部联动**：
   - 在被护栏改写的乐句处展示轻量 `Transition Cue` 说明；支持局部或整谱一键对比「标准版 vs 护手版」且保留单音 `Finger Anchor` 覆盖；
   - 3D 手部预览（`ThreeHandOverlay` + `services/hand_physics`）同步用户尺侧刚度并在超限 3–4 / 4–5 关节叠加柔和张力高亮。
9. **部署范围与双重自动化验收门禁**：
   - 二期优先落地于 `local-service` V4（纯浏览器离线模式持续由一期解码护栏兜底，待 V4 稳定后再评估前端轻量蒸馏）；
   - 建立双重自动化门禁（专业零回退门禁 + 带肌腱约束 MuJoCo 初学尺侧痛点门禁）及 6 项强制单元回归测试。

---

## 3. 解剖与生物力学建模（3–4 / 4–5 尺侧耦合链）

### 3.1 连续解剖参数定义

与现有 `HandSpanProfile.preset`（`S / M / L`，描述整体手掌框架与 1–5 外框，比例因子 $\text{scale} \in \{0.82, 1.0, 1.18\}$）正交，引入分左右手的连续尺侧灵活度：

- `flex34 ∈ [0, 1]`：`0` = 初学显著指蹼偏紧与伸肌腱强耦合，`1` = 成熟演奏者标准独立性（严格退化为现行全部行为）。
- `flex45 ∈ [0, 1]`：4–5 指尺侧灵活度（预设下默认 `clamp(flex34 + 0.10, 0, 1)`，亦支持 MIDI 实测或滑块独立覆盖）。
- 对应尺侧刚度系数与 `3–5` 串联等效刚度：
  $$s_{34} = \text{clamp}(1 - \text{flex}_{34},\, 0,\, 1), \quad s_{45} = \text{clamp}(1 - \text{flex}_{45},\, 0,\, 1), \quad s_{35} = 0.6\, s_{34} + 0.4\, s_{45}$$

推荐三档默认预设（左右手可独立覆盖）：

| 预设档位 | `flex34` | `flex45` | 适用人群与体感特征 |
| :--- | :---: | :---: | :--- |
| `beginner`（初学护手） | `0.20` | `0.30` | 3–4 护手红线收紧至约 1.64 白键（M 手），强烈避开逆弧度黑白键剪力、持音 3/4 独立抬指与高速交替 |
| `developing`（进阶过渡） | `0.60` | `0.70` | 允许小三度内适度 3–4 顺指，重点拦截大三度以上硬撑、逆弧度拧腕与极高速颤音 |
| `standard`（标准演奏，默认兼容） | `1.00` | `1.00` | 与现行系统 100% 数值等价，保障专业模式逐位零漂移 |

### 3.2 跨度三层解耦与能量去重约定

为了彻底避免「收紧初学跨度导致可行四音和弦被判不可达、误报改谱」以及「多模块重复叠加惩罚」，确立以下两条核心契约：

1. **模块职责去重**：
   - [`src/solver/handKinematics.ts`](../src/solver/handKinematics.ts) 的 `evaluateHandKinematics2D` 保持评估标准 `M` 手基础几何姿态，其结果归入受 `ergoWeight` 调节的 `regularErgoCost`，**不再重复注入 `stiff34 / stiff45` 刚度放大**；
   - 所有随尺侧刚度变化的跨度、剪力、持音耦合与快速交替代价统一收口至 [`src/solver/costModel.ts`](../src/solver/costModel.ts) 的 `guardrailCost`，并在 [`src/solver/solveFingering.ts`](../src/solver/solveFingering.ts) 中按满权重（`1.0`）叠加。
2. **三层跨度阈值解耦**（对任意 $1 \le a < b \le 5$，严格保留既有 [`keyboard.ts`](../src/solver/keyboard.ts) 的纯八度硬上限 `MAX_SPAN_CEILING`）：
   - **生理硬可达上限 $S_{\max}^{\text{hard}}(a,b)$**（专供 `hasUnreachableSpan` 与硬不可达 `scoreRepair` 使用，不受尺侧刚度收缩）：
     $$S_{\max}^{\text{hard}}(a,b) = \min\!\big(\text{BASE\_MAX\_SPAN}[a][b] \cdot \text{scale},\; \text{MAX\_SPAN\_CEILING}[a][b]\big)$$
   - **尺侧护手红线阈值 $S_{\text{guard}}(a,b)$**（超出后施加陡峭二次护栏势能，不直接判死刑；`3–5` 保留 $\le 3.20$ 白键的三/四度替代窗口，仅对五度附近极限跨度温和收敛）：
     $$S_{\text{guard}}(a,b) = \min\!\Big(S_{\max}^{\text{hard}}(a,b),\; \text{scale} \cdot \begin{cases}
     2.40 - 0.95\, s_{34}, & (a,b) = (3,4) \\
     2.60 - 0.95\, s_{45}, & (a,b) = (4,5) \\
     \max\!\big(3.20,\; 4.30 - 0.75\, s_{35}\big), & (a,b) = (3,5) \\
     \text{BASE\_MAX\_SPAN}[a][b], & \text{其他指对}
     \end{cases}\Big)$$
   - **尺侧零护栏舒适基线 $S_{\text{ucomf}}(a,b)$**（仅用于 `guardrailCost` 的软二次项拐点；下界高于 $1.10 \cdot \text{scale}$，保证相邻白键顺指 $\Delta x = 1.0$ 始终落入零惩罚区，保护温和 4 指使用率）：
     $$S_{\text{ucomf}}(a,b) = \text{scale} \cdot \begin{cases}
     \max\!\big(1.10,\; 1.65 - 0.55\, s_{34}\big), & (a,b) = (3,4) \\
     \max\!\big(1.15,\; 1.80 - 0.60\, s_{45}\big), & (a,b) = (4,5) \\
     \max\!\big(2.15,\; 3.20 - 0.65\, s_{35}\big), & (a,b) = (3,5) \\
     \text{BASE\_MAX\_SPAN}[a][b], & \text{其他指对}
     \end{cases}$$

### 3.3 四类尺侧生物力学护栏势能（`guardrailCost`）

1. **有向黑白键指长差深度剪力 + 双铰链跨度势能（$E_{\text{span}} + E_{\text{cross}}$）**：
   - 将两音按解剖指号排序为 $f_i < f_j$（尺侧满足自然指长递减 $L_3 > L_4 > L_5$）。直接复用 [`keyboard.ts`](../src/solver/keyboard.ts) 统一的右手镜像坐标系 `toHandFramePos(midi, hand)`，令有向横向跨度：
     $$\Delta x = \text{toHandFramePos}(n_j, \text{hand}) - \text{toHandFramePos}(n_i, \text{hand})$$
   - 令黑键深度差 $\Delta b = b(n_j) - b(n_i) \in \{-1, 0, +1\}$（左右手在解剖指号排序下共享同一符号语义）：
     $$\tau_{\text{shear}}(\Delta b; f_i, f_j) = \begin{cases}
     \kappa_{\text{awk}}(f_i, f_j), & \Delta b = +1 \quad (\text{长指白键 + 短指黑键，逆自然指长弧度拧腕}) \\
     \kappa_{\text{nat}}, & \Delta b = -1 \quad (\text{长指黑键 + 短指白键，顺自然弧度}) \\
     0, & \Delta b = 0 \quad\;\; (\text{同白或同黑})
     \end{cases}$$
     参考初值：$\kappa_{\text{nat}} = 0.15$，$\kappa_{\text{awk}}(3,4) = 0.55$，$\kappa_{\text{awk}}(4,5) = 0.75$，$\kappa_{\text{awk}}(3,5) = 0.45$。
   - 等效跨度、双铰链跨度势能与尺侧逆序交叉势能：
     $$d_{\text{eff}} = \max(0, \Delta x) + s_{f_i, f_j} \cdot \tau_{\text{shear}}(\Delta b; f_i, f_j)$$
     $$E_{\text{span}} = s_{f_i, f_j} \cdot \Big(w_{\text{soft}} \big([d_{\text{eff}} - S_{\text{ucomf}}]_+\big)^2 + w_{\text{hard}} \big([d_{\text{eff}} - S_{\text{guard}}]_+\big)^2\Big)$$
     $$E_{\text{cross}} = \mathbb{I}(\Delta x < 0) \cdot s_{f_i, f_j} \cdot w_{\text{cross}} \cdot (-\Delta x + 0.35)^2$$
     参考初值：$w_{\text{soft}} = 2.2$，$w_{\text{hard}} = 14.0$，$w_{\text{cross}} = 12.0$。

2. **持音伸肌腱锁死势能（$E_{\text{held}}$）**：
   - 当 `Held Finger` $f_h$ 与当前击键指 $f_a$ 满足 $\{f_h, f_a\} \in \{\{3,4\}, \{4,5\}\}$ 时，叠加持音独立抬指受限势能与对应对跨度护栏：
     $$E_{\text{held}}(f_h, f_a) = w_{\text{held}}(f_h, f_a) \cdot s_{f_h, f_a} \cdot \left(1 + 0.5\,\frac{d_{\text{eff}}}{\max(0.8,\, S_{\text{guard}})}\right) \cdot \left(1 + \frac{0.12}{\Delta t + 0.08}\right) + E_{\text{span}} + E_{\text{cross}}$$
     参考初值：$w_{\text{held}}(3,4) = 5.5$，$w_{\text{held}}(4,5) = 4.2$。

3. **边界连续归零的一阶快速交替势能（$E_{\text{alt1}}$）**：
   - 若存在 MIDI 标定的舒适交替频率 $f_{\text{alt}}$（次/秒），动态阈值取 $\Delta t_{\text{thr}} = \text{clamp}(1.15 / f_{\text{alt}},\, 0.18,\, 0.50)$，否则取默认 $0.35\text{ s}$。减去阈值处基准值以消除 $\Delta t = \Delta t_{\text{thr}}$ 处的阶跃跳变：
     $$E_{\text{alt1}} = \mathbb{I}(\Delta t < \Delta t_{\text{thr}}) \cdot w_{\text{alt1}} \cdot s_{\text{pair}} \cdot \left(\frac{1}{\Delta t + 0.08} - \frac{1}{\Delta t_{\text{thr}} + 0.08}\right), \quad w_{\text{alt1}} \approx 0.85$$

4. **4-bit 声部对齐二阶往复振荡与极高速连滚势能（$E_{\text{osc}} + E_{\text{roll}}$）**：
   - 以 4-bit 位掩码 $M \in \{0,\dots,15\}$ 编码单步尺侧有向转移：`Bit0 = 3->4`、`Bit1 = 4->3`、`Bit2 = 4->5`、`Bit3 = 5->4`，反向配对算子 $\text{rev}(M) = ((M \,\&\, \text{0b0101}) \ll 1) \mid ((M \,\&\, \text{0b1010}) \gg 1)$。
   - 利用切片全局固定时间戳直接计算二阶窗口 $\Delta t_{\text{win}} = t_k - t_{k-2}$：
     - **往复振荡**（$M_{\text{osc}} = M_{\text{prev}} \,\&\, \text{rev}(M_{\text{step}}) \neq 0$ 且 $\Delta t_{\text{win}} < 0.70\text{ s}$）：
       $$E_{\text{osc}} = \Big(2.6\, s_{34}\, \mathbb{I}_{34}(M_{\text{osc}}) + 2.0\, s_{45}\, \mathbb{I}_{45}(M_{\text{osc}})\Big) \cdot \left(\frac{0.70 - \Delta t_{\text{win}}}{0.70}\right) \cdot \frac{1}{\Delta t_{\text{win}} + 0.12}$$
     - **极高速单向三连滚**（`3->4->5` 或 `5->4->3` 且 $\Delta t_{\text{win}} < 0.32\text{ s}$）：
       $$E_{\text{roll}} = 0.75\, s_{35} \cdot \left(\frac{0.32 - \Delta t_{\text{win}}}{0.32}\right)$$

---

## 4. 阶段一详细设计：解码期尺侧护栏、千人千手画像与交互闭环

阶段一**零模型重训**，纯客户端 TypeScript 落地，同时赋能 `local-service` V4、`sequence`、`temporal` 与 `model-assist` 全部模式。

### 4.1 领域模型与持久化扩展

- **[`src/domain/types.ts`](../src/domain/types.ts)**：
  - 新增 `UlnarFlexibilityPreset = "beginner" | "developing" | "standard" | "custom"`。
  - 新增 `HandUlnarProfile`：
    ```ts
    export interface HandUlnarProfile {
      /** 3-4 指独立与张开灵活度，0 = 初学粘连，1 = 标准演奏者 */
      flex34: number;
      /** 4-5 指独立与张开灵活度，0 = 初学粘连，1 = 标准演奏者 */
      flex45: number;
      /** 可选 MIDI 实测 3-4 / 4-5 舒适交替频率上限（次/秒） */
      measuredAltHz34?: number;
      measuredAltHz45?: number;
      source: "preset" | "midi-calibrated" | "manual";
      calibratedAt?: number;
    }
    ```
  - 扩展 `HandSpanProfile`（所有新字段可选，缺失时默认等价于 `standard / flex = 1.0`，100% 兼容旧存档）：
    ```ts
    export interface HandSpanProfile {
      preset: SpanPreset;
      avoidThumbOnBlack: boolean;
      preferStablePosition: boolean;
      ulnarPreset?: UlnarFlexibilityPreset;
      ulnarByHand?: {
        LH: HandUlnarProfile;
        RH: HandUlnarProfile;
      };
    }
    ```
  - 扩展 `TransitionCue.type` 增加 `"ulnar-guard-adapted"`（轻量说明已避开尺侧痛点）与 `"ulnar-strain"`（残留极高尺侧红线预警）。
- **[`src/persistence/studioPersistence.ts`](../src/persistence/studioPersistence.ts)** & **[`src/persistence/backupMerge.ts`](../src/persistence/backupMerge.ts)**：
  - 持久化 `ulnarPreset` 与 `ulnarByHand`；跨设备合并按 `calibratedAt` 保留最新标定记录。

### 4.2 三层跨度表与 2D 运动学分工

- **[`src/solver/keyboard.ts`](../src/solver/keyboard.ts)**：
  - 保持现有 `getMaxSpan` / `getComfortSpan` 签名与纯八度硬上限 `MAX_SPAN_CEILING` 不变；
  - 新增 `getEffectivePairSpans(fA, fB, scale, ulnar?) -> { hardMaxSpan, guardMaxSpan, ulnarComfortSpan, pairStiffness }` 实现第 3.2 节三层解耦公式。
- **[`src/solver/handKinematics.ts`](../src/solver/handKinematics.ts)**：
  - 严格贯彻能量去重原则：`evaluateHandKinematics2D` 保持评估标准 `M` 手基础几何并归入 `regularErgoCost`，不重复叠加尺侧刚度系数。

### 4.3 护栏势能剥离满权、全谱连线门控与全路径二阶解码

- **[`src/solver/costModel.ts`](../src/solver/costModel.ts)** & **[`src/solver/weights.json`](../src/solver/weights.json)**：
  - `computeVerticalCost` 与 `computeHorizontalCost` 扩展返回 `{ cost, guardrailCost, hasWideStretch, hasUnreachableSpan, ulnarStrainSeverity }`：
    - `hasUnreachableSpan` 严格基于 `hardMaxSpan`（不因初学收紧误判不可达）；
    - `guardrailCost` 收口全部尺侧刚度相关项（$E_{\text{span}} + E_{\text{cross}} + E_{\text{held}} + E_{\text{alt1}}$），在 `standard` 档位严格为 `0`；
    - `ulnarStrainSeverity ∈ [0, 1]` 归一化标记超出 `guardMaxSpan` 的严重度（`overGuard > 0` 映射至 `0.50..1.00`，`overComf > 0` 映射至 `0.00..0.49`），供 UI 解释徽标与 `scoreRepair` 保底判断使用。
  - **全谱连线覆盖率门控 + 风险条件微断奏折扣**：
    - 解码前计算单手连线覆盖率 $\rho_{\text{slur}} = N_{\text{slur}} / \max(1, N_{\text{notes}})$（复用 `ScoreDocument.slurSpans` 与 `pedalIntervals`）。仅当 $\rho_{\text{slur}} \ge 0.12$ 时，才信任“未共享活动连线 $\neg\text{sharesActiveSlur}(k-1, k)$”作为可微抬手语境；
    - `restGap` 直接由前一片音符的 `max(n.onsetSec + n.durationSec)` 与当前 `curr.onsetSec` 计算（`restGap > 0.08 s` 即视为自然呼吸间隙）；[`src/musicxml/parser.ts`](../src/musicxml/parser.ts) 可在后续增量补充 `<articulations><staccato/>` 与 `<breath-mark/>` 解析接入同一接口；
    - 仅当处于允许微断奏语境 **且** 静态风险前瞻包络 $r_k > 0$ 时，按 $\gamma_{\text{lift}}(k) = 1 - 0.40 \cdot \max(s_{34}, s_{45}) \cdot r_k$ 减免 `shiftCost` 与 `sameFingerBase`，避免无 `<slur>` 巴洛克谱的普通 `1–2–3` 旋律段产生多余断奏与跳音。
- **[`src/solver/solveFingering.ts`](../src/solver/solveFingering.ts)**（适配本仓库「反向 DP / 可采纳 A* / Beam 兜底」三层架构）：
  1. **$O(T)$ 静态尺侧风险预扫描与 6 步回溯包络**：
     - 解码前仅凭音高、黑白键与时值扫描两类静态特征：(A) 多音和弦尺侧外缘落入 `2–4` 半音紧凑/黑白错位区间；(B) 3 音窗口 `dtWindow < 0.70 s` 内的二度/小三度往复颤音或回音轮廓，向前回溯 $L = 6$ 步按衰减系数 `0.82` 传播得到 $r_k \in [0, 1]$。
  2. **风险窗口先验温度软化（三路共享）**：
     - 令 $\tilde{r}_k = \max(s_{34}, s_{45}) \cdot r_k$，在 `computeAnchorLookahead` 计算 `priorCosts` 时对高风险窗口的专家 unary 施加温和温度软化 $T_k = 1 + 0.6 \tilde{r}_k$（非痛点区或 `standard` 档位严格 $T_k = 1.0$），释放“提前 2–6 音穿指换把”的全局最优解空间，让反向 DP、A* 与 Beam 三条路径同步受益。
  3. **剥离满权仲裁**：
     - `jointCost`、`computeAnchorLookahead` 与 `motionTable` 统一采用 `priorCost + ergoWeight * regularErgoCost + guardrailCost`，确保尺侧护栏不被 `ergonomic = 0.4` 压缩。
  4. **声部对齐 4-bit 掩码与全路径二阶振荡覆盖**：
     - 当 `dt >= 0.45 s` 时单步掩码直接归零；同声部数按音高秩一一对齐，声部数变化时仅在 `5` 半音邻域内匹配最近旋律线，防止长持音多声部织体产生虚假尺侧往复配对。
     - **关键路由补齐**：
       - **无持音乐段**：若 `stiff === 0` 或全段无快速尺侧风险，继续走原一阶 `traceUnheldPath`（零额外开销）；若存在快速尺侧风险，改走**稀疏二阶精确前向 DP**（状态为 `(candIdx, ulnarMask)`，因非快速/非尺侧步 `ulnarMask === 0`，状态扩张极小，彻底杜绝纯单音快速 `3-4-3` 颤音绕过二阶追踪）；
       - **有持音乐段（A*）**：在 `stateKey` 拼入 `|u:${stepMask}`，利用切片固定时间戳计算 `dtWindow = slices[t].onsetSec - slices[t-2].onsetSec`（不引入浮点状态键）；因新增的 `oscGuardCost >= 0` 恒非负，一阶反向 DP 算出的 `lookahead.hFuture` 保持 **100% 严格可采纳（Admissible）**，不破坏 A* 最优性；高风险乐段适度放宽 `ASTAR_MAX_EXPANSIONS_PER_SLICE`；
       - **Beam 兜底（`solvePhraseSegmentBeamFallback`）**：同步在风险窗口启用自适应扩束 $B_k = \text{round}(\text{BEAM\_WIDTH} \cdot (1 + 1.5 \tilde{r}_k))$，防止提前换把路径被过早剪枝。
- **[`src/solver/scoreRepair.ts`](../src/solver/scoreRepair.ts)**：
  - 新增 `issueKind: "ulnar-coupling-strain"`，但严格遵守防误报门控：仅当求解结束后仍存在生理硬不可达，或所有可行指法均残留极高尺侧硬红线（`ulnarStrainSeverity >= 0.85`）时才触发修复建议（按 `hand-redistribution` → `arpeggiate` → `clip-duration` 排序），绝不对常规可解四音和弦（如右手 `C4–E4–A4–C5` 的 `1-2-4-5`）误报改谱。

### 4.4 三层个人画像获取与非破坏渐进闭环

1. **预设与手动微调（[`src/components/PracticeSettingsModal.tsx`](../src/components/PracticeSettingsModal.tsx)）**：
   - 在“手型与指法偏好”区块新增尺侧灵活度档位（`初学护手 / 进阶过渡 / 标准演奏`）与可折叠左右手独立 `3–4` / `4–5` 滑块。
2. **30 秒双指锚定 MIDI 键盘实测标定（新组件 `src/components/UlnarCalibrationModal.tsx`）**：
   - 连接 `MIDI Input Device` 时可启动，分左右手完成静/动两项微测（总计约 30 秒）：
     - **静态防拧腕双指锚定跨度测试**：
       - **测 `3–4`**：右手持续按住 `C4(1指) + E4(3指)`，用 4 指**向右**触碰无拉扯的最远白键与黑键；左手镜像持续按住 `C4(1指) + A3(3指)`，用 4 指**向左**探键；
       - **测 `4–5`**：右手持续按住 `C4(1指) + F4(4指)`，用 5 指**向右**探键；左手镜像持续按住 `C4(1指) + G3(4指)`，用 5 指**向左**探键；
       - 若任一锚定基准键（尤其是 `1` 指）发生 `Early Release`，立即判定为手腕尺偏借力代偿并提示保持贴键重测。
       - 根据实测轻松白键跨度 $d^{\text{white}}$ 与白-黑跨度 $d^{\text{bw}}$ 综合折算（以 `3–4` 为例）：
         $$\text{flex}_{34} = \text{clamp}\!\left(\frac{0.6\, d_{34}^{\text{white}} + 0.4\, (d_{34}^{\text{bw}} + 0.25) - 1.35}{2.35 - 1.35},\; 0,\; 1\right)$$
     - **3 秒自然交替速度测试**：用 3–4（再 4–5）在相邻两键自然往复敲击 3 秒，测量有效交替频率 `measuredAltHz` 与连带误触相邻键率，动态标定一阶交替阈值 $\Delta t_{\text{thr}}$。
3. **防幸存者偏差的练琴指纹与非破坏升级闭环（[`src/practice/practiceAnalytics.ts`](../src/practice/practiceAnalytics.ts)、[`src/practice/waitingMode.ts`](../src/practice/waitingMode.ts)）**：
   - 结合当前 `Finger Assignment` 捕捉三类尺侧耦合指纹：相邻尺侧键 80 ms 内连带误触、`3/4` 或 `4/5` 持音处高频 `early-release`、以及尺侧连续转移处额外犹豫延迟显著高于曲目基线。
   - **收紧建议**：同乐句反复触发耦合指纹时，在 `Free Studio` 练习复盘弹出可确认卡片，允许预览并一键切换护手避让指法（可 Undo）。
   - **防幸存者偏差的微步长松绑建议**：鉴于标准 MIDI 无法检测用户是否私下偷换 `2–3` 指代弹，且低 `flex` 下保留的 4 指多为零拉伸慢速顺指，升级门控**仅统计含实质尺侧挑战特征**（`effDist > ulnarComfortSpan` 或中速交替 `dt < 0.42 s`）的片段；仅当累计干净通关次数 $\ge 18$ 次且连带误触率 $< 2\%$ 时，才在**新曲导入或设置页**推荐保守微步长松绑（单次 $\Delta\text{flex} \le +0.08$），并附带一键「10 秒 MIDI 复测确认」入口，**绝不静默篡改正在练习曲目的指法**。

### 4.5 可解释性 UI、双版本对比与 3D 张力联动

- **乐谱改写说明与双版对比**：
  - 在 `ScoreViewer` / `NoteAnchorPopover` 对受尺侧护栏改写的片段提供轻量说明（如“为避免 3–4 逆弧度黑白键剪力，已提前调整手位改用 1–2–3”）；
  - 提供「对比标准版 vs 护手版」按需切换视图（后台缓存 `flex = 1.0` 基准解高亮差异音符），支持按乐句或单音一键采纳或锁定 `Finger Anchor`。
- **3D 手部刚度与张力可视化联动（[`src/handSim/ThreeHandOverlay.tsx`](../src/handSim/ThreeHandOverlay.tsx)、[`services/hand_physics/app/controller.py`](../services/hand_physics/app/controller.py)）**：
  - `HandSimRequest` 扩展可选字段 `ulnarProfile?: { LH: { flex34, flex45 }, RH: { flex34, flex45 } }`（兼容默认 `1.0`）；
  - `HandSimFrame` 附加轻量归一化张力 `ulnarStrain?: { LH: [s34, s45], RH: [s34, s45] }`；
  - `ThreeHandOverlay` 保持现有双色半透明 `M` 手基调，仅在 `s34` 或 `s45` 超限时在对应掌指关节/指蹼区域叠加柔和暖红张力高亮，切换双版本时直观呈现“紧绷发红 → 自然舒展”对比。

---

## 5. 阶段二详细设计：MuJoCo 肌腱物理图谱与物理反事实条件化 V4 模型

阶段二将尺侧避让能力原生内化进神经网络，使模型能够**提前 4–8 个音从整句层面规划穿指与手位**。

### 5.1 MuJoCo 非对称伸肌腱耦合与 `3×3` 二维网格 Atlas 烘焙

- **[`services/hand_physics/assets/piano_hands_m.xml`](../services/hand_physics/assets/piano_hands_m.xml)** & **[`services/hand_physics/app/controller.py`](../services/hand_physics/app/controller.py)**：
  - 复用单源 `M` 手 28-DoF 几何骨架（不新增 `S/L` 网格），通过参数化关节刚度与 Active-Set 惩罚建模尺侧 *juncturae tendinum*：
    1. **外展限位与抗力**：按 `stiff34` / `stiff45` 收紧 `f4_mcp_abd`、`f5_mcp_abd` 相对 `f3_mcp_abd` 的差值范围与刚度权重；
    2. **非对称伸肌腱耦合与防代偿（适配现有 28-DoF Active-Set 增量 QP）**：
       - 落地前需对照 `piano_hands_m.xml` 实测确认 MCP 屈曲/背伸符号（注：`controller.py` 中现行 `mcp_nom ≈ -0.50` 为负值、`pip_rest > 0`，与常规假定可能相反，严禁硬编码未核验的正负号）；
       - 利用 `controller.py` 既有的逐迭代 28×28 Active-Set 增量 QP 架构（已内置 `q_cur[2] >= 42 mm` 手腕防下榻与 `q_cur[4]` 俯仰护栏），在迭代中当相邻尺侧指处于“一指下压击键、相邻指独立高抬避让”且差值超出死区 $\delta_0$ 时，直接向 `H` 和 `g` 条件累加非对称二次耦合项，同时按刚度适度增强 PIP 指间关节偏离自然弧度 `pip_rest` 的正则权重，防止 IK 通过过度弯折 PIP“作弊”绕过肌腱耦合，且无需引入额外松弛变量破坏 28-DoF 固定维度结构。
- **[`python/fingering_v2/build_physics_atlas.py`](../python/fingering_v2/build_physics_atlas.py)**：
  - 按二维笛卡尔网格 $(\text{flex}_{34}, \text{flex}_{45}) \in \{0.0, 0.5, 1.0\} \times \{0.0, 0.5, 1.0\}$ 离线烘焙 **`3×3` 共 9 组物理锚点**（解决一维烘焙无法独立插值二维刚度的失配）；
  - 因不涉及 `{3, 4, 5}` 的指对在刚度变化下基本不变，可将刚度变化表以 `float16` 差量压缩存储于 `mujoco_physics_atlas_ulnar.npz`，整体体积继续控制在 `< 1 MB`。

### 5.2 双线性插值物理引擎与二阶尺侧振荡通道

- **[`python/fingering_v2/physics_prior.py`](../python/fingering_v2/physics_prior.py)**：
  - `BiomechanicalPhysicsEngine` 接收连续解剖向量 `anatomy_vec = [span_scale, flex34, flex45]`：
    - 对 `3×3` MuJoCo 图谱按 `(flex34, flex45)` 执行精确二维**双线性插值**；
    - 2D 解析通道与前端 `keyboard.ts` / `costModel.ts` 严格对齐（三层跨度、有向黑白键指长差剪力、持音 3/4/5 耦合）；
    - 在 `compute_trigram_physics`（125 态二阶三音物理张量）新增 **`ulnar_osc_strain`** 通道，刻画 `(3,4,3)/(4,3,4)/(4,5,4)/(5,4,5)` 高速往复与极高速单向尺侧三连滚，直连现有 `TrigramPhysicsPotentialLayer`。

### 5.3 `HandAnatomyFiLM` 与风险窗口温度软化反事实蒸馏

- **[`python/fingering_v2/models/v4_architectures.py`](../python/fingering_v2/models/v4_architectures.py)**：
  - 复用 `V4FingeringBase` 现有的 `StyleFiLM` 范式，新增零初始化残差模块 `HandAnatomyFiLM(anatomy_vec -> gamma, beta)`，保证 `anatomy_vec = [1.0, 1.0, 1.0]` 时无缝兼容既有 V4 检查点。
- **[`python/fingering_v2/train_v4.py`](../python/fingering_v2/train_v4.py)**（无初学者人工标注的反事实蒸馏流水线）：
  1. **风险窗口温度软化的离线反事实教师生成**：
     - 对全量干净语料采样多组 `(flex34, flex45) ∈ [0.0, 0.9]²`，先计算 8 步回溯风险包络 $r_k \in [0, 1]$，再对冻结专业 V4 输出的 unary 与一阶转移势能施加局部温度软化：
       $$\tilde{\mathbf{u}}_k = \frac{\mathbf{u}_k}{1 + \alpha_{\text{cf}} \cdot s_{\max} \cdot r_k}, \qquad \tilde{\mathbf{T}}_k = \frac{\mathbf{T}_k}{1 + 0.35 \cdot s_{\max} \cdot r_k} \quad (\alpha_{\text{cf}} \approx 1.2)$$
     - 非痛点区严格保持 $\tau = 1.0$ 锚定专业句法；痛点前 4–8 音释放原把位执念，再叠加满权一期尺侧护栏与 `3×3` MuJoCo 物理势能做全局精确解码（同步导出最优轨迹与 Exact Forward-Backward CRF 边缘软分布），使教师自然涌现“提前 4–8 音优雅穿指换把”的整句规划。
  2. **双轨混合训练与零回退锚定**：
     - **专家轨（`anatomy_vec = [1.0, 1.0, 1.0]`）**：严格使用真实人类标注计算监督 CRF 负对数似然与手腕轨迹损失，确保专业标准模式零退化；
     - **反事实轨（`flex < 1.0`）**：联合反事实教师路径与边缘软分布 KL 蒸馏，并叠加物理单调正则损失（确保 `flex` 降低时超限 3–4 / 4–5 转移概率单调不增）。

### 5.4 本地推理服务协议扩展与缓存隔离

- **[`src/prior/remoteService.ts`](../src/prior/remoteService.ts)** & 本地 `/api/fingering` 推理服务：
  - `EncodedHandPayload` 透传每只手的 `anatomy: { spanScale, flex34, flex45 }`（量化至 `0.05` 步长提升缓存命中率），`buildRequestKey` 纳入量化后的 `anatomy` 防止串缓存；未传参数默认 `[1.0, 1.0, 1.0]` 向后兼容。
  - 纯浏览器离线模式（`sequence` / `temporal` / `model-assist`）在阶段二初期保持不变，持续由阶段一解码护栏覆盖；待条件化 V4 稳定后再评估浏览器轻量蒸馏。

---

## 6. 与既有 ADR 及领域边界的对齐说明

1. **与 [ADR 0006](adr/0006-mujoco-backend-and-blender-hand-assets.md) 的对齐与局部扩展**：
   - **严格遵守核心解耦原则（ADR 0006 §4）**：前端求解器（`src/solver/`、`src/prior/`）保持 100% 纯 TypeScript 与离线可用，零运行时 Python/MuJoCo 依赖；阶段二 `3×3` MuJoCo 图谱仅离线烘焙为静态 `.npz` 供 Python 训练/推理使用。
   - **严格复用单源 `M` 手资产（ADR 0006 §2）**：仅通过关节约束与 IK 刚度参数化模拟尺侧肌腱粘连，不新增或维护 `S` / `L` Blender 网格。
   - **显式标注的局部扩展（ADR 0006 §3）**：在 `ThreeHandOverlay` 上叠加 3–4 / 4–5 关节柔和张力高亮属于对 ADR 0006 §3“纯双色半透明样式”的增量视觉扩展（保持双色半透明 `M` 手为底色、仅超限时局部高亮，且无后端时优雅降级）。实施该特性时同步补充轻量 ADR 修订记录。
2. **与 `GLOSSARY.md` 中 `Guided Session` 不变量的对齐**：
   - `Guided Session` 严格禁止在练习会话中自动改写乐谱指法；本方案的练琴遥测仅产出可确认建议，且松绑升级作用于新曲目或经用户显式确认后的 `Free Studio` 编辑，完全遵守该边界。

---

## 7. 双重自动化验收门禁、必测回归清单与实施里程碑

### 7.1 双重自动化验收门禁

1. **门禁一：专业模式零回退（`flex34 = 1.0, flex45 = 1.0`）**
   - 前端单元测试与现有指法回归套件 100% 通过，且在 `standard` 默认配置下输出指法与现版本逐音一致；
   - 阶段二条件化 V4 模型在 `flex = 1.0` 下，54 首留出测试谱（`sequence-test.json`）匹配率与《武昌》连续 3D `Physical Contact Report` 指标不得出现统计显著回退。
2. **门禁二：初学尺侧痛点回归基准（新建 `Ulnar-Beginner Benchmark`）**
   - 精选覆盖 4 类典型痛点的公开曲目与合成片段（拜厄/车尔尼入门、流行柱式/分解和弦、逆指长弧度黑白键错位三度/四音和弦、快速 3–4/4–5 颤音与持音多声部）；
   - 使用带初学肌腱约束的 MuJoCo 3D 物理验证器输出 `Physical Contact Report`，考核三项核心指标：
     - **尺侧超限张力降幅**：3–4 / 4–5 肌腱峰值张力与不可达接触误差显著下降；
     - **温和 4 指保留率**：普通相邻白键顺指场景仍合理使用 4 指，防止退化为极端三指跳弹；
     - **换把/微断奏节制度**：额外手腕位移与换把次数增幅控制在预设预算内。

### 7.2 核心回归单测清单（Phase 1A / Phase 2 合并前必过）

1. **标准档位逐位零漂移测试（Bitwise Equivalence Test）**：`ulnarPreset = "standard"` 或 `ulnarByHand = undefined` 时，断言 `guardrailCost === 0`、`unaryTemp === 1.0`、无二阶状态分裂且输出与主干分支逐音一致。
2. **有向黑白键剪力左右手对称测试（Directional Shear Asymmetry Test）**：在 `flex34 = 0.2` 下，断言右手 `3(F4) + 4(G#4)`（长白短黑）的 `guardrailCost` 显著严格大于 `3(F#4) + 4(G4)`（长黑短白），且左手镜像 `3(B3) + 4(G#3)` vs `3(Bb3) + 4(A3)` 满足相同严格不等式。
3. **无 `<slur>` 巴洛克谱连奏稳定性测试（Slur-less Score Stability Test）**：输入全曲无 `<slur>` 且无踏板的巴赫二部创意曲片段，断言 `hasReliableSlurMarkup === false`，且纯 `1–2–3` 无尺侧风险小节的换把折扣乘子恒为 `1.0`。
4. **常规四音和弦防误报改谱测试（Chord Non-False-Positive Repair Test）**：输入右手 `C4–E4–A4–C5`（`M` 手、`flex45 = 0.2`），断言 `1-2-4-5` 具有较高软 `guardrailCost` 但 `hardUnreachable === false`，不阻断求解器且不误触发不可达改谱建议。
5. **无持音单音颤音 + 双音平行交替声部对齐测试（Voice-Aligned Trigram Oscillation Test）**：
   - 验证纯单音无持音快速 `3-4-3-4` 颤音正确进入稀疏二阶前向 DP（不走一阶 `traceUnheldPath` 漏检）并改用强指/低耦合方案；
   - 验证快速平行三度颤音 `(1,3) <-> (2,4) <-> (1,3)` 与 `(2,4) <-> (3,5) <-> (2,4)` 正确置位 4-bit 掩码触发 `E_osc > 0`；
   - 验证右手 `5` 指长持高音、`1–2–3` 在中声部流动的多声部织体不误触发 `4 <-> 5` 振荡惩罚。
6. **A* 启发式可采纳性守恒测试（A* Admissibility Test）**：在含持音与二阶尺侧振荡的复杂乐段上，断言启用 `oscGuardCost >= 0` 后 A* 仍能在预算内找到与暴力参考解等价的最优路径。

### 7.3 推荐实施里程碑

- **Milestone 1（Phase 1A — 核心解码护栏与 6 项回归单测）**：落地 `HandSpanProfile` 扩展、三层解耦 `keyboard.ts`、能量去重与有向剪力/全谱连线门控 `costModel.ts`、全路径（稀疏二阶前向 DP / 可采纳 A* / 扩束 Beam）`solveFingering.ts`，跑通 6 项核心回归单测与专业零漂移验证。
- **Milestone 2（Phase 1B — 双指锚定标定、乐谱修复联动与体验闭环）**：落地防误报 `scoreRepair.ts` 联动、设置面板与 30 秒双指锚定 MIDI 标定、防幸存者偏差 `practiceAnalytics.ts` 建议卡片、标准/护手双版对比与 3D 关节张力高亮。
- **Milestone 3（Phase 2A — MuJoCo 非对称肌腱耦合与 `3×3` 二维图谱）**：核实 `piano_hands_m.xml` 轴向符号并在 `controller.py` Active-Set QP 注入非对称伸肌腱耦合与 PIP 防代偿项，运行 `build_physics_atlas.py` 烘焙 `3×3` 差量压缩图谱并建立初学物理评测门禁。
- **Milestone 4（Phase 2B — 温度软化反事实蒸馏与服务上线）**：离线生成风险窗口温度软化反事实教师轨迹与软分布，训练带 `HandAnatomyFiLM` 与 `ulnar_osc_strain` 通道的条件化 V4 模型，通过双重自动化门禁后接入 `local-service` 与 `remoteService.ts`。
