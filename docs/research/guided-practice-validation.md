# 调研：练习体验与跨日保持的可行验收方法

## 1. 问题、基线与结论

- 调研截止：**2026-12-04，Asia/Shanghai**。
- 所属地图：[Wayfinder: Guided Session 练习体验优化与验证路线](https://github.com/sunstrikes/auto-fingering/issues/39)；研究票：[调研：练习体验与跨日保持的可行验收方法](https://github.com/sunstrikes/auto-fingering/issues/42)。
- 代码基线：[`aa13e40f02fceb34753fdae6743043d0da7b6969`](https://github.com/sunstrikes/auto-fingering/tree/aa13e40f02fceb34753fdae6743043d0da7b6969)。工作目录：`/Users/sunminqi/.codex/worktrees/guided-validation-research/auto-fingering`。
- 本轮是**规划与研究，不开发功能、不执行正式有效性研究**。对象是连接 Web MIDI 电钢琴的进阶自学者，重点是开始、轮换/提速、休息、反馈、下次续练的低触控日常路径。真实电钢琴验证已获用户原则同意；周期、负担、记录范围、通过/停止阈值仍须用户决定。

**简答：可以分层验收，不能用一套“熟练度分数”同时证明系统正确、体验良好和学得更牢。**

1. **系统行为**：模拟 MIDI、时钟与 UI 测试能验证事件路由、状态转换和持久化契约；不能替代真实电钢琴采集误差或人的体验验证。当前代码边界见第 3 节。
2. **测量可靠性**：先判断输入是否正确采集、事件是否正确归属，再判断误差分类是否可信。MIDI 对齐准确不等于教学诊断有效，琴键事件也不等于完整声学表现。[S6] [S7]
3. **练习体验与反馈可行动性**：真实谱架情境下，分别看任务成功、操作/恢复成本、主观负担，以及用户能否把反馈变成下一次可检查的行动。满意或操作更快，不足以证明负担更低或学习改善。[S5] [S8] [S9] [S10]
4. **延迟保持**：必须独立于训练末表现、休息后第一遍速度和自动评级衡量；材料、目标速度、提示、测试前状态、练习量及间隔均须明确。直接钢琴研究也存在简单材料、失败试次排除和复测反馈等局限，不能直接移植为本产品验收阈值。[S1] [S2] [S3] [S4]
5. **因果边界**：个人真实使用足以暴露“这位用户在这台琴上的失败模式”，不自动证明普遍学习收益。不可逆的材料学习不适合朴素同一块 A/B 或 ABAB 撤回比较；换新匹配材料或采用前瞻轨迹可以降低部分混淆，但不能消除跨材料迁移、熟悉度和时间趋势。[S1] [S11]

以下协议都是**候选评估设计**，不是已决定的产品方案；所有数值性通过标准和人参与负担都留待 HITL 决策。

## 2. 原始来源矩阵

`直接钢琴`、`其他器乐`、`非音乐运动`、`通用方法`分别标示证据距离。已读全文/作者稿者标“全文”；ISO 只核验官方公开范围，**未读收费标准全文，不声称符合 ISO**。没有核实的接收日、出版日精度不补猜。日期来自原站/稿件，不把搜索索引更新时间当出版日期。

### 2.1 保持、表现与反馈

| 编号、作者与原始来源 | 日期与状态 | 人群、n 与任务 | 设计/比较 | 结果与本票用途 | 局限 |
| --- | --- | --- | --- | --- | --- |
| **S1** Abushanab & Bishara, *Memory and metacognition for piano melodies: Illusory advantages of fixed- over random-order practice*. [出版机构全文](https://link.springer.com/article/10.3758/s13421-013-0311-z)，DOI `10.3758/s13421-013-0311-z` | 原站 Published **2013-03-19**；接收日本轮未核实；正式论文，全文 | **直接钢琴**；25 名成人，有 1–17 年正式钢琴训练；电钢琴、8 条新颖的右手 12 音旋律 | 同人、不同旋律的固定/随机练习，材料条件跨参与者平衡；48 小时后复测 | 固定练习当场更快，随机练习延迟复测更快；参与者预测偏向固定练习。说明当场顺手和自信不等于保持 | 主指标仅全正确试次时间；约 6.3% 错误试次排除。复测有练习/缓冲材料、每旋律 6 次尝试和反馈，**不是纯粹无提示第一遍冷探测**；未测新曲迁移 |
| **S2** Carter & Grahn, *Optimizing Music Learning: Exploring How Blocked and Interleaved Practice Schedules Affect Advanced Performance*. [出版机构全文](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01251/full)，DOI `10.3389/fpsyg.2016.01251` | 原站 Received **2016-03-21**、Accepted **2016-08-05**、Published **2016-08-18**；全文 | **其他器乐**；10 名进阶单簧管演奏者；协奏曲呈示部和技术片段 | 不同材料 blocked/interleaved；每片段 12 分钟，交错条件每 3 分钟换片段；视奏、练后、次日录音由 3 名专业演奏者评分 | 部分评者/对比支持交错，许多比较不显著；合并评者的技术材料练后至次日差异为 `p=.07`。适合提醒预先指定聚合方法，不挑有利评者 | n 小、评分一致性有限、次日短期复测；非钢琴、无未练材料迁移。相同分钟数不保证相同演奏次数 |
| **S3** Das et al., *Micro-offline gains do not reflect offline learning during early motor skill acquisition in humans*. [出版机构论文](https://www.pnas.org/doi/10.1073/pnas.2509233122)、[作者论文全文存档](https://pmc.ncbi.nlm.nih.gov/articles/PMC12595466/)，DOI `10.1073/pnas.2509233122` | Received **2025-04-22**、Accepted **2025-08-05**、Published **2025-10-28**；全文 | **非音乐运动**；5 个实验；原文实验 1/2 列 N=85/358；左手四键五元素序列；另有非重复序列及预计划操控 | 间歇/连续练习、同条件后测、重复/非重复序列、不同预计划机会 | 间歇训练中的速度优势在同条件后测迅速消退；非重复序列也有 micro-offline gains，预计划可贡献该指标。用于否定“休息后快了就是保持增强”的测量捷径 | 不是钢琴曲目或跨夜保持；不能据此宣称真实练琴休息无价值，也不能由神经回放相关性推因果 |
| **S4** Gupta & Rickard, *Spaced practice and reactive inhibition have limited or no effects on motor sequence learning*. [出版机构全文](https://www.nature.com/articles/s41598-026-52702-5)，DOI `10.1038/s41598-026-52702-5` | 原站 Received **2026-01-18**、Accepted **2026-05-07**、Published **2026-05-23**；页面另列 Version of Record **2026-07-30**，均早于截止；全文 | **非音乐运动**；两实验清理后 n=163/186；线上四键五元素序列 | 改变每试次正确序列数/休息，保持总正确序列量；休息后两组用相同测试条件 | 训练末有间隔条件表现优势，同条件后测组间表现未显示相应学习优势。用于区分练习暴露量、瞬时状态与保持 | 后测前是 15 分钟休息，不是跨日保持；简单运动任务。其“学习在线发生”解释不是整段双手音乐的已证事实 |
| **S5** Hamond, Himonides & Welch, *The nature of feedback in higher education studio-based piano learning and teaching with the use of digital technology*. [出版机构记录](https://intellectdiscover.com/content/journals/10.1386/jmte_00015_1)、[UCL 作者接收稿](https://discovery.ucl.ac.uk/id/eprint/10118587/3/Himonides_The%20nature%20of%20feedback%20in%20higher%20education%20studio-based%20piano%20learning%20and%20teaching%20with%20the%20use%20of%20digital%20technology1_AAM.pdf)，DOI `10.1386/jmte_00015_1` | 卷 13(1)，2020；网站 Online **2020-08-01**、Received **2020-04-02**、Accepted **2020-09-03**，顺序不一致，保留而不擅自纠正；作者稿全文 | **直接钢琴**；巴西高教 3 组师生、各两节课；已背奏的古典奏鸣曲乐章 | 探索性行动/案例研究，电钢琴 MIDI、REAPER 回放与可视化、访谈；研究者操作技术，无随机对照 | 主题分析显示技术可帮助澄清讨论与表现意识，三案例参与方式不同。支持测“看懂并能行动”，不支持自动诊断有效性结论 | 教师中介、研究者操作与无人自学差距大；不是延迟保持/因果增益研究。本产品验证不复制其录像采集 |

### 2.2 事件测量、低触控与单例方法

| 编号、作者与原始来源 | 日期与状态 | 人群、n 与任务 | 设计/比较 | 结果与本票用途 | 局限 |
| --- | --- | --- | --- | --- | --- |
| **S6** Nakamura, Ono, Sagayama & Watanabe, *A Stochastic Temporal Model of Polyphonic MIDI Performance with Ornaments*. [作者稿及版本](https://arxiv.org/abs/1404.2314)、[全文](https://arxiv.org/pdf/1404.2314)，期刊 DOI `10.1080/09298215.2015.1078819` | 作者稿首版 **2014-04-08**、v2 **2016-08-03**；期刊 44(4)，2015，精确刊出/接收日本轮未核实；核验 v2 全文 | **直接钢琴测量**；3 位演奏者、4 首含装饰音的材料，练习中有错音、重复、跳跃；人工标记音符对应 | 装饰音 HMM 与无装饰音模型、其他匹配方法；在线/离线分开评估 | 表 4 离线带装饰模型音符匹配错误率分曲为 2.67%、1.41%、0.87%、6.96%，均低于无装饰模型。可借用**独立人工对应、分材料错误率和不确定项**的验证方式 | 模糊/未匹配音不进入匹配错误率分母，需另报覆盖率；n/曲目小。**本票不提议实现 HMM 或 Rubato 追谱**；研究模型结果不是本产品精度 |
| **S7** Goebl, *Melody lead in piano performance: Expressive device or artifact?*. [作者/机构全文](https://iwk.mdw.ac.at/goebl/papers/Goebl_JASA2001_melodyLead.pdf)，DOI `10.1121/1.1376133` | Received **2000-07-03**、Revised **2001-03-02**、Accepted **2001-04-06**；JASA 110(1)，**2001-07**，日未知；全文 | **直接钢琴测量**；22 位熟练钢琴者，肖邦两段；计算机监测三角钢琴 | 对比锤弦发声时点与推算的指键接触时点，检查速度相关的时点差 | 旋律在锤弦层面的提前在指键层面大幅减小，支持机械/力度贡献。说明“哪个时点”是测量定义的一部分 | 设备和推算模型特定；论文也指出电子键盘特性有制造商差异。不能把原琴的补偿公式当所有 USB/BLE 电钢琴已校准的通用真值 |
| **S8** Hart/NASA, *NASA-Task Load Index (NASA-TLX); 20 Years Later*. [NASA 方法全文](https://www.nasa.gov/wp-content/uploads/2026/01/hfes-2006-paper.pdf)、[官方施测材料](https://human-factors.arc.nasa.gov/groups/tlx/tlxpaperpencil.php)，DOI `10.1177/154193120605000909` | **2006** HFES 方法论文；精确出版/接收日本轮未核实；全文。URL 的 2026 目录不是论文年份 | **通用方法**；作者对 550 个应用/评述的调查，不是 550 人的新实验 | 六维：心理、身体、时间需求，表现、努力、挫折；Raw TLX 省略两两权重，平均/求和评分 | 可把工作负担从任务成功率中分离。作者所汇总 29 个 raw/weighted 比较的敏感性结果混合，不能假定完全等价 | 不测钢琴学习或诊断精度，无本产品通用通过分。改为单题或自行译改应标“自定义负担问题”，不能继续冒称完整 TLX |
| **S9** ISO, *ISO 9241-11:2018 — Usability: Definitions and concepts*. [官方公开范围](https://www.iso.org/standard/63500.html) | 第二版 **2018-03**；只核验官方公开记录/范围，**非全文** | **通用方法**；n/任务/效应不适用 | 指定用户在指定使用情境完成指定目标的 effectiveness、efficiency、satisfaction | 可以据此把“做得到”“操作代价”“是否满意”分别操作化，而不是只问喜不喜欢 | 不给本产品周期、样本量或成功阈值；不声称正式标准符合性 |
| **S10** Mark, Gudith & Klocke, *The Cost of Interrupted Work: More Speed and Stress*. [作者/机构全文](https://ics.uci.edu/~gmark/chi08-mark.pdf)，DOI `10.1145/1357054.1357072` | **CHI 2008**；精确出版/接收日本轮未核实；全文 | **非音乐 HCI**；48 位成人、主要为大学生；模拟办公室邮件任务 | 同人平衡无/同情境/异情境打断，电话/IM 为组间因素；计任务时间、错误和改版 TLX | 被打断条件扣除打断时间后完成更快，错误差异不显著，但压力、挫折、时间压力、努力更高。支持同时报效率与负担 | 办公室任务不是钢琴；不能从该研究推最优反馈频率，扣除打断后的时间也不是完整日常时间成本 |
| **S11** Kratochwill et al./WWC, *Single-case designs technical documentation*, [原始方法文档](https://ies.ed.gov/ncee/wwc/Docs/ReferenceResources/wwc_scd.pdf)；[当前官方 Handbook v5](https://ies.ed.gov/ncee/wwc/Docs/referenceresources/Final_WWC-HandbookVer5_0-0-508.pdf) 作版本核对 | 原始方法 **2010-06**；v5 **2022-08**、Revised **2022-12**；全文 | **通用教育研究方法**；n/单一实验结果不适用 | 撤回、交替处理、多基线等设计及内在效度/残留处理效应讨论 | 原始文档明确：结果不可能逆转时不宜 ABAB。可借用前瞻时间序列、错开引入与重复验证的设计逻辑 | 多基线的单位需足够独立；钢琴策略跨材料传播会破坏该条件。这里不采用 WWC 数量门槛，也不声称个人试用满足任何版本正式因果证据标准 |

### 2.3 证据冲突与不可合并的结论

- **同人设计不等于同材料撤回设计**：S1 给不同旋律分配不同条件，不是先在同一旋律 A 学完，再让 B 在“未学习状态”重做。其方法可提示材料平衡，但不能消除本产品的组块共享与策略迁移。[S1] [S11]
- **交错不是稳定、普遍的器乐增益**：S1 的简单钢琴材料与 S2 的进阶单簧管评分并不一致地提供强证据；S2 的零结果和评者差异应与有利结果一起保留。[S1] [S2]
- **休息即时表现与持久学习分开**：S3/S4 对一些“休息时学得更多”的解释提供反证，但它们不是跨夜双手曲目研究，不否定休息的舒适、自主节奏或流程价值。本票据此约束测量，不重新选择休息参数。[S3] [S4]
- **对齐与反馈不是同一效度**：S6 可示范事件对应验证；S5 的教学案例不能为无人自动教练提供误诊率。S7 进一步限制把硬件 MIDI 数字直接当音色、机械控制或左右手“好坏”的解释。[S5] [S6] [S7]
- **快、喜欢、不费力不可互代**：S10 的效率/负担分离与 S8/S9 的不同构念提醒我们：用户为赶流程而加速操作也可能掩盖负担；这些非音乐方法不是钢琴专用量表。[S8] [S9] [S10]

## 3. 当前代码能观测什么，尚未证明什么

以下均为**固定基线源码/测试的静态核验**，本研究未执行测试、未接真实电钢琴；“有测试断言”不表示本轮重新运行通过，更不表示人体验或教学收益已验证。

### 3.1 已有数据与必要缺口

| 基线事实与不可变源码 | 可以用于什么 | 不能据此声称什么 / 需后续决定的采集 |
| --- | --- | --- |
| [Practice Event schema，20–67 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/persistence/storagePort.ts#L20-L67) 有 piece/fingerprint、session、日期/时区、boutKind、坐标、Practice Mode、speedMultiplier、durationSec、passCount、wasColdFirstPass、scaffoldingLevel、EHS、autoGrade、Hard override | 按作品、位置、手别、速度、提示条件和日期分层；识别 chunk/bridge/cold-probe | 没有实验条件、实际睡眠、谱外/应用外练习、既往熟悉度、用户目标、硬件/浏览器/算法版本。日期和 cold 标志不验证“没有热身、提示或间隔练习” |
| 同一 schema 有 fluency：pitchAccuracy、停顿/接缝、timingCv、stall、按谱推断的左右手故障比例、分支误入、reanchor；measureFaultCounts 有 missed/extra/hesitations | 本地 bout 聚合、问题位置索引、分层描述；候选保持指标的输入 | 聚合数字不是独立真值，缺少逐音对应、原始时间残差和有效分母。MIDI 不识别实际使用哪根手指；谱的 Hand Assignment 不等于动作观测 |
| acoustic 可保存 timing/voicing/articulation/pedal/hand-sync 部分统计，coachTakeaway 保存字符串；[允许的 Hard/教练回填方法，164–167 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/persistence/storagePort.ts#L164-L167) | 检查显示、回填到正确事件、下次召回；描述反馈内容 | 没有用户是否看懂、是否接受、是否执行、合理拒绝、撤销反馈的记录。不能从字段名 acoustic 推断已测完整实际声音，也不能把外部模型回填文字当正确性证明 |
| [bout 事件构建，342–367 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/guided/boutEvaluation.ts#L342-L367)：durationSec 由结束与 startedAtMs 差计算，此路径 passCount 写 1 | 描述一次被持久化 bout 的时间与计数 | 不直接等于全会话有效弹奏时间、所有 Stage 0 尝试或音符暴露量；缺少弹奏、等待、休息、看反馈与人工暂停的独立时间分解 |
| [跨日 cold-probe 判定，295–308 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/coldStartProbe.ts#L295-L308) 用换日且 ≥8h；[普通 chunk 的标志路径，311–318 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/guided/boutEvaluation.ts#L311-L318) 不完全相同；[reducer 再检查换日/≥8h/cold 标志，531–540 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/motorFsrs.ts#L531-L540) | 验证当前软件的日期 gate 与重放规则 | “睡眠 gate”是软件代理规则，不是实际睡眠测量；8h 是当前实现规则，不是本报告证明的最佳实验间隔或学习阈值 |
| [MIDI 事件类型，1–23 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/webMidi.ts#L1-L23) 有 source、port、channel、NoteOn/Off、velocity、sustain、时间戳；[session capture，9–32 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/midiSessionCapture.ts#L9-L32) 按 continuous/waiting 与 playing/paused 过滤 | 在一次会话内检查输入与片段归属；分离模式 | 输入到达时点不是琴的声学起音时点；原始事件不在 Practice Event 中。既有 JSON 聚合备份不足以事后重算新的对齐/诊断规则 |
| [环形缓存，11–44 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/midiRingBuffer.ts#L11-L44) 为会话内固定容量 32,768；停止会清 capture | 容量/窗口/停止清理契约测试 | 不是持久原始 MIDI 研究数据集。若要独立审核需用户同意另行本地导出/标注；本报告不实施此采集 |
| [Bounded Window Attribution API，31–82 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/boundedAttribution.ts#L31-L82)、[实现窗口/过滤，386–478 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/boundedAttribution.ts#L386-L478) 可返回 matched/missed/extra、起始校准、豁免数、停顿；按谱时间与速度建立窗口并有限重锚 | 验证稳速边界、豁免、重锚和错误归属；区分校准与局部时差 | 窗口/阈值目前是算法参数，不是人类表现标准；被校准或重锚消除的偏移需单独观察，不应全算学习改善。注释的性能目标不代替实测 |
| [pitchAccuracy 公式，831–835 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/boundedAttribution.ts#L831-L835) 为 `matched / (matched + missed + extra)` | 固定定义后同条件描述；同时保留三项分量 | 替代错音可能贡献一个漏音与一个额外音；这不是独立测得的“乐谱音高正确率”。不能隐藏分母、只筛全正确试次或用该比例替代诊断 precision/recall |

### 3.2 UI 测试与 simulation harness：已覆盖行为，不是体验结论

指定核验的 [Guided follow-ups 测试](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/tests/guidedFollowupsUi.test.ts) 使用 jsdom、模拟 MIDI、假音频/时钟、内存存储与模型返回：

- [275–400 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/tests/guidedFollowupsUi.test.ts#L275-L400)：Active Rotation Pool 可进入下一轮、轮次标签更新；“结束并小结”与“返回自由模式”的两阶段退出；Quick Triage 不无限循环。**未测**真实用户能否预判何时结束、C8 操作是否顺手、轮换是否打断注意。
- [403–488 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/tests/guidedFollowupsUi.test.ts#L403-L488)：performanceDateKey、倒计时/间隔约束及作品切换不串状态。**未测**倒计时是否被正确理解或造成压力。
- [490–668 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/tests/guidedFollowupsUi.test.ts#L490-L668)：先写本地模板 takeaway，异步模型结果只升级原 eventId，不污染后续事件，并在下轮 Audiation 召回。**未测**诊断是否正确、用户是否记得/接受/执行 takeaway；示例字符串断言不是音乐效果验证。
- [跨日 MVP E2E 场景](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/tests/guidedSessionMvpE2e.test.ts#L235-L388) 通过注入时钟和演奏事件验证跨日流程。时间推进和稳定输入不代表实际睡眠、保持或真实次日操作。

[simulation harness 公共字段，3–25 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/simulatedMidiHarness.ts#L3-L25) 支持 speedMultiplier、两手基准 velocity、velocity/timing jitter、BLE burst、entryLatency、wrongNoteAtSteps、missedStepIndices、hesitationAtSteps、sustainEvents、switchBranchOverrideMidis；[API，98–104 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/simulatedMidiHarness.ts#L98-L104) 有 play/stop/strike/command。

两个容易误报的覆盖范围：

1. [61–75 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/simulatedMidiHarness.ts#L61-L75) 的 `wrongNoteAtSteps` **额外插入一个音，仍会弹正确步骤**，不能把已有该字段的测试叫“错音替代测试”。
2. [57–60 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/simulatedMidiHarness.ts#L57-L60) 的 `missedStepIndices` **漏掉整个 Practice Step**，不自动覆盖和弦只漏一个音。抖动也来自[固定序列，32–33 行](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/midi/simulatedMidiHarness.ts#L32-L33)，不是人体误差分布。

因此，可复用它做契约/边界回归，但不能把生成器已知参数与分析器输出的一致当作真实演奏诊断效度。真实部分漏音、重复同音、错误替代、漏/多音混合、重复段歧义、设备丢包与演奏意图仍需独立样本。[S6] [S7]

## 4. 候选协议：按问题选择，不合并成一次大试用

### A. 系统行为与诊断的本地验收台

**问题**：是否正确采集、归属、分类和显示，而不是练琴更有效？

- 固定谱版本/指法/片段、代码版本、Practice Mode、Speed Multiplier、提示状态和输入配置。保留可复现的事件 fixture 及预期对应；模拟已能覆盖的条件与尚无 fixture 的条件分别列清。
- 对真实电钢琴片段建立**独立对应真值**：每个演奏 NoteOn 对应谱中某次出现、插入音或不确定项；谱音注明漏音；同音重击、和弦、重复段不要只按数组下标 zip。必要时人工复核/第二标注者裁决，保留分歧，不把困难项悄悄排除。[S6]
- 分四层报告：采集丢失/重复/时间戳异常；事件对应错误与不确定覆盖率；missed/extra/hesitation 分类的混淆、precision/recall；最终反馈事实和建议是否超出数据。各类错误分别统计，并保留“拒绝下诊断/证据不足”的路径。
- 若标注者只能看谱和 MIDI，其真值也是**事件层真值**，无法标定完整音色、身体紧张或音乐审美。对声响判断可由用户在琴上当场听辨，是否另需专业审核留待用户决定；不新增麦克风/录像采集。[S5] [S7]
- 时间误差同时保留毫秒和相对拍/IOI 单位；起始偏移、全局速度漂移、局部节奏差与和弦散开分别报告。先校验对应再算时差；不把未匹配音赋任意时差，也不默认把实际表达性异步认作错误。[S6] [S7]

**代价/局限**：模拟部分用户负担低；真实片段与独立标注成本较高。开发/调阈材料与验收材料应分开，否则误差率乐观。同一数据反复运行证明计算可重复，不证明诊断正确。**通过标准**须按误报/漏报成本及支持的材料、速度、设备范围另定，不复制 S6 的百分比。

### B. 单人真实谱架的形成性体验验证

**问题**：这位用户能否在正常琴上自主完成主流程，知道下一步做什么，不被界面迫使管理系统？

候选任务覆盖：首次/下次进入 → 确认推荐内容/原因 → 修改组块或速度 → 完成轮换 → 休息/跳过/暂停与恢复 → 理解反馈并选下一遍行动 → 结束 → 下次找到续练内容。错误恢复和返回 Free Studio 兼容可作为补充，不重做 Free Studio。

| 构念 | 候选观察指标 | 解释与边界 |
| --- | --- | --- |
| 有效性 | 无帮助完成/未完成、误入状态、求助、错误恢复和放弃原因 | 任务“完成”的定义需先写；自动跳到下个状态不一定表示用户理解 |
| 低触控效率 | 手离开琴键操作屏幕次数、主动/被迫操作、界面操作时间、重新开始有效弹奏的等待；一次会话完整时间 | 不把主动休息和被迫 UI 打断混为一项，也不把触控少自动解释为注意负担低；现有 Practice Event 不提供这些值 |
| 工作负担/满意 | 会后可选 Raw TLX 或明确标名的自定义短问题；满意与继续使用意愿独立记录 | 问卷本身有成本。完整/简化版本、中文措辞、频率和评分方式须用户决定；不现场每遍逼填量表。[S8] [S9] |
| 反馈可行动性 | 用户能否说清“哪里发生了什么、下一遍试什么、怎样听/看出是否做到”；实际选行动、忽略、合理拒绝与原因 | 可用观察编码，不强制合并成分数。看到红点、复述模型句子、点击继续不是成功；下遍变化也不立即证明建议因果有效。[S5] |
| 下次续练 | 能否识别推荐与上次记录、是否能纠正建议、恢复的操作/理解成本 | 认出作品不等于认出应练目标；自动召回字符串不证明被用户记住 |

可选本地手工勾记/会后极短日志；不录音录像也能先暴露阻塞。演奏时持续 think-aloud 会改变注意任务，可改为自然演奏后回顾；这里是减少测量干扰的**协议假设**，不是已证最优方法。支持“用户先判断再看系统”的方案也只能先测试额外负担及理解，不冒称它已改善保持。

**代价/局限**：招募成本低，能发现显著失败；观察者、首次新鲜感、产品熟悉度会改变表现。界面先后体验可平衡/换等价任务，但第二次天然更熟练，不能把熟悉界面后的改善全归产品。此协议支持个体可行性/迭代，**不支持普遍可用性比例或学习增益**。[S8] [S9] [S10] [S11]

### C. 前瞻个人跨日探测：先验证“能否测”

**问题**：在愿意承担的记录和测试成本下，能否获得可解释的延迟第一遍表现，而非最佳一遍？

- 前瞻指定目标材料及测试条件，保存完整时间序列；训练末表现、延迟保持和新条件迁移分别标记，避免事后挑最好一遍。
- 下一次正式练目标前，安排一次预定义的连续探测；探测时的谱、指法、节拍器、Audiation、反馈和速度固定并明示。**“冷”是目标材料没有预练/run-up，不要求身体未经舒适热身**；是否允许无关材料热身、如何记录，由用户决定。
- 用户决定间隔后，记录实际小时数与换日，不仅用 `wasColdFirstPass`。另记间隔内是否弹过目标/相关重复段、提示/预览、未完成或设备失败；不知道则标未知，不推断为零。
- 同材料按固定目标速度报告错误/停顿，必要时另有自选速度描述；固定速度表现与最高可弹速度不是同一终点。第一次探测后可以正常练，但不能拿热身后最好结果回填“冷”指标。
- 不删除失败尝试，只筛正确试次会掩盖速度–准确性取舍；同一音符的成千上万事件不是成千上万个独立参与者。[S1] [S2]

**代价/局限**：招募低、跨日遵循和完整记录成本高于一次体验测试；探测本身也会练熟目标。普通 before/after 轨迹会受自然学习、其他练习、材料变化影响，定位为**测量可行性和个人描述**，不称因果收益。实际睡眠信息若不采集，不作睡眠机制结论。[S1] [S3] [S4] [S11]

### D. 匹配新材料、固定条件的个人比较：可选更强设计

**问题**：如果用户愿意承担更多材料与延迟测试负担，Guided Session 与可信对照对这个人的表现差异是否值得继续研究？

- 多组新颖、相近难度的片段，分别固定分配为候选引导或对照；一个片段不在练熟后再切换到另一训练条件。以新配对材料重复，平衡条件先后/会话位置，并记录分配规则。
- 对照可以是正常自主练习或同样输入记录/节拍器但没有候选引导；两者回答不同问题，不能替用户选。包括材料基线、训练末、独立延迟无候选反馈测试；迁移另用预定义未练片段/情境，不能把熟练段提速重新命名为迁移。
- 若比较“同样可支配分钟内的收益”，等完整 session 时间是相关估计量；若比较“同样演奏暴露下的差异”，则要控制有效演奏/次数。休息、反馈阅读和速度不同，会使等分钟、等重复、等音符量无法同时自动成立。先选估计目标，再报告两种成本，不只挑有利的那一种。[S2] [S4]
- 相邻 Motor Chunk、Passage Cluster 的重复材料不能当完全独立的新样本；目标策略还可能迁移到对照材料。盲化人工评者/匿名条件标签有助于减少评分偏倚，但用户不能对所用界面盲化。[S2] [S6]

**代价/局限**：需要更多新材料、延迟遵循与匹配工作；减少同材料 carry-over，不消除一般技能迁移、难度差异和时间趋势。能支持有限的个人材料比较，不支持群体宣传。若选择多基线错开引入，也须检查材料/行为独立性；普通练琴很难保证，不能仅靠多画几条曲线宣称因果。[S1] [S11]

**明确不建议**：以同一块“先 A 练几遍、再 B 练几遍”、隔天 AB/BA 或 ABAB 回退作为学习效益结论。学习状态不能假定被 washout 清空。相同确定性输入的硬件/算法 benchmark 不涉及人的学习，可重复比较；同人的 UI 可用性先后比较则仍需处理界面熟悉度。[S11]

## 5. 主张—证据审计与验收前的控制项

| 想说的主张 | 目前可支持 | 不可越过的边界 / 所需证据 |
| --- | --- | --- |
| “下一轮/异步反馈/跨日重放正确” | 基线测试有相关断言 | 需执行版本化回归才说本轮通过；仍非真实操作/保持验证 |
| “反馈指出了正确错误” | 算法有 matched/missed/extra 输出 | 独立事件对应及标签审核、覆盖率、误报/漏报；不能自我生成自我打分 |
| “更省操作、更好用” | 可在琴上形成性观察具体阻塞 | 定义任务与完整操作成本，独立记录工作负担；只报触控数或满意不够。[S8] [S9] [S10] |
| “反馈能用” | takeaway 可保存和召回 | 理解、具体行动与合理拒绝的真实观察；事实正确、建议合理、用户采纳是三层问题。[S5] |
| “练得更牢” | 可规划独立延迟测试 | 标准化条件、失败分母、间隔与练习暴露；自动评级、S 或睡眠 gate 不是外部验收真值。[S1] [S2] [S3] [S4] |
| “能迁移/普遍有效” | 当前无相应实证验收 | 未练目标/情境和更强研究设计；N=1、模拟 MIDI、同片段最佳表现不能替代。[S1] [S11] |

候选协议开始前需冻结以下条目，不满足时记录偏差，不默默把观测当可比：

1. **材料与熟悉度**：谱版本、指法、边界、重复段关联、手别、既往学习/视奏经验；基线测试本身会带来熟悉度。
2. **速度与表现**：目标/实际速度、谱内变速；固定速度准确性与自选速度分开。不要只用 `speedMultiplier` 假定实际演奏同速；当前聚合不足时明确测不到。
3. **练习量与状态**：完整时间、有效弹奏、尝试/音符量、休息/反馈/暂停时间；训练末前的疲劳和测试前准备机会。同时间不等暴露，同暴露不等用时。[S3] [S4]
4. **测试支持**：谱/指法、节拍器、Audiation、peek、EHS、伴奏是否保留；按测试目的固定。提示版本变化的表现不是同条件保持；不能拿有提示测试证明无提示独立演奏。
5. **间隔与外部活动**：实际间隔、目标/相似材料额外练习、漏测/迟测原因；实际睡眠若不采集则未知。
6. **测量版本**：设备、USB/BLE、浏览器/输入端口、代码/规则/窗口版本、标注手册；校准与对齐的变化不混入学习趋势。[S6] [S7]
7. **隐私及记录边界**：候选最小层是聚合事件加少量手工情境；更强层是自愿本地原始 MIDI 与标注。二者回答能力不同，保存/导出/删除范围须先同意；不以“本地优先”推断无需说明采集。网络/外部模型边界作为工程验收，不以学习论文背书。
8. **异常与统计单位**：失败/中途停止/设备故障的分类及分母先定；个体、片段、会话与音符层不混作独立样本。不要事后选择有利指标/评者，描述不确定区间与无法解释的偏差。[S1] [S2] [S6] [S11]

可行分期是：**先确定主张和可接受记录 → 行为/测量台 → 真实主流程形成性验证 → 可选个人延迟探测 → 仅在愿意承担时做匹配材料比较**。这是成本递进的候选路线，是否合并、先后、做至哪一层由用户决定；没有替用户设天数、每天额外分钟或通过分数。

## 6. 搜索覆盖、限制与下一轮问题

研究首先将完整多步问题交给 Exa Agent（run `agent_run_19935533b73d4e77a4e7e28c99b933e7`，已完成），再用 `web.run` 对出版机构、作者/机构稿、NASA、ISO、IES 原站做关键条目复核，并直接读取可访问的原文。Exa 输出不是证据本身；例如它初报的 S1/S2 出版日已按当前出版机构全文改为 **2013-03-19 / 2016-08-18**。部分网页 `web.run open` 失败，以原站 HTTP/作者稿及 Exa 的原文抓取补核；未核实精确日期显式保留未知。

覆盖：钢琴/器乐的 acquisition–retention、MIDI 对应和时点定义、工作负担/中断、可用性构念及单例设计；也检查了所给的休息/AI 文献指针。本报告只保留与测量决策直接相关的 11 组核心来源，不重复另一研究票的反馈机制或调度机制综述。未做系统综述、预注册检索或元分析；没有据此断言“不存在更多证据”。S9 仅官方公开范围；S5 日期元数据矛盾未解决；其余精确日期未知项不凭索引补全。

目前未验证：真实设备匹配精度、无人自学反馈理解/行为改变、完整主流程负担、个人延迟测量遵循、迁移和任何群体学习效益。原文中的特定时长、百分比、样本规模只是方法实例，不是产品默认或成功门槛。

**需下一轮由用户作答的五个问题：**

1. 首轮想验收哪种主张：主流程更清楚/省操作、反馈事实可信且能行动，还是愿意同时试一次独立延迟测量？哪项失败必须优先停止/修正？
2. 愿承担什么测试节奏和额外负担：首次/会后短记录、下一次练目标前探测，还是更多新匹配材料？具体周期、间隔及每次额外时间由你定。
3. 允许保存哪些数据：只用现有聚合与手工情境，还是自愿本地原始 MIDI/对应标注？是否接受另一人审核，保存多久、谁可看、如何删除？
4. 延迟测试的目标是什么：固定速度、指定手别/提示下的错误与停顿，还是独立无提示演奏？怎样处理热身、peek、间隔额外练习和中途失败？
5. 对比对象及代价怎么界定：正常自主练习还是同记录器但无候选引导；相同可支配时间还是相同演奏暴露？触控、负担、反馈误报/漏报和保持的成功/停止阈值各是什么？

[S1]: https://link.springer.com/article/10.3758/s13421-013-0311-z
[S2]: https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2016.01251/full
[S3]: https://pmc.ncbi.nlm.nih.gov/articles/PMC12595466/
[S4]: https://www.nature.com/articles/s41598-026-52702-5
[S5]: https://intellectdiscover.com/content/journals/10.1386/jmte_00015_1
[S6]: https://arxiv.org/abs/1404.2314
[S7]: https://iwk.mdw.ac.at/goebl/papers/Goebl_JASA2001_melodyLead.pdf
[S8]: https://www.nasa.gov/wp-content/uploads/2026/01/hfes-2006-paper.pdf
[S9]: https://www.iso.org/standard/63500.html
[S10]: https://ics.uci.edu/~gmark/chi08-mark.pdf
[S11]: https://ies.ed.gov/ncee/wwc/Docs/ReferenceResources/wwc_scd.pdf
