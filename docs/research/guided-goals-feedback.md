# 自主练琴的目标选择、自评与可行动反馈：证据审计

**研究票**：[调研：自主练琴的目标选择、自评与可行动反馈](https://github.com/sunstrikes/auto-fingering/issues/40)

**地图**：[Wayfinder: Guided Session 练习体验优化与验证路线](https://github.com/sunstrikes/auto-fingering/issues/39)

**检索截止**：2026-12-04（Asia/Shanghai）。**代码基线**：`aa13e40f02fceb34753fdae6743043d0da7b6969`，2026-12-03。

**定位**：研究资产，不是实现 Spec；只提出候选比较，不替人选择目标、负担、反馈政策或成功阈值。

## 1. 问题与简答

问题是：连接 Web MIDI 电钢琴的进阶自学者，怎样在启动/续练时知道练什么、反馈后知道怎么练，同时保留自己的判断，且不增加谱架触控与注意力负担？

1. **目标、诊断和动作不能用“练了多久/多少遍”代替。**真实进阶钢琴的次日保持研究显示，练习质量与保持排序关联，而时间/总遍数不关联；管乐随机实验支持一组自我调节教学方法，但不能推导“加一个目标输入框”有效。[R01][R02]
2. **“我觉得更好”“判断更准”“弹得更好”“次日还会”是不同结果。**真实 Disklavier 研究中回听组的自评改善，外部专业评分没有显著改善；儿童器乐自评教学亦未显示清晰收益。不能强制每回合自评，也不能据此取消自评。[R04][R06]
3. **自动反馈可以帮助，也可能只给了评价而没有足够纠正信息。**精确误差反馈帮助了一个高难钢琴运动任务，但不是完整乐曲或跨日保持证据；非音乐研究中选择反馈时机的经典正结果，受到较大样本零结果挑战。没有可直接移植的“每三回合”“先自评”“延迟多少秒”最优值。[R07][R10][R11]
4. **现有产品不是没有目标和行动提示。**启动卡已有范围、时间、队列和排课摘要；External-Focus Coach 已有“下一遍听觉目标”，并持久化为上次要点。下一步应验证这些信息是否可理解、可信、能被采用/纠正，而不是先假定缺失再加问卷。（代码事实见 §3。）
5. **Mao 2026 是三波观察性论文，不是因果实验。**实际当前全文可读，发表日期为 2026-11-23；早期缓存仍显示已接收摘要。全文的个体内反馈使用→自我调节估计不显著；作者提出“先判断再看系统”的产品建议不等于该交互已经被检验。[R12] 本报告不据此要求额外问卷。

## 2. 来源矩阵与发表状态

证据分类：**P**＝直接钢琴；**I**＝其他/混合器乐；**M**＝非音乐运动外推。它们不是统一质量等级：大样本相关性仍不是因果证据，小样本真实曲目也可能比大样本简单任务更接近使用情境。

核验深度：**FT**＝读到并核验正文相关方法/结果；**A**＝仅核验出版者摘要/记录。未注明的 received/accepted/具体卷期日期均为**未知**，不是等于发表日。除特别标注外均为已发表期刊文章；未做全体来源的撤稿注册库审计。

### 2.1 文献、日期和原始来源

| 编号 | 作者、准确标题、一手入口 | 日期、状态与核验深度 |
|---|---|---|
| R01 | Robert A. Duke, Amy L. Simmons, Carla Davis Cash；*It's Not How Much; It's How: Characteristics of Practice Behavior and Retention of Performance Skills*；[SAGE / DOI 10.1177/0022429408328851][R01] | 首次在线 2009-01-01；2009 年 1 月卷期；**A**。不把第三方扫描本视为出版状态权威。 |
| R02 | Peter Miksza；*The effect of self-regulation instruction on the performance achievement, musical self-efficacy, and practicing of advanced wind players*；[SAGE / DOI 10.1177/0305735613500832][R02] | 首次在线 2013-10-08，卷期 2015，43(2)；**A**。出版记录另列 2016 年更正，正文未取得，故不转录未核验精确统计或假定更正无关。 |
| R03 | Margaret S. Osborne, Gary E. McPherson, Peter Miksza, Paul Evans；*Using a microanalysis intervention to examine shifts in musicians' self-regulated learning*；[DOI 10.1177/0305735620915265][R03]、[墨尔本大学作者稿][R03-full] | 首次在线 2020-05-13；作者稿标为 accepted version；期刊已发表；**FT**。不能把仓储上传日期当实验日期。 |
| R04 | Michael P. Hewitt；*The Impact of Self-Evaluation Instruction on Student Self-Evaluation, Music Performance, and Self-Evaluation Accuracy*；[SAGE / DOI 10.1177/0022429410391541][R04] | 首次在线 2010-12-16；卷期 2011 年 4 月，59(1)；**A**。 |
| R05 | Luciana Hamond, Evangelos Himonides, Graham Welch；*The nature of feedback in higher education studio-based piano learning and teaching with the use of digital technology*；[出版者 / DOI 10.1386/jmte_00015_1][R05]、[UCL 作者稿][R05-full] | 卷期 2020 年 8 月，13(1)；**FT**。出版站同时列 online 2020-08-01、accepted 2020-09-03，先后矛盾；记录原状，不据此重建接收/出版过程。 |
| R06 | Manfred Nusseck, Friederike Wild, Christoph Sischka, Claudia Spahn；*Effects of audio feedback interventions with the Disklavier on the performance of piano students*；[Frontiers / DOI 10.3389/fpsyg.2025.1568021][R06] | 收稿 2025-01-28，接收 2025-04-14；当前完整 HTML 与 PDF 标发表 2025-05-01；部分检索缓存标 4 月 30 日；**FT**，采用完整出版正文日期。 |
| R07 | Yudai Kimoto, Masato Hirano, Shinichi Furuya；*Decomposition of a complex motor skill with precise error feedback and intensive training breaks expertise ceiling*；[Nature / DOI 10.1038/s42003-025-07562-6][R07] | 收稿 2024-03-22，接收 2025-01-15，发表/Version of Record 2025-01-24；**FT**。 |
| R08 | Bruno H. Repp；*The Art of Inaccuracy: Why Pianists' Errors Are Difficult to Hear*；[原出版论文 / DOI 10.2307/40285716][R08] | 1996，*Music Perception* 14(2)；原始具体日、单独 online 日未知；**A**。不把检索器的 1 月 1 日占位当准确日期。 |
| R09 | Adina Mornell, Gabriele Wulf；*Adopting an External Focus of Attention Enhances Musical Performance*；[DOI 10.1177/0022429418801573][R09]、[作者所在大学托管全文][R09-full] | 2019，66(4):375–391；作者 PDF 标版权/研究文章 2018，具体首次 online 日未核验；**FT**。 |
| R10 | Suzete Chiviacowsky, Gabriele Wulf；*Self-Controlled Feedback: Does it Enhance Learning Because Performers Get Feedback When They Need It?*；[出版者 / DOI 10.1080/02701367.2002.10609040][R10] | 2002 年 12 月，73(4):408–415；出版者后续 online posting 2013-02-26 不代表 2013 年实验；**A**，作者 PDF 未成功取得可读完整正文。 |
| R11 | Laura St. Germain, Brad McKay, Andrew Poskus, Allison P. Williams, Olena Leshchyshen, Sherry Feldman, Joshua G. A. Cashaback, Michael J. Carter；*Exercising choice over feedback schedules during practice is not advantageous for motor learning*；[Springer / DOI 10.3758/s13423-022-02170-5][R11]、[出版者 PDF][R11-full] | 在线 2022-09-26，卷期 2023；**FT**。作者明说实验未预注册，不写成“预注册复现”；有事前分析计划、公开数据与敏感性分析。 |
| R12 | Lan Mao；*AI-enabled practice feedback and self-regulated learning among Chinese applied piano undergraduates: a three-wave cross-lagged study*；[Frontiers / DOI 10.3389/fpsyg.2026.2044083][R12] | 收稿 2026-10-28，接收 2026-11-11；当前完整出版 HTML/metadata 标发表 2026-11-23、修改 2026-12-04，**FT**；与早期摘要缓存的状态冲突见 §2.3。 |

### 2.2 样本、任务、比较、结果与适用距离

| 来源 | 对象、n、任务 | 设计/比较 | 实际结果与结果类型 | 限制、相关性 |
|---|---|---|---|---|
| R01 / P | 17 名研究生/高年级钢琴专业生；肖斯塔科维奇协奏曲中困难三小节，指定速度 | 自主练到自认为次日能准确演奏；观察练习行为与次日质量排名 | 时间、总尝试数、完整尝试数与保持排名无显著关系；正确比例与较好排名关联（所有/完整尝试 r=-.51/-.71），错误次数 r=.48。负号因“更好＝排名数更小” | **次日保持，但相关性**；一段、n 小。不能推出零错误、固定成功遍数或停止阈值。 |
| R02 / I | 28 名大学进阶管乐演奏者；5 天视频教学；第 1/5 天各含演奏前后测与 20 分钟练习 | 随机：练习策略 vs 同策略＋专注、目标选择、计划、自评、休息/反思 | 两组均进步；控制首日增益后 SRL 组第 5 天增益更大，更多选择力度、奏法、诠释等细化目标 | **干预后表现，不是独立延迟保持**；多成分无法分离，非钢琴；更正详情未核验。 |
| R03 / P | 7 名大学一年级古典钢琴生；新考试曲目；第 4/8/12 周共每人 9 次日记 | 单组微分析日记干预，描述性能力分组；无未干预对照 | 监控行为的报告改善较明显；较高能力组反而列更少目标/策略；并未证实自评准确率或长期行为改变 | **过程描述**；成熟、曲目学习、教师提醒与日记混杂；日记约 10 分钟，不是低触控证据。 |
| R04 / I | 211 名 5–8 年级器乐学生；5 周 | 整班分配：自评教学、自评、不自评；各组均演奏并听范奏 | 作者报告自评教学对演奏与自评准确性影响很小；年级影响演奏 | **零/弱结果，不是等效证明**；较年轻、非个体随机、共同范奏可能影响结果。不能外推进阶钢琴“一律无需自评”。 |
| R05 / P | 巴西 3 对大学钢琴师生（共 6 人）；项目收集 6 节课、12 次访谈及 MIDI；背奏奏鸣曲乐章 | 探索性 action-case；每对 2 节，研究者操作技术；本文主要报告课堂视频分析 | 谱面、演奏与 MIDI 参数之间的反馈联系让课中焦点更清楚；参与程度随案例而异 | **质性意识/互动，不是保持或校准**；长期师生关系、研究者在场，不证明自主使用或不打断。 |
| R06 / P | 25 名进阶钢琴专业生，平均学琴 16.6 年；自备 1–2 分钟曲目；12 名专业外评者 | 准随机、性别平衡：回听 n=8；回听＋遥控速度/音量 n=9；读书 n=8；同场前后一次演奏 | 若干维度自评改善；两反馈组无显著差异；外部评分各维度无显著效果；未测次日保持 | **自评变化≠校准改善≠客观收益**；小组、短干预，先有 30 分钟遥控熟悉训练；不证明更复杂交互有收益。 |
| R07 / P | 全文合计 60 名熟练＋12 名不熟练者；双三度颤音任务取自肖邦 Op.25 No.6；实验 2 熟练者 n=24 | 重复/动作分解、误差反馈/无反馈；实验 2 随机每组 12 人，分解训练 600 次 | 熟练＋分解＋反馈组错序概率改善；实验 2 group×session χ²=6.0,p=.01。实验 1 原复合任务的时序误差未显著改善；不熟练反馈组亦无同样收益 | **当场狭窄运动任务**；不测跨日保持、完整曲目音乐性；不能抄 600 次/毫秒阈值，也不把全部时序结果说成反馈组特有效应。 |
| R08 / P | 10 名研究生钢琴生，4 首真实曲目各 3 次，>90,000 个 MIDI 音符；听辨另 n=8 | 谱面对齐分类＋独立听辨实验 | 错音多数在非旋律声部，部分合乎音乐上下文；8 人合计仅识别客观登记错误的 38% | **错误可听性，不是自评干预**；38% 不是每人的普遍错误识别率。谱面不匹配≠同样严重的音乐损害，更不等于原因已知。 |
| R09 / I（含钢琴） | 20 名熟练音乐学生（钢琴 11，另弦乐/打击/管乐等）；自选熟悉曲目 | 同人内顺序平衡：面向听众/表达声音的外部关注、动作/正确音符的内部关注、平常演奏；第二实验重新细化评价准则 | 外部关注音乐表达评分更高；第一实验技术精度无差异；第二实验外部优于内部，但技术精度对控制无显著优势 | **即时演奏**；第二实验是相同演奏的重新评价，不是新 n=20 复现；未测学习/保持，混合指令与期待可能混杂。 |
| R10 / M | 序列时序运动任务；成功取得的一手摘要中 n/人群细节未知 | 自选何时反馈 vs 相同反馈时序的 yoked（无选择）组 | 自选组延迟迁移较好；倾向在感觉成功后请求反馈 | **正结果、远外推**；延迟长度/效应量未核验，不据此设钢琴配额；自主性、信息选择与动机未充分分离。 |
| R11 / M | 健康成人，实验 1 n=152、实验 2 n=76，共 228；非优势手肘往返，空间/时长目标 | 选择 vs yoked；精确误差/方向等级/二元反馈；72 次训练中 24 次反馈；约 24h 无反馈保持/迁移 | 未见选择优势，也未改善误差估计；保持汇总 g=.05，90%CI[-.12,.23]。具体误差/等级反馈带来学习，二元反馈未见基线改善 | **明确较大样本反证，但非钢琴**；固定配额不等于自然按需；二元命中标准极严格、跨实验比较有局限；无事前最小重要效应，不能宣布普遍等效。 |
| R12 / P | 四川 3 校应用钢琴本科生；第 2/10/18 周 n=452/409/385，完整病例 385 | 三波观察；自报 AI 反馈使用、SRL、认知卸载；练习日志、期末评分；跨滞后及 within/between 分解 | 正的反馈↔SRL跨滞后关联并存负的卸载路径；个体内反馈→SRL b=.005,p=.915，个体间 b=.131,p<.001；反馈使用不直接预测期末评分 | **纵向关联，不是 RCT、不是横截面**；地区/专业样本、自报、流失、残余混杂，三波个体内精度有限；考试不是指定片段保持。 |

### 2.3 Mao 2026 的版本核验及解释纪律

初筛的 `web.run` 页面缓存仅有摘要，称最终排版即将公开；Research Topic 索引又有 11 月 22 日日期。**之后直接 GET 同一出版者 `/full` URL 获得完整正文**，页头、`citation_publication_date`、JSON-LD `datePublished` 均为 **2026-11-23**，`dateModified` 为 **2026-12-04**；完整页列 Methods、Results、Table 2。根代理独立读取该快照，并用另一路检索取得全文，确认当前可读。因而撤回“当前仅已接收/摘要可核验”的初筛结论；不拿早期缓存或索引日期代替实际版本。[R12]

审计快照（不是报告的第二个仓库资产）：`/tmp/auto-fingering-wayfinder-20261204/goals-primary/mao.html`，SHA-256 `1d018f18a106bddac5238d60c78640296b395447c3740099e1b5823250b686e8`。文章当前全文统计才被纳入上表；此冲突也说明检索代理声称“FT”不能免除独立主源核验。

关键不是用 p=.915 宣布“AI 无效”：论文自己指出三次测量限制个体内精度。**正的个体间差异不能证明一个人增加 AI 使用就会变好；不显著的个体内结果也不是没有作用的证明。**作者建议先让学习者判断，仍属于从观察结果提出的设计推论，未随机检验。不得把它写为必须输入问卷、自评通过才能开弹，或把“卸载”当可自动诊断的个人标签。[R12]

## 3. 当前代码事实：已有能力，不预设缺陷

下列链接固定到基线，不把旧地图的计划或 Glossary 中的宣称当作行为验证。此次不运行新实验、不改业务代码；测试文件说明已有行为覆盖的意图，**不证明学习有效性或真实谱架易用性**。

| 观察 | 基线代码证据 | 对本轮规划的含义 |
|---|---|---|
| 启动卡已有 15/25/40 分钟、Macro Section、重复杠杆摘要、最多 6 个队列项、组块/检索锚点编辑、快速分诊/冷启动入口，以及排课摘要 | [GuidedSessionLaunchCard L65–92、L147–225、L229–319](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/components/GuidedSessionLaunchCard.tsx#L65)；[sessionPlanner L618–659](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/guided/sessionPlanner.ts#L618) | 不说“没有计划/不知道下一块”是既定缺陷。需问用户能否把当前范围、开场冷检/中段池/接缝/尾声摘要转换成自己的优先目标。 |
| Practice Mode 由 App/控制器单独传递，不是启动卡自身新增的目标选择器 | [App L570–601](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/App.tsx#L570)；[controller L502–514](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/useGuidedSessionController.ts#L502) | “练哪只手/多久/哪块”与“这遍听什么算改善”有概念区别，但不要求一定增加独立 UI。 |
| GuidedBottomSlot 在休息期不由 App 挂载；有 Acoustic Profile、问题小节入口、重练/继续/看指法；满足条件时可“感觉发紧→标 Hard” | [App L884–913](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/App.tsx#L884)；[GuidedBottomSlot L54–99、L139–195](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/components/GuidedBottomSlot.tsx#L54) | 已有用户纠正/可行动入口；Hard 不是所有维度的自由诊断，也不是医疗评估。休息屏幕的零诊断政策属于实现事实，最佳学习时机仍待证。 |
| 声学摘要为自适应胶囊＋问题小节，热区进入指法/琴键视图，不显示全局 0–100 分；“≤3 秒可看懂”是注释设计意图 | [AcousticProfileSlot L27–91](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/components/AcousticProfileSlot.tsx#L27) | 不把注释当实测阅读时间，也不能把胶囊颜色当音乐性判决。 |
| 每个连续 bout 完成即生成本地模板；可按需 G 获取远程点评，另有每三 bout/结束 cadence；继续不等待远程 | [useExternalFocusCoach L128–214](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/useExternalFocusCoach.ts#L128)；[ExternalFocusCoachCard L47–90](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/components/ExternalFocusCoachCard.tsx#L47) | **远程 cadence ≠ 全部反馈密度**：减少远程调用不会自动减少本地提示。任何时机比较须说明是在变内容、可见性、远程润色还是全部反馈。 |
| Coach 已有 praise、最多两个小节化 sound cues、“下一遍听觉目标”；模板依据固定维度生成，并非开放诊断；空证据时仍有默认赞许和准备提速的听觉目标 | [templates L15–29、L64–96](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/coach/templates.ts#L15)；[payload L82–84、L170–238](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/coach/payload.ts#L82) | 不假定没有 next action；需验证默认赞许/提速语是否被误解为真实诊断或安全许可。结构 verifier 合格不等于指标/建议具音乐效度。 |
| 教练 verifier 限证据 ID、小节、最多 140 汉字，禁止身体动作词；这是软件/能力边界 | [verifier L7–14、L40–46、L120–135](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/coach/verifier.ts#L7) | 不借 R09 宣称所有身体讨论永远有害；此工具不观察动作，本轮也不增加动作诊断。两件事应分别解释。 |
| takeaway 由首条 cue＋下一遍目标压成单行，写 Practice Event 并归约到 chunk；异步远程返回仍更新原 event，不因已换块而写错目标；Audiation 显示“上次听觉要点” | [templates L107–136](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/coach/templates.ts#L107)；[persistence L262–296](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/guided/useGuidedPracticePersistence.ts#L262)；[controller L502–514](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/hooks/useGuidedSessionController.ts#L502)；[AudiationPrimingBar L104–117](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/src/components/AudiationPrimingBar.tsx#L104) | 不是从零增加跨日召回。需验证旧要点是否仍相关、有没有被采用或纠正；评估“无提示保持”时应另审计 probe 前可见信息，**此处不断言存在泄漏**。 |

约束兼容：[ADR 0002](https://github.com/sunstrikes/auto-fingering/blob/aa13e40f02fceb34753fdae6743043d0da7b6969/docs/adr/0002-interactive-practice-midi-waiting-loop.md) 规定 Practice Mode、MIDI 和 Free Studio 的 Waiting Mode/A-B Loop 分工。下述候选不要求重写这些契约，也不将 Waiting Mode 的逐步命中当成定速连续演奏诊断。

## 4. 论断审计：双向质疑

| 常见推断 | 可支持的较窄结论 | 相反方向也须防止的误读 |
|---|---|---|
| “自我调节有效，所以每遍必须填写自评” | 教学组合/日记可能促进细化目标与监控；没有低负担单题界面因果试验。[R02][R03] | 弱/零结果不证明用户的自评无价值，亦不证明当前提示已足够。[R04] |
| “觉得更好＝反馈有效” | 自评、外评和保持分别测；回听可能改变注意或感受。[R06] | 外评不显著不等于回听无用；小组无法排除较小或长期收益。 |
| “系统检测到错＝系统知道该怎么纠正” | 谱面误差/时序偏差可成为证据，但原因、音乐意图、修正动作仍可争议。[R07][R08] | 不能因为 MIDI 不完整就否认精确信息对某些目标的价值。[R07] |
| “按需/少反馈一定改善学习” | 经典自选正结果并不稳固；较大样本时机选择零结果，反馈信息量更重要。[R10][R11] | 不证明必须强推全部反馈；减少打断、尊重自主仍可作为产品价值，需独立验收而不是伪装学习定律。 |
| “外部关注普遍最好，所以永远禁止身体词” | 熟练者即时表达受益，部分技术精度比较无差异；无延迟学习测验。[R09] | 不证明要把内部关注加回工具；无动作观察能力的安全边界仍成立，也不影响人类教师必要的技术讨论。 |
| “Mao 表明 AI 应先问卷，否则卸载损害学习” | 同时存在帮助/卸载关联；个体内证据不精确；作者的交互建议未被实验验证。[R12] | 也不能把个体间正关联用作增加 AI 调用或宣传有效的依据。 |

**反馈种类不可混算**：演奏自身声音、并行视觉误差、bout 后摘要、远程文字润色、次日要点召回是不同操纵。来源不能为现有 10–15 秒休息或 every-3-bouts 给出特定因果背书；本票没有评估休息巩固文献。也没有直接证据证明本地处理比云处理更有学习效益——本地/隐私优先是用户约束，不是科研结论。

## 5. 候选设计与评估选项（非已决方案）

优先级由人按主痛点、负担与边界决定。以下先比较现有能力的表达/理解，再考虑新增记录；不要求文本输入、问卷、录音或上传。

| 候选比较 | 证据动机（不是效果保证） | 可观察指标 | 成本/风险与尚待 HUMAN 决定 |
|---|---|---|---|
| **保持启动卡，测试“第一项＋为什么＋本次目标”是否能被理解**；必要时才试一行可更改目标/现有摘要重排 | SRL 细化目标，但目标数量非质量。[R02][R03] | 用户能否说出下一块、优先原因及“听什么算进步”；首次开弹耗时、纠正推荐的步骤；不把复述当学习效果 | 低成本可先口头观察，不必记录新字段；人选最优先的是薄弱点、音乐意图、演出期限还是保持。风险：解释冗余/自动化锚定。 |
| **同样反馈内容，先无负担心中自判 vs 当前直接查看**；若有必要才试可跳过的一键预估 | 自评不必准确；Mao 不能决定 gate。[R04][R06][R12] | 仅对预先定义的可观测目标测估计偏差、漏检/误报；完成率、被迫输入感；自信与准确率分开 | 中成本；自报会改变行为，不能用“系统分＝真值”校准音乐性。人决定是否记录、频率、能否完全跳过。 |
| **当前本地 cue＋G 润色 vs 摘要可收起/按需查看**；保持原休息边界 | 自选时机正/零结果并存，信息量与剂量须匹配。[R10][R11] | 反馈暴露次数、请求次数、继续延迟、打断回合；若主张学习收益另测无反馈次日保持 | 中高成本；不能把少看、少远程调用与少收到混同。人决定默认可见性、是否逐步隐藏；测试匹配内容/剂量，不直接搬 1/3 配额。 |
| **现有 takeaway vs 同一要点被学习者确认/纠正成一个具体下一遍实验**，比如仅改变聆听焦点 | 当前已有行动，可能需要验证适切性；精确信息有时比二元评价有价值。[R05][R07][R11] | 用户能否说明要尝试什么、是否真的实施；建议与本人目标一致率、拒绝/陈旧率；下一遍变化与次日保持分开 | 中成本；只增确认/回忆也可能打断。人决定听觉目标是否足够，还是要手别/范围/速度动作；勿自动把不均匀诠释诊断成错误。 |
| **现有跨日“上次要点”呈现 vs 延后到无提示首遍以后**，仅用于区分辅助与保留 | 次日测试可分离即时表现；现有持久化不等于内容仍有用。[R01] | 首遍同手别/速度/范围表现；旧要点相关性、启动耗时；看后重练另记，不能“最佳遍”替代首遍 | 中成本，先核验实际阶段可见性，不断言代码缺陷。人决定能否接受评估时临时延后提示、评估间隔、暖身和睡眠/额外练习记录负担。 |
| **相同内容/时机，比较现有免手控制与不同信息密度**，不先增加新控制手势 | 真实研究仍缺谱架低触控验证；遥控操纵没有明显优于回听，且有预训练。[R05][R06] | 触屏次数、离键/视线切换、误触、错读、跳过；舒适/自主感与 MIDI 表现各记 | 低成本形成性试用；不录摄像也可口头/事件观察。人决定可接受的负担与记录；不要引入会碰到乐曲的琴键/踏板手势或云依赖。 |

### 评估纪律

- **先写清要证明什么，再选指标。**流程负担、反馈可行动性、校准、立即表现、延迟保持、迁移分别建目标；不以总体满意/速度/FSRS 派生值包办。
- **保持评估条件。**指定同一 Motor Chunk、Practice Mode、Speed Multiplier、提示可见性与首遍窗口；更改速度/手别后不把差异全归因于反馈。先用模拟 MIDI 检查流程/事件契约，再用真实电钢琴验证体验；前者不是音乐学习实验。
- **定义“更好”的范围。**MIDI 能检验某些音高/时序/力度关系，不能观察实际 Finger Assignment、手部舒适、音色审美或诠释原因。超出可观察范围时须个人判断或有同意的专业外评；本轮不引入麦克风/摄像。
- **先验证可行性，再谈泛化。**用户愿意真实电钢琴使用验证已确定；n=1 可提供负担、可信度及个人保持线索，不证明对进阶自学人群普遍有效。顺序/熟悉度、曲目不同、额外练习及期待效应应记录为限制。
- **不从小研究抄样本量/阈值。**可接受触控/耗时、重要改善、评估周期和可导出数据须由人决定；必要的比较规模由目标与噪声决定。没有研究要求上传或强制收问卷。

## 6. 检索覆盖、缺口与下一轮问题

先用 **Exa Agent** 发送完整多步骤任务（run `agent_run_501d2c6f5c3a4ddbbb34dc73255cc36e`，终态 completed），再以 `web.run` 核验出版者/作者/机构原文，并读取开放全文；遇早期缓存用直接出版者 GET 和独立检索核对。使用 SAGE、Frontiers、Nature、Springer、UCL、墨尔本大学、作者大学托管论文，未以博客/聚合器的结论当证据。

检索涉及 goals/SRL/microanalysis、self-evaluation/error detection、piano/Disklavier/MIDI、self-controlled/yoked/feedback/retention、external focus，以及反证/零结果。这是聚焦证据审计，**不是系统综述**：未预注册搜索式、未穷尽所有语种/数据库、未联系作者；部分付费方法/更正不可读。不说“没有相关研究”，而说**本次纳入研究没有验证先进阶自主谱架场景的低触控最优政策**。新近相关性研究不能补上这一因果/交互缺口。

需要 HUMAN 继续决定的五个问题：

1. **启动/续练最困扰你的到底是哪一步？**是不知道哪块优先、不信排课理由、想练的音乐目标被系统覆盖，还是读信息/改设置太费手？请用一次真实续练情境区分。
2. **收到现有“下一遍听觉目标”后，你能执行吗？**你要的是一个聆听检验、一个范围/手别/速度动作，还是仅说明依据并保留自己决定？哪些建议宁愿拒绝？
3. **你愿意“先在心中判断，再看反馈”吗？**是否需要记录；若需要，可接受多低的频率和输入成本？“不用输入也可继续”是否必须？
4. **自动提示与按需查看如何取舍？**为了少打断，你能接受某些问题延后/不主动提醒吗？哪些信号必须可见；现有 G 远程润色是否真的有用？
5. **真实电钢琴验证可承受什么负担？**先验证个人可行动性还是无提示次日首遍；周期、每次额外操作、保留/删除/导出哪些本地记录，以及什么算值得改动？

以上都是未决问题，不关闭或代答任何 HITL 票；研究票的完成只表示证据资产可用。

[R01]: https://journals.sagepub.com/doi/10.1177/0022429408328851
[R02]: https://journals.sagepub.com/doi/10.1177/0305735613500832
[R03]: https://doi.org/10.1177/0305735620915265
[R03-full]: https://psychologicalsciences.unimelb.edu.au/__data/assets/pdf_file/0011/3604898/Osborne_etal_2020a.pdf
[R04]: https://journals.sagepub.com/doi/10.1177/0022429410391541
[R05]: https://intellectdiscover.com/content/journals/10.1386/jmte_00015_1
[R05-full]: https://discovery.ucl.ac.uk/id/eprint/10118587/3/Himonides_The%20nature%20of%20feedback%20in%20higher%20education%20studio-based%20piano%20learning%20and%20teaching%20with%20the%20use%20of%20digital%20technology1_AAM.pdf
[R06]: https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2025.1568021/full
[R07]: https://www.nature.com/articles/s42003-025-07562-6
[R08]: https://doi.org/10.2307/40285716
[R09]: https://doi.org/10.1177/0022429418801573
[R09-full]: https://gwulf.faculty.unlv.edu/wp-content/uploads/2020/12/Mornell_Wulf_2019.pdf
[R10]: https://www.tandfonline.com/doi/abs/10.1080/02701367.2002.10609040
[R11]: https://link.springer.com/article/10.3758/s13423-022-02170-5
[R11-full]: https://rd.springer.com/content/pdf/10.3758/s13423-022-02170-5.pdf
[R12]: https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2026.2044083/full
