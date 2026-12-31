# MusicXML 钢琴自动指法

在浏览器中打开 MusicXML 或 MXL 乐谱，自动推导双手指法、逐步练琴，并将确认后的指法无损写回乐谱。无需导入文件时，也可以直接从内置的 48 份大调音阶与琶音开始练习。

**中文** · [English](README.en.md)

[![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?logo=vite&logoColor=white)](https://vite.dev/)
[![Vitest](https://img.shields.io/badge/tested%20with-Vitest-6E9F18?logo=vitest&logoColor=white)](https://vitest.dev/)
[![CI](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/sunstrikes/auto-fingering/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

![双手练习 C 大调音阶，展示高精度指法、穿指预告与 3D 半透明物理手模](docs/screenshots/practice.png)

*紫色标出左手，青绿色标出右手。当前停在 E2 / E4，练习条预告下一步右手用 1 指穿指到 F4，底部 88 键同步叠加 3D 半透明手部模拟。另见 [iPad 竖屏效果](docs/screenshots/practice-ipad.png)。*

## 工作原理

系统将「指法推导」「练琴反馈」和「3D 物理手模」解耦为三层，可以只启动前端独立运行，也可以按需挂载本地 Python 推理与 MuJoCo 物理服务。

```mermaid
flowchart LR
  A[".musicxml / .mxl"] --> B["乐谱解析<br/>保留原谱排版与已有指号"]
  B --> C["神经先验<br/>本地 ONNX V4.0 3D 物理集成或浏览器内置模型"]
  C --> D["约束求解器<br/>S/M/L 手型、持音与移腕代价"]
  D --> E["五线谱渲染 + 88 键练琴<br/>自由练琴 / 科学练琴"]
  D -. "只读触键协议" .-> F["可选: MuJoCo 物理后端<br/>Three.js 3D 半透明手模"]
  F -.-> E
  E --> G["点音锁指 / 组块微调"]
  G --> D
  E --> H["无损导出 .musicxml / .mxl"]
```

### 神经先验与约束求解

单靠神经网络逐音预测容易出现同和弦重指或不可达跨度，单靠手工规则则难以适应不同乐句习惯。系统把两者组合在一起工作：

1. 神经先验根据前后音符上下文和已知指号，估计每个音使用 1 到 5 指的概率分布，以及同和弦音之间的指法搭配倾向。
2. TypeScript 约束求解器（[`src/solver/solveFingering.ts`](src/solver/solveFingering.ts)）在合法手型范围内搜索整条路径：无跨步持音时用反向动态规划，有持音依赖时用 A* 与有界束搜索。已锁定的指号、和弦防重指和连音延续作为硬约束优先满足，动作代价则衡量黑白键纵深、手指跨度、重复音型和移腕时间。
3. 停止状态下点击任意音符改指，求解器在 Web Worker 中结合整只手上下文局部重算受影响的乐句，同时保持前后手位衔接。

在「设置」的「指法风格」中可以切换不同模型；本地高精度服务不可用时，前端自动回退到浏览器内置模型：

| 指法风格 | 运行位置 | 说明 |
| --- | --- | --- |
| 高精度服务（默认） | 本地 Python 按需子进程（`/api/fingering`） | V5.1 七模型解剖条件 3D 物理与 DPO-3D 集成（4×层次化 Slice-Note + HybridConformerGraph + PolyGraphBiLSTM + 3 层 PhysicsSliceBiLSTM，62.58M 参数，内置 v2 28-DoF MuJoCo 图谱、3x3 尺侧肌腱耦合图谱、264 维谱面语义与 `held_pairs` 持音边），优先使用轻量 ONNX Runtime，推理完即退出并写入磁盘缓存 |
| 乐句模型 | 浏览器 Web Worker（约 164 KiB） | 量化双向 LSTM + CRF，无需后端即可离线运行 |
| 轻量网络 | 浏览器 Web Worker（约 120 KiB） | 时序卷积网络（TCN），体积更小 |
| Lumikey | 浏览器 Web Worker（约 790 KiB） | 带指法历史的预训练 Transformer |
| 经典 | 浏览器 Web Worker（零权重） | 纯人体工学代价、重复音型与约束搜索 |

#### V5.1 谱面语义 + DPO-3D + 持音边升级

在 V4.5 解剖条件 3D 物理 CRF 架构基础上，V5.1 升级至 v2 连续键面 MuJoCo 物理图谱（`mujoco_physics_atlas_v2.npz` / `mujoco_physics_atlas_ulnar_v2.npz`）、264 维谱面语义特征（兼容纯 MIDI 零语义输入）、手部坐标门控、腕部反馈与 DPO-3D 偏好微调，并在端到端求解器中接入显式持音重叠边势能（`held_pairs`、`heldPair=0.35`）。七模型总参数量 `62.58M`（`239.5 MiB` FP32 PyTorch / `255 MiB` FP32 ONNX，[GitHub Release `weights-v5.1-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v5.1-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)）：

| 评测基准（标注量） | V4.5 (`V4.5-UlnarCond3`) | V5.1 (7 模型) | 变化 |
| --- | ---: | ---: | ---: |
| 未碰 `test_v2` 校准 NLL / 边缘 / Viterbi（7,994） | 0.7332 / 72.33% / 71.47% | **0.7209 / 72.73% / 72.49%** | **-0.0123 / +0.40 / +1.02 pp** |
| 未碰 `test_v2` 端到端 TS 求解器 / 持音撞指 | 72.42% / 0.10% | **72.94% / 0.07%** | **+0.52 pp / -0.03 pp** |
| 未碰 `test_v2 --locks` 锁指重算 TS（6,038） | 79.51% | **79.60%** | **+0.09 pp** |
| 未碰 `mut` TS / 2 键精确匹配（2,047） | 77.82% / 59.43% | **78.60% / 62.86%** | **+0.78 / +3.43 pp** |
| 未碰 `abc` TS / 快重指（8,757） | 85.66% / 13 | **85.97% / 2** | **+0.31 pp / 快重指 -84.6%** |
| 未碰 `chopin` 肖邦练习曲 TS（2,254） | **78.88%** | 78.44% | -0.44 pp |
| `gated31` 跨源留出集 边缘 / Viterbi / TS（18,944） | n/a | **76.70% / 76.04% / 76.32%** | `heldSteal 1.91%` |
| Ulnar 3D 基准 标准档肌腱能 / 持音锁死 | 0.1120 / 1 | **0.1017 / 0** | **-9.2% / 锁死清零** |
| MuJoCo 闭环：《武昌》/《Kaze》标准 /《最伟大》通过率 | 80.92% / 75.61% / 67.46% | **81.37% / 76.48% / 68.00%** | **+0.45 / +0.87 / +0.54 pp** |

注：高难度大跳曲目《La Campanella》标准档 MuJoCo 闭环通过率 `55.00% -> 53.81%`（触键覆盖率 `94.36% -> 89.62%`），《Kaze》初学档 `75.75% -> 75.56%`；V4.5 与 V4.0 权重继续保留于 HF 仓库 `v4.5` / `v4.0` tag 与对应 GitHub Releases。

#### V4.5 (`V4.5-UlnarCond3`) 尺侧肌腱耦合条件指法与标准精度升级

在 V4.0 纯真实演奏 3D 物理 CRF 架构基础上，V4.5 新增零中心 `HandAnatomyFiLM`、3x3 二维双线性 MuJoCo 尺侧肌腱耦合增量图谱（`mujoco_physics_atlas_ulnar.npz`）与三元尺侧振荡应变通道，并通过局部风险窗反事实双轨蒸馏训练（[GitHub Release `weights-v4.5-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v4.5-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)）。前端支持「初学护手 / 进阶过渡 / 标准演奏」预设、30 秒两指锚定 MIDI 标定、一键对比标准版与 3D 关节应变热区高亮：

- **标准模式零回归且更轻更快**（`anatomy=[1.0, 1.0, 1.0]`，3 模型 76.5 MiB 压缩 ONNX 对比 V4.0 四模型 100 MiB）：未碰 `sequence-test.json`（54 首，7,994 音）达 **`71.99%` marg / `71.25%` vit**（较 V4.0 提升 `+0.59 / +0.48 pp`）；未碰 `test_v2.json` 达 **`72.32%` marg / `71.50%` vit**（提升 `+0.58 / +0.40 pp`）。
- **Ulnar-Beginner 3D MuJoCo 闭环基准**（初学肌腱约束 `flex34=0.20, flex45=0.30`）：平均尺侧肌腱能由 `0.1276` 降至 **`0.0370`（-71.0%）**，高应变切片由 `14.5%` 降至 **`5.1%`**，快速 3–4/4–5 交替由 14 次降至 **3 次**，持音尺侧锁死清零（`1 -> 0`），同时拜厄/车尔尼常规邻键 4 指保留率维持 **`100.0%`**。

#### V4.0 (`V4-PureReal4`) 性能与物理一致性提升

相比 V2.9 线上四模型集成，V4.0 采用 100% 物理清洗后的真实钢琴家标注（540,836 条标注、95.2 万条显式持音重叠边，零伪标签、零旧教师蒸馏），在二阶 CRF 内原生嵌入离线 28-DoF MuJoCo 3D 手部图谱与 2 阶 Minimum-Jerk 腕部加速度先验，并以无损 FP32 ONNX 打包发布（[GitHub Release `weights-v4.0-onnx`](https://github.com/sunstrikes/auto-fingering/releases/tag/weights-v4.0-onnx) / [HuggingFace `strike333/auto-fingering-v2`](https://huggingface.co/strike333/auto-fingering-v2)）。在相同 TypeScript 求解器权重与固定零域探测配置（`style_id=0`）下，未碰留出集与真实 MuJoCo 闭环实测对比如下：

| 评测基准（标注量） | V2.9 线上集成 | V4.0 (`V4-PureReal4`) | 变化 |
| --- | ---: | ---: | ---: |
| `dev_v2` 校准 NLL / 边缘 / Viterbi（8,697） | 0.7937 / 69.96% / 68.39% | **0.7656 / 70.33% / 69.68%** | **-0.0281 NLL / +1.29 pp vit** |
| `gated31` 跨源留出集 准确率 / 持音撞指（18,944） | 74.86% / 5.11% | **76.06% / 3.82%** | **+1.20 pp / 撞指 -25%** |
| 未碰 `test_v2` 校准 NLL / 求解器（7,994） | 0.7534 / 71.80% | **0.7289 / 71.98%** | **-0.0245 NLL / +0.18 pp** |
| 未碰 `test_v2` 细分：跨持音 / 左手 / 5 指 | 63.87% / 74.69% / 78.49% | **65.83% / 75.63% / 80.42%** | **+1.96 / +0.94 / +1.93 pp** |
| 未碰 `test_v2 --locks` 锁指重算 求解器 / 整手全对（6,038） | 78.68% / 7 | **79.10% / 9** | **+0.42 pp / +2 手** |
| 未碰 `chopin` 肖邦练习曲 求解器（2,254） | 75.42% | **79.10%** | **+3.68 pp** |
| 未碰 `mut` 车尔尼/布格缪勒 求解器 / 整手全对（2,047） | 77.09% / 5 | **78.16% / 7** | **+1.07 pp / +2 手** |
| 未碰 `abc` 留出集 求解器 / 快重指（8,757） | 84.14% / 62 | **86.66% / 31** | **+2.52 pp / 快重指 -50%** |
| 真实 28-DoF MuJoCo《武昌》3D 穿透碰撞 `Overlap>5mm`（118,377 步） | 8 步 | **0 步** | **3D 碰撞清零** |

推理效率方面，V4.0 去除双倍 TTA 并采用流式零 PyTorch ONNX Runtime，在 4 线程 CPU 上完成 1,224 音《武昌》双手推理仅需 **`1.61s`**（含冷启动加载全流程 `3.13s`，较 CPU PyTorch `6.03s` 快近 2 倍）。

各模型的训练数据来源与留出集评测见 [指法模型、训练与评测](docs/practice-and-fingering.md)。

### 3D 物理手部模拟（可选）

启动本地 MuJoCo 服务后，前端把求解结果转换为只读 `Key Contact` 触键序列发送给 `/api/physics`，由 Python 物理引擎（28 自由度标准 `M` 手型 + 88 键琴键碰撞模型）分窗流式生成真实手指与手腕运动轨迹，再由浏览器通过 Three.js 离屏合成单一正交俯视双色半透明手模叠加到琴键上方。物理层不改写谱面指法；后端离线时，键盘自动降级为目标键高亮、指号与下一步预告。详情见 [手部模拟与回归数据](docs/fingering/README.md)。

## 核心能力

### 自动指法与无损编辑

读入 `.musicxml`、`.xml` 或 `.mxl` 后，系统自动完成双手或单手推导，并在五线谱左侧边栏与音符上方标出风险提示（穿指、跨指、移把、大跨度与乐谱修复建议）。支持在 `S` / `M` / `L` 三档手型之间切换、拖动模型影响权重、勾选「忽略原指法」重算，以及在停止状态下点击音符设锚点并撤销/重做。导出时只回写标准 W3C MusicXML 的 `<notations><technical><fingering>` 标签，原谱排版、歌词与表情记号保持不变。

### 自由练琴（Free Studio）

内置 12 个大调 × 音阶或大三和弦琶音 × 1 或 2 个八度（共 48 份双手基本功谱），也可直接打开任意自备曲谱练习。支持 `0.25x-1.5x` 变速、节拍器与 1 小节预备拍、双手或单手伴奏、整小节 A-B 循环，以及逐拍等待模式（和弦可分次落下、错音提示、练完查看一次弹对率并重练易错小节）。外设方面支持 Web MIDI 电钢琴热插拔，无琴时可用屏幕 88 键触控或电脑键盘试弹。

### 科学练琴（Guided Session）

点击顶部「科学练琴」进入分块排课模式：系统在后台自动切分组块并识别重复乐段，支持选择 `15 / 25 / 40 分钟` 时长与练习范围，按间隔重复策略交错调度各组块，并提供逐拍落键、速度阶梯、渐隐指法、眼手跨度遮罩以及 `A0` / `A#0` / `B0` / `C8` 琴键免离手指令。连续演奏后生成 5 维客观声学画像（节拍均匀度、声部突出度、连断奏、踏板清晰度、双手同步）与本地教练反馈，并支持可选接入自定义外部模型（仅发送结构化摘要，不上传原始 MIDI 时间戳）。

![科学练琴排课界面与复杂曲目 3D 手模演示](docs/screenshots/guided.png)

*科学练琴视图：左侧展示时长、范围与重复乐段排课，主画布呈现《武昌》的高精度指法、风险边栏与乐谱修复建议，底部 88 键叠加 3D 物理手模及 `A0` / `C8` 琴键指令徽标。*

### 本地存储与工具链

练习进度、锚点草稿与历史记录保存在浏览器 IndexedDB 中，支持跨设备 JSON 备份与合并。手动上传或拖放的乐谱会尝试保存到同源开发/预览服务器的 `uploaded-scores/` 共享乐谱库，内置练习与示例不写入该目录。项目还提供 `npm run musescore:import` 命令行工具，用于从 MuseScore 4 页面提取并转换为 `.musicxml` / `.mxl`。

## 快速开始

环境要求为 Node.js `>=22.12.0` 与 npm。启用本地高精度指法需要 Python 3（仅需 `onnxruntime` 与 `numpy`）；启用 MuJoCo 3D 物理手模另需 Python 3.12（`>=3.11,<3.13`）。

### 仅启动前端（最简，无需 Python）

浏览器自带离线指法模型，88 键自动以目标键位、指号和下一步预告运行：

```bash
git clone git@github.com:sunstrikes/auto-fingering.git
cd auto-fingering
npm install
npm run dev
```

打开 <https://localhost:5173> 并信任自签名证书（用于启用 Web MIDI），选择「基本功练习」或导入 [示例谱](test-corpus/) 即可开始。

### 一键启动完整版（前端 + 高精度 ONNX 指法 + 3D 物理手模）

1. 安装前端依赖：

```bash
npm install
```

2. 按需准备 Python 虚拟环境（`scripts/start.sh` 会自动识别 `.venv-fingering` 与 `.venv-physics`）：

```bash
# 推荐：轻量 ONNX 高精度指法推理（约 30 MB，无需 PyTorch，支持 CPU 与 macOS CoreML）
python3 -m venv .venv-fingering
.venv-fingering/bin/pip install -r server/requirements-service-lite.txt

# 可选：MuJoCo 3D 物理手模（需 Python 3.12）
python3.12 -m venv .venv-physics
.venv-physics/bin/pip install -r services/hand_physics/requirements.txt
```

如需 PyTorch 回退或本地导出 ONNX，可将 `requirements-service-lite.txt` 替换为 `server/requirements-service.txt`。

3. 运行一键启动脚本（首次缺少权重时自动从 GitHub Releases 下载 ONNX 轻量包到 `models/local-service/onnx/`；按 `Ctrl+C` 一键停止全部进程）：

```bash
# 生产预览模式（默认 https://localhost:4173，缺少 dist/ 时自动构建）
./scripts/start.sh
# 或 npm start / npm run start:preview

# 开发模式（https://localhost:5173，热更新）
./scripts/start.sh --mode dev
```

常用启动选项（运行 `./scripts/start.sh --help` 查看全部参数）：

```bash
./scripts/start.sh --no-physics      # 仅启动前端 + 按需 ONNX 指法推理
./scripts/start.sh --frontend-only   # 仅启动前端（不使用本地 Python）
./scripts/start.sh --auto-port       # 端口冲突时自动顺延可用端口
./scripts/start.sh --check           # 仅检查环境、权重与端口，不启动服务
```

服务组件与路由如下：

| 组件 | 默认形态 / 地址 | Vite 同源路由 | 说明 |
| --- | --- | --- | --- |
| 前端与共享乐谱库 | `https://0.0.0.0:4173`（dev 为 `5173`） | `/api/scores` | 必需；首次运行在 `.certs/` 生成自签名证书 |
| 高精度指法推理 | 按需单次子进程（推理完即退，零常驻内存） | `/api/fingering` | 首次推导后写入 `uploaded-scores/.fingering-cache`，后续直接读缓存 |
| MuJoCo 物理手模 | `http://127.0.0.1:8766` | `/api/physics`（含 WebSocket） | 可选；为 88 键叠加 3D 半透明双手物理模拟 |

需要从 MuJoCo 轨迹导出离线高清视频时（需本机安装 Blender 与 FFmpeg，见 [Blender 资产说明](assets/hands/README.md)）：

```bash
.venv-physics/bin/python -m services.hand_physics.cli.export_video --trajectory trajectory.json --output hand_sim.mp4
```

## 基本使用

1. 在首页或「乐谱库」打开「基本功练习」（推荐先试 C 大调音阶、2 个八度），或点击「上传」导入 `.musicxml` / `.xml` / `.mxl`。
2. 在「设置」中选择 `S` / `M` / `L` 手型和指法风格，需要时拖动「模型影响程度」并松手重算。
3. 浏览乐谱时可切换横向卷轴或多行分页，用 `<` `>` 跳转到警告/高风险小节；停止状态下点击任意音符即可锁指并局部重算。
4. 练琴时用 `←` `→` 逐步前进，点「听本步」试听、「练本节」循环当前小节，或打开「等待模式」边弹边进。无电钢琴时，PC 可用 `Z-M` 和 `Q-I` 弹两排白键、`[` `]` 移八度；iPad 可放大键盘多指触控。点「专注读谱」与「隐藏指法」可自测，按 `Esc` 退出。
5. 确认指法后点「下载」导出 `.musicxml` 或 `.mxl`，通过「练习备份」导出或合并跨设备进度。

## 开发、测试与部署

前端基于 React 19、TypeScript（strict）、Tailwind CSS 4、Vite 8、Zustand、OpenSheetMusicDisplay、Three.js、JSZip 与 smplr；后端基于 ONNX Runtime（可选 PyTorch）与 FastAPI + MuJoCo + OSQP。

### 常用命令

| 命令 | 说明 |
| --- | --- |
| `npm start` / `npm run start:preview` | 通过 `scripts/start.sh` 一键启动生产预览全套服务（开发模式用 `--mode dev`） |
| `npm run dev` / `npm run build` / `npm run preview` | 单独运行 Vite 开发服务器、生产构建（`dist/`）或预览 |
| `npm run typecheck` | TypeScript 类型检查（`tsc --noEmit`） |
| `npm test` | 运行 Vitest 单元测试与 [`test-corpus/`](test-corpus/) 回归校验 |
| `npx vitest run --coverage` | 生成覆盖率报告（`coverage/`） |
| `npm run benchmark:fingering` | 用《武昌》测试本机指法推理与局部锁指耗时 |
| `npm run dataset:fingering` | 按 [训练数据说明](docs/fingering/training-data.md) 重建公开训练集 |
| `npm run musescore:import` | 运行 MuseScore 4 转 MusicXML 命令行工具（`bin/musescore-import.mjs`） |
| `.venv-physics/bin/pytest services/hand_physics/tests -v` | 运行无头 MuJoCo 物理手模验收测试 |

### 目录概览

```text
src/
├── domain/        # 核心领域类型（NoteEvent / OnsetSlice / PracticeStep）
├── musicxml/      # MusicXML / MXL 解析、无损回写与乐谱修复
├── solver/        # 约束求解、动作代价、重复音型与局部锚点重算
├── prior/         # 本地服务适配与浏览器内置模型（sequence / temporal / lumikey）
├── chunking/      # 符号组块切分、重复族识别与手动拆合覆盖
├── guided/        # 科学练琴调度、渐隐脚手架、眼手跨度遮罩与声学画像
├── coach/         # 外部聚焦教练（本地模板与可选 BYOK 适配器）
├── handSim/       # 物理模拟触键协议、分窗流式客户端与 Three.js 俯视手模叠层
├── audio/ midi/   # 钢琴音源、节拍器、Web MIDI 与虚拟键盘输入
├── persistence/   # IndexedDB 持久化与跨设备 JSON 备份合并
├── workers/       # fingering.worker 与 chunking.worker
├── components/    # 乐谱、88 键、科学练琴与设置界面组件
└── musescore/     # MuseScore 4 SVG/MIDI 解析与 MusicXML 构建
server/            # Vite 插件（/api/scores、/api/fingering、/api/physics）与推理脚本
services/          # hand_physics（MuJoCo 物理后端、IK 规划与 Blender 视频导出）
scripts/           # 启动脚本（start.sh / start-mac-mini.sh）、浏览器检查与训练脚本
tests/             # Vitest 测试与性能预算校验
test-corpus/       # 回归测试曲目与夹具
docs/              # 架构决策、模型评测、手部模拟与部署文档
```

### 静态部署与 CI

纯静态部署只需托管 `dist/`，内置浏览器模型随站点按需加载；若不需要打包内置权重，运行 `VITE_BUNDLE_PRIOR=0 npm run build`。GitHub Actions（`.github/workflows/ci.yml`）在 Node 22/24 上执行类型检查、测试与构建校验，并并行运行 Python 3.12 + MuJoCo 无头验收。EdgeOne Pages 自动发布配置见 [docs/deployment-edgeone.md](docs/deployment-edgeone.md)。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [SPEC.md](SPEC.md) | 产品规格、数据契约、算法与验收门禁 |
| [GLOSSARY.md](GLOSSARY.md) | 领域术语表（中英对照） |
| [指法模型、训练与评测](docs/practice-and-fingering.md) | 逐步练习设计、内置模型结构、留出集评测与复现步骤 |
| [模型结构实验记录](docs/fingering/model-structure-experiments.md) | 同起音上下文分支、新增受限语料与短跑结果 |
| [Decoder 架构评估](docs/fingering/decoder-architecture.md) | LLM 风格 decoder、因果解码基线与候选路径重排方案 |
| [手部模拟与回归数据](docs/fingering/README.md) | MuJoCo 物理规划、Three.js 俯视叠层与基准回归结果 |
| [训练数据来源](docs/fingering/training-data.md) | 公开语料许可、来源对照、去重与重建方法 |
| [ADR-0001](docs/adr/0001-dual-hand-88key-timeline-studio.md) / [ADR-0002](docs/adr/0002-interactive-practice-midi-waiting-loop.md) / [ADR-0006](docs/adr/0006-mujoco-backend-and-blender-hand-assets.md) | 88 键时间轴、交互练琴与 MuJoCo / Blender 单源手型架构决策 |
| [MuseScore 导入说明](docs/musescore-import-phase0.md) | MuseScore 4 SVG/MIDI 转 MusicXML 实现说明 |
| [Blender 资产说明](assets/hands/README.md) | 单源标准 `M` 手型资产与离线视频导出流程 |
| [EdgeOne 部署说明](docs/deployment-edgeone.md) | EdgeOne Pages 部署、匿名预览与认领流程 |
| [回归样本说明](test-corpus/README.md) | 回归样本清单与预期结果 |

## 兼容与限制

- 适配桌面端与约 10.1 英寸 iPad 横竖屏；Web MIDI 需要支持该接口的浏览器并授权，不可用时可改用屏幕琴键或电脑键盘。
- 仅面向钢琴双手或单手谱，音域固定 A0-C8（88 键）；三行以上总谱、四手联弹与非钢琴乐器不在范围内。
- 3D 物理手模统一基于标准 `M` 手型资产模拟，在 `S` / `L` 手型下界面会提示该限制；手部模拟与指法推导仅作练习参考，请以放松、连贯的个人手感为准。
- 首次播放会按需加载钢琴采样，离线时自动退回 Web Audio 内置合成音。

## 许可与第三方声明

本项目基于 [Apache License 2.0](LICENSE) 发布，版权归 sunstrikes 所有，完整第三方署名与数据声明见 [NOTICE](NOTICE)。

浏览器内置乐句模型使用 Mutopia、RANOTE 与 PDMX 去重后的 34,911 个公开谱面指号训练（见 [训练数据来源](docs/fingering/training-data.md)）；可选的本地 V4.0 (`V4-PureReal4`) 集成权重通过 `scripts/fingering/download_weights.py` 按需下载，不随仓库和静态构建分发；可选的 [Lumikey](https://github.com/lumikey/piano-fingering-model) 与 V4.0 权重涉及的 PIG 数据学术来源说明及 `VITE_BUNDLE_PRIOR=0` 构建开关详见 [NOTICE](NOTICE)。
