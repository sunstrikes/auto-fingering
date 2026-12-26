# 指法模型结构与增量语料实验记录

## 同起音上下文分支（`SliceContextBiLSTMCRF`）

`python/fingering_v2/models/bilstm_chord_crf.py` 新增了 `SliceContextBiLSTMCRF` 与 `SliceContextGate`。

首轮短跑曾因 3 个混淆问题出现负向结论，排查并修复如下：

1. **`--init-checkpoint` 未继承 `flip_hand_p`**：基线 `v28w_bilstm240_d224_L2_hand.pt` 训练时 `flip_hand_p=0.0`，升级微调时沿用了默认 `0.50`，导致冻结骨干在训练中被翻转手性且评估强开 `tta=True`（实测仅对未修改 `v28w` 强开 `tta=True` 即从 `68.89%` 降至 `68.47%`，`-0.42%`）。已在 `train.py` 中修复为默认继承 `cfg0["flip_hand_p"]`，并对冻结非镜像骨干的非法翻转直接报错。
2. **丢失按源权重**：首轮短跑与早期 `v30_replay_weighted` 未传干净旧域 `source_weights`，使 `train_v2_clean.json` 中原本置 `0.0` 的 `pianovam_auto`（237,013 标）与 `lumikey_*`（108,826 标）占了旧域监督的 `70.4%`。
3. **模块设计与导出修正**：
   - 将 `SliceContextGate` 改为**仅和弦 Leave-One-Out 聚合**（对 `count == 1` 单音切片严格置零，避免扰动占 65%–75% 的单音），输入交互 `[h_n, o_n, h_n - o_n]` 并用**输出层零初始化**替代 `tanh(residual_scale=0)`（保持初始逐位恒等且消除 step-0 梯度鞍点）。
   - 在 `scripts/fingering/export_onnx.py` 中为 `SliceContextBiLSTMCRF` 补齐 `SliceContextBiLSTMOnnxWrapper`（接收 `x` 与 `slice_ids`），避免被父类 `BiLSTMChordCRF` 分支静默丢弃上下文模块。

## 训练吞吐加速

- `python/fingering_v2/crf.py` 中的 `partial_crf_125_loss` 由逐拍串行循环（含每拍 `.all()` CUDA 同步）改为 `O(log T)` 并行 25×25 缩放矩阵树归约，A100 实测前向+反向从 **`33.74 ms → 7.67 ms`（4.4×）**，与参考对数域实现 loss 误差 `< 1e-5`、梯度误差 `< 1e-5`。
- `python/fingering_v2/train.py` 补充零拷贝线程池预取 `_iter_prefetched_batches` + `pin_memory`、CPU 预计算 `lengths`/`all_valid` 消除训练步同步、以及单次 `B=2` TTA 前向同时产出 `lg_raw`/`lg_tta` + 多温度并行校准。A100 实测 `B=64, T=96` 端到端单步由 **`76.58 ms → 44.03 ms`（1.74×）**。

## 受限语料清洗修复（V3.1）

首轮受限语料导入存在 3 个问题，已在 `scripts/fingering/v2/gated_importers.py`、`common.py`、`import_gated.py` 中修复：

- **SKY-Piano 起音聚类与双手配对**：原先 1 ms 量化未做起音聚类（`skypiano_motion` 精确和弦仅 `9.6%`，35 ms 内实际 `74.3%`）且 `piece_id` 拼接手别导致 `0/1,271` 手具备 `other_hand_notes`，同时导致旧 `dev_gated_20.json` 存在 `91.9%` 同曲目 / `151/256` 同录音对侧手泄漏。修复后复用 25 ms 起音聚类与非单调和弦掩码，恢复双手配对（`94.5%–100%`）与和弦率（`33.3%–70.0%`），并按曲目级 `source_piece_id` 拆分。
- **按语料性质拆源控权**：`thumbset_v1` 的 1–5 指分布（`26.7/22.4/20.3/14.4/16.3%`）与干净谱面高度一致；而 `skypiano_motion` 中 `95.8%` 为机械练习曲（`f1+f5=67.8%`），拆分为 `skypiano_repertoire`（`graded`/`free`）与 `skypiano_technique`（大幅降权并末期退火归零）。
- **跨库去重**：在 `import_gated.py` 增加 `--dedup-against-json train_v2_clean.json`，去除与现有 PDMX 重叠的 1,072 条片段；最终干净语料 `train_gated_v31.json` 保留 7,264 手、138,692 个指号，并按 `source_piece_id` 严格零泄漏切分为 6,451 训练手 + 813 留出手（`dev_gated_v31_holdout.json`）。

## V3.1 受控对照与全基准实测

训练配方采用：**干净旧域按源配权 + 清洗后 v31 新语料（按源噪声容忍 + 末期 4 轮退火）+ V2.9 集成软蒸馏（`distill_weight=0.35`）+ 双手特征随机丢弃（`drop_other_p=0.15`）**，所有模型维持原轻量单模型尺寸，**不新增额外专家**。

### 1. 单模型严格 A/B 实测

| 模型 | 配置说明 | `dev_v2` 边缘 / Viterbi / NLL | `test_v2` 边缘 / NLL |
| --- | --- | ---: | ---: |
| V2.9 生产 `v28w_bilstm` | 旧基线（`d=224, L=2, hand`） | `68.89%` / `67.97%` / `0.8109` | `71.15%` / `0.7629` |
| V2.9 生产 `v29_conf` | 旧基线（`d=192, L=4, D4`） | `67.77%` / `66.57%` / `0.8158` | — |
| `v31_ab0_old_only` | `CAPS=6000` 仅旧语料（seed 3101） | `68.56%` / `67.30%` / `0.8235` | `71.54%` / `0.7654` |
| `v31_bilstm_hand` | 同上 + v31 新语料（seed 3101） | `69.20%` / `67.80%` / `0.8115` | `70.75%` / `0.7676` |
| `v31_slice_bilstm_hand` | 同上换 `slice_bilstm`（seed 3101） | `69.31%` / `68.21%` / `0.8046` | `70.92%` / `0.7666` |
| `v31_slice_bilstm_ft_v28w` | 从 `v28w` 升级 `slice_bilstm`（分层 LR） | `69.25%` / `68.25%` / `0.8200` | **`71.73%`** / `0.7642` |
| `v31_bilstm_hand_full` | 全量 `bilstm`（seed 3102） | `69.33%` / `68.59%` / `0.8091` | `71.17%` / `0.7697` |
| **`v31_slice_bilstm_hand_full`** | 全量 `slice_bilstm`（seed 3102） | **`69.93%`** / **`69.38%`** / **`0.8015`** | **`71.67%`** / **`0.7532`** |
| **`v31_conf_d4_full`** | 全量 `conformer`（`d=192, L=4, W=64`） | **`68.63%`** / **`69.32%`** / `0.8299` | **`71.68%`** / `0.7633` |
| `v31_bilstm_d4_full` | 全量 D4 `bilstm`（`d=224, L=2`） | `68.89%` / `68.26%` / `0.8145` | — |

### 2. 四模型轻量集成对比（TS 结构化求解器，固定生产权重 `unary=1.0, transition=0.0, intraChord=0.25, ergonomic=0.008`）

`V3.1 Pure (4 models)` = `v31_slice_bilstm_hand_full` + `v31_slice_bilstm_ft_v28w` + `v31_bilstm_d4_full` + `v31_conf_d4_full`（全部 `T=1.35`，严格维持 4 模型槽位，不增加专家）。

| 评测集 | 标注数 | V2.9 生产（4 模型） | **V3.1 Pure（4 模型）** | 提升 | V3.1 边缘 / NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| `test_v2`（未见主测试集） | 7,994 | `71.80%` | **`72.55%`** | **`+0.75%` (+60)** | `72.23%` / `0.7458` |
| `test_v2 --locks`（25% 锚点） | 6,038 | `78.68%` | **`79.05%`** | **`+0.37%` (+22)** | `78.78%` / `0.6014` |
| `dev_gated_v31_holdout`（零泄漏新域） | 18,944 | `74.66%` | **`75.35%`** | **`+0.69%` (+132)** | `75.77%` / `0.6617` |
| `abc`（历史古典集） | 8,757 | `84.14%` | **`85.33%`** | **`+1.19%` (+104)** | `84.88%` / `0.5186` |
| `mut`（历史 Mutopia 集） | 2,047 | `77.09%` | **`78.07%`** | **`+0.98%` (+20)** | `77.82%` / `0.6686` |
| `chopin`（历史肖邦集） | 2,254 | `75.42%` | **`77.95%`** | **`+2.53%` (+57)** | `77.82%` / `0.6469` |
| `dev_v2`（V2.9 选型参考集） | 8,697 | `70.06%` | `69.73%` | `-0.33%`（Viterbi `+1.16%`，整手 `15→17`） | `69.67%` / `0.8018` |

全部 6 个未见测试集全面提升且 `chordPairs = 0`、`quickReuse` 普遍下降。

## 部署与 ONNX 验证

`V3.1 Pure` 四模型已通过 `scripts/fingering/export_onnx.py` 导出与 ORT 数值一致性校验（最大 logit 误差 `≤ 5.50e-6`），总包体 **42.34 MiB**（对比 V2.9 为 **38 MiB**），未增加模型数量或独立专家分支。通过 `server/fingering_service.py` 的 `OnnxEnsembleServiceState`（4 线程 CPU）实测最长 `dev_v2` 单手 `Traviata_13-LH`（3,173 音）：V2.9 中位耗时 **2.416s**，V3.1 Pure 中位耗时 **3.045s**，可直接兼容现有服务端加载与推理。候选权重与 ONNX 产物当前保存在 `.scratch/fingering/v2/v31_pure_model/`，待确认后可替换 `models/local-service/`。
